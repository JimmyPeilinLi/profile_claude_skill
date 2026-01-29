# Profile 分析方法与脚本

本文档记录了分析过程中使用的所有脚本，按执行顺序排列。

---

## 1. 探索数据文件结构

### 1.1 pyinstrument JSON 结构探索
```python
import json

with open('trace_03/profile/pyinstrument_trace.json') as f:
    data = json.load(f)
print('=== pyinstrument keys ===')
if isinstance(data, dict):
    print(list(data.keys()))
    for k,v in data.items():
        if isinstance(v, (str,int,float,bool)):
            print(f'  {k}: {v}')
        elif isinstance(v, list):
            print(f'  {k}: list len={len(v)}, first={str(v[0])[:200] if v else None}')
        elif isinstance(v, dict):
            print(f'  {k}: dict keys={list(v.keys())[:10]}')
elif isinstance(data, list):
    print(f'list len={len(data)}, first type={type(data[0]).__name__}')
    print(str(data[0])[:500])
```
**结果**：pyinstrument JSON 是一个 dict，包含 `start_time`, `duration`, `sample_count`, `target_description`, `cpu_time`, `root_frame`。`root_frame` 是递归树结构，每个 frame 包含 `function`, `file_path_short`, `file_path`, `line_no`, `time`, `await_time`, `is_application_code`, `children`。

### 1.2 nsys JSON 结构探索
```python
import json
with open('trace_03/profile/trace_03_nsys.json') as f:
    data = json.load(f)
print(f'list len={len(data)}')
print(str(data[0])[:500])
```
**结果**：nsys JSON 是一个扁平 list，共 1,207,498 个事件，每个是 Chrome trace 格式 (`ph="X"` duration events)。包含 `name`, `ph`, `cat`, `ts`(微秒), `dur`(微秒), `tid`, `pid`, `args` 字段。`cat` 主要为 `cuda`（GPU kernel）和 `nvtx-kernel`（NVTX 标记）。

**⚠️ 重要发现**：nsys JSON 导出会截断 kernel 名称。例如 `cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8>(...)` 被截断为 `Kernel2`。这导致首轮分析中将 GEMM kernel 错误归类为 NCCL AllGather。必须使用 nsys sqlite 获取完整名称（见 6.1 节）。

### 1.3 torch_trace JSON 结构探索
```python
import json
with open('trace_04/profile/torch_trace.json') as f:
    raw = f.read(10000)
print(raw[:5000])
```
**结果**：torch_trace 也是 Chrome trace 格式，外层有 `schemaVersion`, `deviceProperties`, `traceEvents` 等字段。`traceEvents` 中每个事件有 `ph`, `cat`, `name`, `pid`, `tid`, `ts`, `dur`, `args`。`cat` 包括 `cpu_op`, `cuda_runtime`, `user_annotation`, `ac2g`, `fwdbwd` 等。总计 20,471,730 个事件。

---

## 2. 识别训练步骤边界

### 2.1 nsys 中查找 NVTX 训练标记
```python
import json

with open('trace_03/profile/trace_03_nsys.json') as f:
    events = json.load(f)

marker_names = set()
for e in events:
    n = e.get('name','')
    if any(kw in n.lower() for kw in ['forward', 'backward', 'step', 'train', 'loss', 'optim',
                                        'zero', 'allreduce', 'allgather', 'reduce_scatter']):
        marker_names.add(n)

for m in sorted(marker_names):
    count = sum(1 for e in events if e.get('name') == m)
    print(f'{m}: {count}')
```
**结果**：找到关键 NVTX 标记：
- `DeepSpeedEngine.forward`: 8次（2 steps × 4 grad_accum）
- `DeepSpeedEngine.backward`: 8次
- `DeepSpeedZeroOptimizer_Stage3.backward`: 8次
- `DeepSpeedZeroOptimizer_Stage3.step`: 2次
- `reduce_scatter_coalesced`: 280次
- `softmax_warp_forward/backward`: 416/208次

### 2.2 pyinstrument 调用树（顶层，min_time=2s）
```python
import json

with open('trace_03/profile/pyinstrument_trace.json') as f:
    data = json.load(f)

root = data['root_frame']

def print_tree(frame, depth=0, min_time=2.0):
    t = frame.get('time', 0)
    if t < min_time:
        return
    fn = frame.get('function','')
    fp = frame.get('file_path_short','')
    ln = frame.get('line_no','')
    print(f"{'  '*depth}{fn} ({fp}:{ln}) {t:.2f}s")
    for c in frame.get('children', []):
        print_tree(c, depth+1, min_time)

print_tree(root, min_time=2.0)
```
**结果**：识别出主要阶段：
- `_training_function` 305.67s
  - `get_dataset` 3.78s（数据加载）
  - `load_model` 53.73s（模型加载）
  - `train` → `_inner_training_loop` 214.26s（训练循环）
    - `prepare` 63.88s（DeepSpeed 初始化）
    - `training_step` 多次调用（实际训练）
    - `_maybe_log_save_evaluate` 36.63s（保存）

### 2.3 nsys 中提取 forward/backward 时间戳
```python
import json

with open('trace_03/profile/trace_03_nsys.json') as f:
    events = json.load(f)

fwd_bwd = []
for e in events:
    n = e.get('name','')
    if n in ('DeepSpeedEngine.forward', 'DeepSpeedEngine.backward',
             'DeepSpeedZeroOptimizer_Stage3.backward',
             'DeepSpeedZeroOptimizer_Stage3.step'):
        fwd_bwd.append((n, e['ts'], e.get('dur',0)))

fwd_bwd.sort(key=lambda x: x[1])
for name, ts, dur in fwd_bwd:
    print(f'{name}: ts={ts:.3f}us dur={dur/1e6:.3f}s')
```
**结果**：得到 8 对 forward/backward 的精确时间戳和持续时间。
Step 1（micro-batch 1-4）有 warmup 开销（首次 forward 14.7s）；Step 2（micro-batch 5-8）是稳态。

### 2.4 torch_trace 中查找步骤边界
```python
import json, sys

with open('trace_04/profile/torch_trace.json') as f:
    data = json.load(f)
trace_events = data['traceEvents']

# DataLoader 事件
dl_events = sorted(
    [e for e in trace_events if 'DataLoader' in e.get('name','') and e.get('ph') == 'X'],
    key=lambda e: e['ts']
)
for d in dl_events:
    print(f"  ts={d['ts']:.0f} dur={d.get('dur',0):.0f}us name={d['name']}")

# Optimizer step 事件
opt_events = sorted(
    [e for e in trace_events if 'Optimizer.step' in e.get('name','') and e.get('ph') == 'X'],
    key=lambda e: e['ts']
)
for o in opt_events:
    print(f"  ts={o['ts']:.0f} dur={o.get('dur',0):.0f}us name={o['name']}")
```
**结果**：
- DataLoader 分两批（对应两个 step），每批 4-5 次迭代
- Optimizer.step 2次：`DeepSpeedCPUAdam.step`（131ms 和 143ms）
- 注意 torch_trace 无 ProfilerStep 标记，需用 DataLoader/Optimizer 事件定位

---

## 3. GPU Kernel 时间分析（首轮，基于 nsys JSON —— 存在名称截断问题）

### 3.1 尝试识别 Kernel2 的身份（首轮结论有误）
```python
import json

with open('trace_03/profile/trace_03_nsys.json') as f:
    events = json.load(f)

k2_samples = [e for e in events if e.get('name') == 'Kernel2' and e.get('ph') == 'X'][:5]
for s in k2_samples:
    print(f"ts={s['ts']:.1f} dur={s.get('dur',0):.1f}us tid={s.get('tid','')} "
          f"pid={s.get('pid','')} args={s.get('args',{})}")
```
**首轮错误结论**：看到 `Kernel2` 运行在 `Stream 7`，`args.NVTXRegions` 为 `DeepSpeedEngine.forward`，
结合 torch_trace 中大量 `nccl:_all_gather_base` 调用，错误推断 `Kernel2 = NCCL AllGather`。

**实际原因**：nsys JSON 导出截断了 kernel 名称。`Kernel2` 的完整名称是
`cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_...>`，是 **cutlass GEMM kernel**。

### 3.2 Step 2 GPU Kernel 按（截断）名称聚合
```python
import json
from collections import defaultdict

with open('trace_03/profile/trace_03_nsys.json') as f:
    events = json.load(f)

# Step 2 的 4 对 forward/backward 时间范围（微秒）
fwd_ranges = [
    (203822605.893, 203822605.893 + 3618000),
    (213613980.461, 213613980.461 + 3419000),
    (223006960.295, 223006960.295 + 3651000),
    (233080977.725, 233080977.725 + 3461000),
]
bwd_ranges = [
    (207633343.228, 207633343.228 + 5054000),
    (217220689.033, 217220689.033 + 4857000),
    (226851562.090, 226851562.090 + 5309000),
    (236727670.990, 236727670.990 + 5939000),
]

def in_ranges(ts, ranges):
    for s, e in ranges:
        if s <= ts <= e:
            return True
    return False

fwd_kernels = defaultdict(lambda: {'count': 0, 'dur': 0.0})
bwd_kernels = defaultdict(lambda: {'count': 0, 'dur': 0.0})

for e in events:
    if e.get('cat') != 'cuda' or e.get('ph') != 'X':
        continue
    ts = e['ts']
    dur = e.get('dur', 0)
    name = e.get('name', '')
    if in_ranges(ts, fwd_ranges):
        fwd_kernels[name]['count'] += 1
        fwd_kernels[name]['dur'] += dur
    elif in_ranges(ts, bwd_ranges):
        bwd_kernels[name]['count'] += 1
        bwd_kernels[name]['dur'] += dur

total_fwd = sum(v['dur'] for v in fwd_kernels.values())
for name, v in sorted(fwd_kernels.items(), key=lambda x: -x[1]['dur'])[:30]:
    pct = v['dur'] / total_fwd * 100
    print(f"{name[:70]:<70} {v['count']:>6} {v['dur']/1e3:>10.1f}ms {pct:>5.1f}%")
```
**结果**：截断名称 `Kernel2` 在 Forward 占 74.0%，Backward 占 66.5%。
**此结果中的分类是错误的**（见第 6 节修正）。

### 3.3 Step 2 GPU Kernel 按类别聚合（首轮，错误分类）

**⚠️ 此脚本基于截断名称进行分类，将 `Kernel2`（实为 cutlass GEMM）错误归类为 NCCL AllGather。**
**正确的分类见第 6 节。此处仅保留作为分析过程记录。**

```python
def categorize(name):
    nl = name.lower()
    if name == 'Kernel2':
        return 'NCCL AllGather (ZeRO-3 param gather)'  # ← 错误！实为 cutlass GEMM
    # ... (其余分类逻辑)
```

---

## 4. CPU 操作级分析（torch.profiler）

### 4.1 Step 2 cpu_op 聚合
```python
import json, sys
from collections import defaultdict

with open('trace_04/profile/torch_trace.json') as f:
    data = json.load(f)
trace_events = data['traceEvents']

# Step 2 范围：第二批 DataLoader 到第二个 Optimizer.step 结束
step2_start = 2427145719459
step2_opt_end = 2427187215458 + 143381

cpu_ops = defaultdict(lambda: {'count': 0, 'dur': 0.0})
nccl_ops = defaultdict(lambda: {'count': 0, 'dur': 0.0})

for e in trace_events:
    ts = e.get('ts', 0)
    if ts < step2_start or ts > step2_opt_end:
        continue
    if e.get('ph') != 'X':
        continue
    cat = e.get('cat', '')
    name = e.get('name', '')
    dur = e.get('dur', 0)
    if cat == 'cpu_op':
        cpu_ops[name]['count'] += 1
        cpu_ops[name]['dur'] += dur
    elif cat == 'user_annotation' and 'nccl' in name:
        nccl_ops[name]['count'] += 1
        nccl_ops[name]['dur'] += dur

total_cpu = sum(v['dur'] for v in cpu_ops.values())
for name, v in sorted(cpu_ops.items(), key=lambda x: -x[1]['dur'])[:40]:
    pct = v['dur'] / total_cpu * 100
    print(f"{name[:70]:<70} {v['count']:>7} {v['dur']/1e3:>10.1f}ms {pct:>5.1f}%")
```
**结果**：总 CPU 操作时间 97.8s。前几名：CheckpointFunctionBackward (22.5%), CheckpointFunction (14.1%), PostBackwardFunctionModuleBackward (8.2%)。
**注意**：NCCL 操作在 CPU 侧时间很短（异步调用），实际 GPU 时间需看 nsys。

### 4.2 CUDA Runtime 调用分析
```python
import json, sys
from collections import defaultdict

with open('trace_04/profile/torch_trace.json') as f:
    data = json.load(f)
trace_events = data['traceEvents']

step2_start = 2427145719459
step2_opt_end = 2427187215458 + 143381

cuda_rt = defaultdict(lambda: {'count': 0, 'dur': 0.0})
for e in trace_events:
    ts = e.get('ts', 0)
    if ts < step2_start or ts > step2_opt_end:
        continue
    if e.get('ph') != 'X' or e.get('cat') != 'cuda_runtime':
        continue
    name = e.get('name', '')
    cuda_rt[name]['count'] += 1
    cuda_rt[name]['dur'] += e.get('dur', 0)

for name, v in sorted(cuda_rt.items(), key=lambda x: -x[1]['dur'])[:15]:
    print(f"  {name}: count={v['count']} dur={v['dur']/1e6:.3f}s")
```
**结果**：`cudaStreamSynchronize` 5.718s (71.2%), `cudaLaunchKernel` 1.191s (14.8%), `cudaMemcpyAsync` 0.921s (11.5%)。

---

## 5. Pyinstrument 训练步骤详细分析

### 5.1 _inner_training_loop 直接子节点
```python
import json

with open('trace_03/profile/pyinstrument_trace.json') as f:
    data = json.load(f)

root = data['root_frame']

def find_frame(frame, name):
    if name in frame.get('function',''):
        return frame
    for c in frame.get('children', []):
        r = find_frame(c, name)
        if r: return r
    return None

inner = find_frame(root, '_inner_training_loop')
if inner:
    for c in inner.get('children', []):
        t = c.get('time', 0)
        if t >= 0.2:
            fn = c.get('function','')
            fp = c.get('file_path_short','')
            ln = c.get('line_no','')
            print(f"  {fn} ({fp}:{ln}) {t:.2f}s")
```
**结果**：识别出 8 个 training_step 调用（每个 step 4 个 micro-batch，但 pyinstrument 合并显示），
以及 prepare、deepspeed_init、_maybe_log_save_evaluate 等非训练阶段。

### 5.2 training_step 深层展开（forward + backward 路径）
```python
# (使用同上的 find_frame 和 print_tree 函数)
ts_frame = find_frame(root, 'training_step')
print_tree(ts_frame, min_time=0.2)
```
**结果**：完整展开了 forward 和 backward 的 Python 调用链，详见分析结果文档。

---

## 6. 修正：通过 nsys sqlite 获取完整 kernel 名称

### 6.1 发现 nsys JSON 截断问题

发现第 3 节的 `Kernel2` 分类有误后，通过 nsys sqlite 数据库查询完整的 demangled kernel 名称。

```python
import sqlite3

conn = sqlite3.connect('trace_03/profile/trace_03_nsys.sqlite')
cursor = conn.cursor()

# 查看 CUPTI_ACTIVITY_KIND_KERNEL 表结构
cursor.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL LIMIT 1")
cols = [d[0] for d in cursor.description]
print("Columns:", cols)
# → 包含 demangledName (引用 StringIds 表), shortName, mangledName, start, end, ...

# 查询 Step 2 范围内 top kernels（使用纳秒时间戳）
step2_start_ns = 203822605893
step2_end_ns = 244174643367 + 195000000

cursor.execute("""
    SELECT s.value as name, COUNT(*) as cnt, SUM(k.end - k.start) as total_ns
    FROM CUPTI_ACTIVITY_KIND_KERNEL k
    JOIN StringIds s ON k.demangledName = s.id
    WHERE k.start >= ? AND k.start <= ?
    GROUP BY k.demangledName
    ORDER BY total_ns DESC
    LIMIT 15
""", (step2_start_ns, step2_end_ns))

for row in cursor.fetchall():
    print(f"{row[0][:100]:<100} cnt={row[1]:>6} dur={row[2]/1e6:>8.1f}ms")

conn.close()
```
**关键结果**：
```
void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8>  cnt=59250 dur=320.9ms
void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_tn_align8>  cnt=23580 dur=284.4ms
void cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_relu_bf16_128x64_64x3_nn_align8>   cnt=11790 dur=269.4ms
```

**`Kernel2` 实为 `cutlass::Kernel2<...gemm...>`，是 cutlass GEMM（矩阵乘法）kernel，不是 NCCL AllGather！**

### 6.2 使用正确的 demangled 名称重新分类

```python
import sqlite3
from collections import defaultdict

conn = sqlite3.connect('trace_03/profile/trace_03_nsys.sqlite')
cursor = conn.cursor()

# Step 2 forward/backward 时间范围（纳秒）
fwd_ranges_ns = [
    (203822605893, 203822605893 + 3618000000),
    (213613980461, 213613980461 + 3419000000),
    (223006960295, 223006960295 + 3651000000),
    (233080977725, 233080977725 + 3461000000),
]
bwd_ranges_ns = [
    (207633343228, 207633343228 + 5054000000),
    (217220689033, 217220689033 + 4857000000),
    (226851562090, 226851562090 + 5309000000),
    (236727670990, 236727670990 + 5939000000),
]

def categorize(name):
    nl = name.lower()
    if 'cutlass::kernel2' in nl or 'gemm' in nl or 'gemmk' in nl:
        if 'relu' in nl:
            return 'GEMM (MoE Expert MLP w/ ReLU)'
        if '_nn_' in nl or '_nn>' in nl:
            return 'GEMM (NN layout - backward weight)'
        if '_tn_' in nl or '_tn>' in nl:
            return 'GEMM (TN layout - forward/bwd-input)'
        if '_nt_' in nl or '_nt>' in nl:
            return 'GEMM (NT layout)'
        return 'GEMM (other)'
    if 'fmha' in nl:
        if 'backward' in nl or 'cutlassB' in nl:
            return 'FlashAttention Backward'
        return 'FlashAttention Forward'
    if 'softmax' in nl:
        return 'Softmax Forward' if 'backward' not in nl else 'Softmax Backward'
    if 'splitkreduce' in nl:
        return 'SplitK Reduce (GEMM epilogue)'
    if 'reduce_kernel' in nl:
        return 'Reduction (norm/sum)'
    if 'vectorized_elementwise' in nl:
        if 'add' in nl: return 'Elementwise Add'
        if 'mul' in nl: return 'Elementwise Mul'
        if 'BinaryFunctor' in nl: return 'Elementwise Binary'
        if 'AUnaryFunctor' in nl or 'UnaryFunctor' in nl: return 'Elementwise Unary'
        return 'Elementwise (other)'
    if 'unrolled_elementwise' in nl:
        if 'copy' in nl: return 'Copy kernel'
        return 'Elementwise (unrolled)'
    if 'elementwise_kernel' in nl:
        return 'Elementwise (generic)'
    if 'radixsort' in nl or 'gathertopk' in nl:
        return 'Sort/TopK (MoE gate)'
    if 'cat' in nl and 'batch' in nl:
        return 'Cat/Concat'
    if 'scatter_gather' in nl:
        return 'Scatter/Gather (MoE dispatch)'
    if 'nll_loss' in nl:
        return 'NLL Loss'
    if 'indexing_backward' in nl or 'index_elementwise' in nl:
        return 'Index/Embedding'
    return 'Other'

fwd_cats = defaultdict(lambda: {'count': 0, 'dur_ns': 0})
bwd_cats = defaultdict(lambda: {'count': 0, 'dur_ns': 0})

for start, end in fwd_ranges_ns:
    cursor.execute("""
        SELECT s.value, k.end - k.start as dur
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName = s.id
        WHERE k.start >= ? AND k.start <= ?
    """, (start, end))
    for name, dur in cursor.fetchall():
        cat = categorize(name)
        fwd_cats[cat]['count'] += 1
        fwd_cats[cat]['dur_ns'] += dur

# (同理 bwd_cats)
conn.close()
```

**修正后结果（合计 Forward+Backward）**：

| 类别 | Count | Time(ms) | 占比 |
|------|-------|----------|------|
| **GEMM (TN layout)** | 85,780 | **628.1** | **31.6%** |
| **GEMM (MoE Expert MLP w/ ReLU)** | 44,009 | **469.1** | **23.6%** |
| GEMM (NN layout - bwd weight) | 29,761 | 191.2 | 9.6% |
| Elementwise Add | 109,100 | 131.3 | 6.6% |
| Elementwise Mul | 84,731 | 94.4 | 4.7% |
| SplitK Reduce (GEMM epilogue) | 52,668 | 72.6 | 3.6% |
| GEMM (NT layout) | 35,757 | 72.4 | 3.6% |
| Reduction (norm/sum) | 11,978 | 71.1 | 3.6% |
| Copy kernel | 22,337 | 45.8 | 2.3% |
| FlashAttention Backward | 108 | 12.3 | 0.6% |

**GEMM 合计占 GPU kernel 时间的 68.5%**（之前错误认为是 NCCL AllGather）。

---

## 7. 修正：通过 nsys sqlite 分析 CPU↔GPU 数据搬运

### 7.1 Memcpy 分析

发现 GPU kernel 仅占 wall time 的 5.6%，进一步通过 nsys sqlite 分析 memcpy 事件。

```python
import sqlite3

conn = sqlite3.connect('trace_03/profile/trace_03_nsys.sqlite')
cursor = conn.cursor()

step2_start_ns = 203822605893
step2_end_ns = 244174643367 + 195000000

# copyKind: 1=HtoD, 2=DtoH, 8=DtoD
cursor.execute("""
    SELECT copyKind,
           COUNT(*) as cnt,
           SUM(end-start) as time_ns,
           SUM(bytes) as total_bytes,
           AVG(bytes) as avg_bytes
    FROM CUPTI_ACTIVITY_KIND_MEMCPY
    WHERE start >= ? AND start <= ?
    GROUP BY copyKind
""", (step2_start_ns, step2_end_ns))

for row in cursor.fetchall():
    kind_name = {1: 'HtoD (CPU→GPU)', 2: 'DtoH (GPU→CPU)', 8: 'DtoD (GPU→GPU)'}
    print(f"{kind_name.get(row[0])}: cnt={row[1]} time={row[2]/1e9:.2f}s bytes={row[3]/1e9:.2f}GB avg={row[4]/1e3:.1f}KB")

conn.close()
```

**结果**：

| 类型 | Count | 时间(s) | 数据量(GB) | 平均大小(KB) |
|------|-------|---------|-----------|-------------|
| HtoD (CPU→GPU) | 83,054 | **9.80** | **243.0** | 2,925.5 |
| DtoH (GPU→CPU) | 89,453 | 0.14 | 1.7 | 19.4 |
| DtoD (GPU→GPU) | 48,640 | 0.05 | 2.6 | 53.0 |

**HtoD (CPU→GPU) 是 ZeRO-3 CPU offload 搬运参数到 GPU 的核心操作，占 step 2 wall time 的 24.2%。**
每个 micro-batch 搬运约 61GB，PCIe Gen4 x16 带宽被打满（~25GB/s）。

### 7.2 Sync 事件分析
```python
cursor.execute("""
    SELECT syncType, COUNT(*), SUM(end - start) as total_ns
    FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION
    WHERE start >= ? AND start <= ?
    GROUP BY syncType
""", (step2_start_ns, step2_end_ns))
```
**结果**：syncType=0 (cudaStreamSynchronize) 共 148,696 次，总计 5,784ms。

---

## 8. 验证：单卡 NCCL 行为

### 8.1 torch_trace 中 NCCL 调用分布
```python
from collections import Counter

nccl_events = [e for e in trace_events if e.get('cat') == 'user_annotation' and 'nccl' in e.get('name','')]
nccl_counts = Counter(e['name'] for e in nccl_events)
# 结果: nccl:broadcast=52254, nccl:_all_gather_base=47072, nccl:_reduce_scatter_base=280, ...

# Step 2 中的 NCCL 调用
ag_step2 = [e for e in ag_events if step2_start <= e['ts'] <= step2_opt_end]
# 结果: Step 2 中仅 1 次 nccl:_all_gather_base
```
**结果**：47K NCCL AllGather 和 52K broadcast 集中在 Step 1（warmup）。Step 2 稳态中几乎无 NCCL 调用（仅 1 次）。
单卡 `world_size=1` 时，ZeRO-3 走 `NoGatherCoalescedHandle`（`partition_parameters.py:1438`），
使用 `tensor.to(device)` 而非 NCCL 进行 CPU→GPU 搬运。

---

## 工具互补性说明

| 工具 | 能捕获 | 不能捕获 | 注意事项 |
|------|--------|----------|----------|
| **nsys JSON** | GPU kernel 时间（截断名称）、NVTX 标记 | 完整 kernel 名、memcpy、sync | **名称被截断，会导致误分类** |
| **nsys sqlite** | **完整 demangled kernel 名**、memcpy、sync | Python 代码路径 | 需要 SQL 查询 |
| **torch.profiler** | aten 操作、autograd 引擎、CUDA runtime、NCCL 标注 | 精确 GPU kernel 名、memcpy 详情 | 有额外 profiler 开销 |
| **pyinstrument** | 完整 Python 调用栈 | GPU kernel、异步操作实际耗时 | 采样式，有统计误差 |

关键互补：
- nsys JSON 的 `Kernel2` 实为 `cutlass::Kernel2<...gemm...>`（通过 sqlite 的 `demangledName` 确认）
- nsys sqlite 的 `CUPTI_ACTIVITY_KIND_MEMCPY` 揭示了 HtoD 9.8s 的参数搬运开销（JSON 中不可见）
- torch.profiler 的 `cudaMemcpyAsync` 0.921s 是 CPU 侧调度时间（异步），nsys 的 9.8s 是 GPU 侧实际传输时间
- pyinstrument 能看到 DeepSpeed/PEFT/transformers 框架层调用，但无法区分 GPU 异步执行时间
- torch.profiler 的 `cudaStreamSynchronize` 5.7s 与 nsys sqlite 的 sync 5.8s 吻合

---

## 9. CPU 时间深度分析：Self Time 计算

### 9.1 问题背景

torch.profiler 的 cpu_op 事件是**嵌套**的。例如 `CheckpointFunctionBackward`（total=21.97s）
内部包含 `PostBackwardFunctionModuleBackward`（total=7.99s），后者又包含 `LinearFunctionForZeroStage3Backward`
等。直接聚合 total time 会导致严重的**重复计算**。

需要计算 **self time** = total time - 所有直接子事件的 time，才能得到每个操作**自身独占**的 CPU 时间。

### 9.2 线程识别

```python
import json
from collections import defaultdict

with open('trace_04/profile/torch_trace.json') as f:
    data = json.load(f)
trace_events = data['traceEvents']

step2_start = 2427145719459
step2_opt_end = 2427187215458 + 143381

# 按线程收集 cpu_op 事件
by_thread = defaultdict(list)
for e in trace_events:
    ts = e.get('ts', 0)
    if ts < step2_start or ts > step2_opt_end:
        continue
    if e.get('ph') != 'X' or e.get('cat') != 'cpu_op':
        continue
    by_thread[e.get('tid','')].append(e)

for tid, ops in sorted(by_thread.items(), key=lambda x: -sum(e['dur'] for e in x[1])):
    total = sum(e['dur'] for e in ops) / 1e6
    print(f'Thread {tid}: {len(ops)} events, total={total:.1f}s')
```
**结果**：
- Thread 2207876（autograd 线程）：2,932,110 events, total=77.2s — 执行 backward (CheckpointFunctionBackward 等)
- Thread 2205351（主线程）：821,461 events, total=20.6s — 执行 forward (CheckpointFunction 等)

注意 total 之和 97.8s > wall time 35.5s，因为嵌套 total 包含重复计算。Self time 之和才不重叠。

### 9.3 Stack-based Self Time 算法

使用栈式算法，按 (ts, -dur) 排序后扫描，维护"当前活跃事件栈"，
每遇到一个事件，检查栈顶是否是其父事件（即栈顶的 end > 当前 ts），
将当前事件的 dur 累加到父事件的 child_dur。最后 self_time = dur - child_dur。

```python
from collections import defaultdict

all_self = defaultdict(lambda: {'count': 0, 'total': 0, 'self': 0})

for tid, ops in by_thread.items():
    ops_list = [{'name': e['name'], 'ts': e['ts'], 'dur': e['dur'],
                 'end': e['ts'] + e['dur']} for e in ops]
    ops_list.sort(key=lambda x: (x['ts'], -x['dur']))

    child_dur = [0] * len(ops_list)
    stack = []  # 索引栈

    for i, e in enumerate(ops_list):
        # 弹出已结束的事件
        while stack and ops_list[stack[-1]]['end'] < e['ts']:
            stack.pop()
        # 栈顶是当前事件的父事件
        if stack:
            child_dur[stack[-1]] += e['dur']
        stack.append(i)

    for i, e in enumerate(ops_list):
        self_time = e['dur'] - child_dur[i]
        all_self[e['name']]['count'] += 1
        all_self[e['name']]['total'] += e['dur']
        all_self[e['name']]['self'] += self_time

total_self = sum(v['self'] for v in all_self.values())
print(f'Total self time (all threads): {total_self/1e6:.3f}s')
for name, v in sorted(all_self.items(), key=lambda x: -x[1]['self'])[:30]:
    pct = v['self'] / total_self * 100
    print(f'{name:<65} cnt={v["count"]:>7} total={v["total"]/1e3:>10.1f}ms '
          f'self={v["self"]/1e3:>10.1f}ms {pct:>5.1f}%')
```

**结果** (Top 10)：

Total self time = **36.05s**

| 排名 | 操作 | Count | Total(ms) | Self(ms) | Self% |
|------|------|-------|-----------|----------|-------|
| 1 | CheckpointFunction | 108 | 13,797 | **10,548** | **29.3%** |
| 2 | CheckpointFunctionBackward | 108 | 21,975 | **6,295** | **17.5%** |
| 3 | eval_func: PostBackwardFunction... | 2,772 | 7,986 | **3,968** | **11.0%** |
| 4 | aten::mm | 210,992 | 3,152 | **3,152** | **8.7%** |
| 5 | aten::copy_ | 209,233 | 1,527 | **1,527** | **4.2%** |
| 6 | PostBackwardFunctionModule... | 2,772 | 1,181 | **1,094** | **3.0%** |
| 7 | LinearFunctionForZeroStage3 | 115,124 | 3,415 | **1,077** | **3.0%** |
| 8 | aten::mul | 88,170 | 822 | **812** | **2.3%** |
| 9 | PreBackwardFunctionForModule... | 2,896 | 740 | **636** | **1.8%** |
| 10 | LinearFunctionForZeroStage3Bwd | 57,564 | 2,195 | **595** | **1.7%** |

**关键对比**：
- CheckpointFunction：total=13.80s → self=10.55s（76%是自身开销，仅24%在子op中）
- CheckpointFunctionBackward：total=21.97s → self=6.30s（71%在子op中，29%是自身开销）
- aten::mm：total=self=3.15s（leaf op，无子事件）

---

## 10. CPU 时间深度分析：CUDA Runtime 归因

### 10.1 分析方法

对每个关键 cpu_op，查找其时间范围内同线程的 cuda_runtime 事件，
量化其 self time 中有多少是"GPU 同步等待"，多少是"纯 Python 调度开销"。

```python
import bisect
from collections import defaultdict

# 对每个关键 op 类型，收集所有实例的时间区间
key_ops = {
    'CheckpointFunction': {'events': [], 'tid': 2205351},
    'CheckpointFunctionBackward': {'events': [], 'tid': 2207876},
    'autograd::engine::evaluate_function: PostBackwardFunctionModuleBackward':
        {'events': [], 'tid': 2207876},
}

for e in trace_events:
    ts = e.get('ts', 0)
    if ts < step2_start or ts > step2_opt_end:
        continue
    if e.get('ph') != 'X' or e.get('cat') != 'cpu_op':
        continue
    name = e.get('name','')
    if name in key_ops:
        key_ops[name]['events'].append(e)

# 对每个 key op，统计其中的 cuda_runtime 事件
for name, info in key_ops.items():
    events = info['events']
    tid = info['tid']
    total_dur = sum(e.get('dur',0) for e in events)

    # 构建排序区间列表用于二分查找
    intervals = sorted([(e['ts'], e['ts'] + e.get('dur',0)) for e in events])

    rt_agg = defaultdict(lambda: {'count': 0, 'dur': 0})
    for e in trace_events:
        ts = e.get('ts', 0)
        if ts < step2_start or ts > step2_opt_end:
            continue
        if e.get('ph') != 'X' or e.get('cat') != 'cuda_runtime':
            continue
        if e.get('tid') != tid:
            continue
        # 二分查找包含区间
        idx = bisect.bisect_right([iv[0] for iv in intervals], ts) - 1
        if idx >= 0 and intervals[idx][0] <= ts <= intervals[idx][1]:
            rt_agg[e['name']]['count'] += 1
            rt_agg[e['name']]['dur'] += e.get('dur',0)

    print(f"\n=== {name} (count={len(events)}) ===")
    print(f"Total dur: {total_dur/1e6:.3f}s")
    for rn, v in sorted(rt_agg.items(), key=lambda x: -x[1]['dur']):
        print(f"  {rn:<45} cnt={v['count']:>6} dur={v['dur']/1e3:>8.1f}ms")
```

### 10.2 结果

**CheckpointFunction (Forward, 108次, total=13.80s, self=10.55s)**：
```
cudaStreamSynchronize              cnt=21,807  dur=3,349ms  ← GPU 同步等待
cudaLaunchKernel                   cnt=91,525  dur=  271ms  ← kernel 启动
cudaMemcpyAsync                    cnt=40,455  dur=  166ms  ← memcpy 调度
其他                                            dur=   50ms
CUDA runtime 合计                              dur=3,836ms
Python 框架开销 (self - cuda_rt)               ≈6,714ms
```

**CheckpointFunctionBackward (108次, total=21.97s, self=6.30s)**：
```
cudaStreamSynchronize              cnt=34,466  dur=2,342ms
cudaLaunchKernel                   cnt=285,484 dur=  858ms
cudaMemcpyAsync                    cnt=179,139 dur=  748ms
其他                                            dur=  150ms
CUDA runtime 合计                              dur=4,098ms
Python 框架开销 (self - cuda_rt)               ≈2,202ms
```

注意：CUDA runtime 是**包含在 total time 内**的（不仅仅在 self time 内），
因为子 op 中也有 cuda_runtime 调用。上述数字是 key op 整个时间范围内的 cuda_runtime 总量。

**evaluate_function: PostBackwardFunctionModuleBackward (2,772次, total=7.99s)**：
```
cudaMemcpyAsync                    cnt=132,378 dur=  528ms  ← 参数释放相关
cudaLaunchKernel                   cnt= 86,076 dur=  268ms
cudaStreamSynchronize              cnt= 10,202 dur=   53ms
cudaEvent*                                      dur=   73ms
CUDA runtime 合计                              dur=  923ms
```

### 10.3 Self Time 功能分组

将 36.05s self time 按功能意义分组：

| 功能分组 | Self Time(s) | 占比 | 含义 |
|----------|-------------|------|------|
| **ZeRO-3 参数调度 (Python)** | **13.5** | **37.4%** | fetch/release hooks、参数遍历、coordinator |
| **GPU 同步等待** | **5.7** | **15.8%** | cudaStreamSynchronize (等 HtoD 完成) |
| **CUDA op 调度** | **5.2** | **14.4%** | aten::mm/copy_/mul 等 leaf op 的 CPU launch |
| **Autograd engine 开销** | **4.0** | **11.1%** | evaluate_function C++ 调度 |
| **Checkpoint 框架开销** | **3.7** | **10.3%** | RNG 管理、tensor 恢复、autograd init |
| **内存管理** | **1.4** | **3.9%** | empty_strided、empty |
| **其他** | **2.6** | **7.2%** | slice, view, narrow, scalar_dense 等 |

---

## 11. CPU 时间深度分析：Pyinstrument 代码路径细化

### 11.1 Step 2 单 micro-batch 内部分解（pyinstrument）

```python
import json

with open('trace_03/profile/pyinstrument_trace.json') as f:
    data = json.load(f)

root = data['root_frame']

def find_frame(frame, name):
    if name in frame.get('function',''):
        return frame
    for c in frame.get('children', []):
        r = find_frame(c, name)
        if r: return r
    return None

def print_tree(frame, depth=0, min_time=0.05, max_depth=12):
    if depth > max_depth: return
    t = frame.get('time', 0)
    if t < min_time: return
    fn = frame.get('function','')
    fp = frame.get('file_path_short','')
    ln = frame.get('line_no','')
    child_t = sum(c.get('time',0) for c in frame.get('children',[]))
    self_t = t - child_t
    self_str = f"  [self={self_t:.2f}s]" if self_t > 0.05 else ""
    print(f"{'  '*depth}{fn} ({fp}:{ln}) {t:.2f}s{self_str}")
    for c in sorted(frame.get('children', []), key=lambda x: -x.get('time',0)):
        print_tree(c, depth+1, min_time, max_depth)

inner = find_frame(root, '_inner_training_loop')
ts_frames = [c for c in inner.get('children',[]) if 'training_step' in c.get('function','')]
# Step 2 = frames 5-8 (index 4-7)
for ts in ts_frames[4:]:
    print_tree(ts, 0, 0.05, 10)
```

**结果**（稳态 micro-batch，典型值 ~9.4s）：
```
training_step (trainer.py:3981) 9.42s
├── backward (accelerator.py:2708) 5.06s                    [Backward]
│   └── ... → _EngineBase.run_backward (C++ autograd)
└── compute_loss (sft/trainer.py:120) 4.02s                  [Forward]
    └── forward (engine.py:2057) 4.02s
        └── inner (module.py:1791) 4.02s                     [ZeRO-3 hooks]
            ├── forward (peft_model.py:1818) 3.64s            [PEFT → Model]
            │   └── forward (modeling_deepseek_v2.py:494) ...
            │       └── __call__ (modeling_layers.py:60)       [Gradient Checkpointing]
            │           └── checkpoint (checkpoint.py:342) ...
            │               └── forward (checkpoint.py:224)    [27 DecoderLayers]
            ├── _module_forward_post_hook 0.19s                [ZeRO-3 post hook]
            └── _module_forward_pre_hook 0.19s                 [ZeRO-3 pre hook]
```

### 11.2 Gradient Checkpointing 内部（最大实例 14.65s，跨多个 micro-batch 累积）

```
__call__ (modeling_layers.py:60) 14.65s
└── custom_gradient_checkpointing_func (checkpointing.py:83) 14.65s
    └── checkpoint (checkpoint.py:342) → apply → forward (checkpoint.py:224)
        ├── _call_impl → DecoderLayer.forward ×27  (~0.5s/layer)    [各层 forward]
        │   └── inner (module.py:1791)                               [ZeRO-3 hooks per sub-module]
        │       ├── wrapped_func → DecoderLayer.forward (deepseek_v2.py:418)
        │       │   ├── Attention forward (~0.3s)
        │       │   └── MoE/MLP forward (~0.2s)
        │       └── (ZeRO-3 pre/post hooks implicit in inner())
        └── [另有部分层在不同 _call_impl 分支中]
```

每个 DecoderLayer (~0.5s) 内部：ZeRO-3 `pre_sub_module_forward_function` → `fetch_sub_module` → `tensor.to(device)` (HtoD) → `cudaStreamSynchronize` (等待) → 执行计算 → `post_sub_module_forward_function` → `release_sub_module`。

### 11.3 关键源码映射表

| 操作 | 源码路径 | 行号 | 功能 |
|------|---------|------|------|
| CheckpointFunction.forward | `torch/utils/checkpoint.py` | 224 | 保存 RNG → 执行 forward → 保存激活 |
| CheckpointFunction.backward | `deepspeed/.../checkpointing.py` | 581 | 恢复激活 → 重计算 forward → backward |
| PreBackwardFunctionForModule | `deepspeed/.../parameter_offload.py` | 404 | backward 前 fetch 参数 |
| PostBackwardFunctionModule | `deepspeed/.../parameter_offload.py` | 434 | backward 后 release 参数 |
| pre_sub_module_forward_function | `deepspeed/.../parameter_offload.py` | 465 | forward 前 fetch |
| post_sub_module_forward_function | `deepspeed/.../parameter_offload.py` | 485 | forward 后 release |
| fetch_sub_module | `deepspeed/.../partitioned_param_coordinator.py` | 285 | all_gather → wait |
| release_sub_module | `deepspeed/.../partitioned_param_coordinator.py` | 425 | 释放 GPU 内存 |
| LinearFunctionForZeroStage3 | `deepspeed/.../zero/linear.py` | 50 | ZeRO-3 自定义线性层 fwd |
| LinearFunctionForZeroStage3.backward | `deepspeed/.../zero/linear.py` | 74 | ZeRO-3 自定义线性层 bwd |
| _no_gather_coalesced | `deepspeed/.../partition_parameters.py` | 864 | 单卡：tensor.to() 替代 NCCL |
| custom_gradient_checkpointing_func | `LlamaFactory/.../checkpointing.py` | 83 | 只对 trainable 层启用 ckpt |

---

## 12. Step 2 完整时间归因方法（06 文档）

### 12.1 分析思路

将 self-time 的抽象分类（"ZeRO-3 参数调度 37.4%"）进一步分解为具体代码操作，
建立三级层次分类体系：

- **一级**：大门类（框架调度开销 / CPU-GPU 同步等待 / CUDA 算子启动 / 其他）
- **二级**：具体操作（ZeRO-3 权重 fetch 调度 / Autograd 引擎 C++ 调度 / ...）
- **三级**：代码或 aten op（`fetch_sub_module()` Python 遍历 / `aten::mm` CPU dispatch / ...）

### 12.2 Self Time 到具体操作的映射方法

CheckpointFunction self time (10.55s) 的分解依据：
1. 通过 CUDA runtime 分析，提取其中的 `cudaStreamSynchronize` (3.35s) → **同步等待**
2. 剩余 ~7.2s 为 Python 框架代码，根据 pyinstrument 调用栈和 DeepSpeed 源码分析，
   归因为 `fetch_sub_module()` 遍历 + `release_sub_module()` 释放 + coordinator 状态管理

CheckpointFunctionBackward self time (6.30s) 的分解依据：
1. CUDA runtime: cudaStreamSync 2.34s + cudaLaunchKernel 0.86s + cudaMemcpyAsync 0.75s
2. 剩余 ~2.2s: `merge_tensors`、`detach_variable`、RNG 恢复等 Python 开销

### 12.3 四大门类聚合

最终聚合为面向优化的四大门类：

| 门类 | 组成 | 时间(s) | 占比 |
|------|------|---------|------|
| ZeRO-3 参数管理 | fetch 调度 + release 调度 + LinearForZero3 包装 + coordinator | 15.2 | 42.2% |
| 框架/引擎调度 | autograd evaluate_function + checkpoint 管理 | 7.7 | 21.4% |
| CPU-GPU 同步等待 | cudaStreamSync (fwd 3.35s + bwd 2.34s) | 5.7 | 15.8% |
| CUDA op launch + 其他 | aten op dispatch + 内存分配 + 标量同步 + 视图 | 6.9 | 19.2% |

### 12.4 GPU 侧分析

GPU 时间不增加 wall time（CPU 是瓶颈），但用于理解资源利用率：
- GPU kernel 分类来自 nsys sqlite `CUPTI_ACTIVITY_KIND_KERNEL` 表的 `demangledName`
- HtoD 搬运量来自 nsys sqlite `CUPTI_ACTIVITY_KIND_MEMCPY` 表
- GPU 利用率 = kernel time / wall time = 1.99s / 35.5s = 5.6%
