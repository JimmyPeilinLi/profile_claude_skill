# Step 2 CPU 时间深度分析

## 概述

Step 2 稳态 4 个 micro-batch 的 wall time 约 35.5s（nsys NVTX），其中：
- GPU kernel 仅占 1.99s (5.6%)
- 剩余 ~33.5s 由 CPU Python 开销 + HtoD memcpy + cudaSync 组成

本文档深入分析这 ~33.5s 的构成，区分 **self time**（自身开销）与 **total time**（含子调用），
并映射到具体的 DeepSpeed/LlamaFactory 源码。

---

## 一、torch.profiler cpu_op 的 Total Time vs Self Time

### 1.1 关键概念

torch.profiler 记录的 `cpu_op` 事件是**嵌套**的。例如：
```
CheckpointFunctionBackward        (total: 21.97s)
├── PostBackwardFunctionModule... (total: 7.99s)
│   ├── LinearFunctionForZero...  (total: 3.42s)
│   │   └── aten::mm              (total: 2.25s)  ← leaf op, self = total
│   └── aten::copy_               (total: 1.53s)  ← leaf op
└── PreBackwardFunction...        (total: 0.75s)
```

- **Total Time**：事件自身持续时间（包含所有子事件）
- **Self Time**：Total - 所有直接子事件的 Total = 自身真正消耗的 CPU 时间
- 只有 **Self Time** 不会重复计算，所有 self time 之和 = 实际 CPU 执行时间

### 1.2 Step 2 Self Time 排名（所有线程合计）

Total self time = **36.05s**（两个线程合计的 CPU 执行时间）

| 排名 | 操作 | Count | Total(ms) | Self(ms) | Self% | 代码位置 |
|------|------|-------|-----------|----------|-------|----------|
| **1** | **CheckpointFunction** | 108 | 13,797 | **10,548** | **29.3%** | `torch/utils/checkpoint.py:224` forward |
| **2** | **CheckpointFunctionBackward** | 108 | 21,975 | **6,295** | **17.5%** | `checkpointing.py:581` backward |
| **3** | **evaluate_function: PostBackward...** | 2,772 | 7,986 | **3,968** | **11.0%** | autograd 调度开销 |
| **4** | **aten::mm** | 210,992 | 3,152 | **3,152** | **8.7%** | GEMM CPU 调度（leaf op） |
| **5** | **aten::copy_** | 209,233 | 1,527 | **1,527** | **4.2%** | 数据拷贝调度（leaf op） |
| **6** | **PostBackwardFunctionModule...** | 2,772 | 1,181 | **1,094** | **3.0%** | `parameter_offload.py:454` |
| **7** | **LinearFunctionForZeroStage3** | 115,124 | 3,415 | **1,077** | **3.0%** | `zero/linear.py:56` forward |
| **8** | **aten::mul** | 88,170 | 822 | **812** | **2.3%** | 乘法（leaf op） |
| **9** | **PreBackwardFunctionForModule...** | 2,896 | 740 | **636** | **1.8%** | `parameter_offload.py:418` |
| **10** | **LinearFunctionForZeroStage3Bwd** | 57,564 | 2,195 | **595** | **1.7%** | `zero/linear.py:74` backward |
| 11 | aten::add_ | 73,622 | 470 | 470 | 1.3% | |
| 12 | aten::_local_scalar_dense | 37,644 | 433 | 433 | 1.2% | GPU→CPU 标量同步 |
| 13 | aten::add | 51,980 | 424 | 424 | 1.2% | |
| 14 | aten::slice | 211,624 | 485 | 369 | 1.0% | |
| 15 | aten::empty_strided | 111,908 | 350 | 350 | 1.0% | 内存分配 |
| ... | 其他（累计） | | | ~4,045 | 11.2% | |

### 1.3 两个线程的分工

| 线程 | tid | 角色 | 事件数 | Total(s) |
|------|-----|------|--------|----------|
| 主线程 | 2205351 | Forward: CheckpointFunction, LinearForZero3, aten ops | 821,461 | 20.6 |
| Autograd 线程 | 2207876 | Backward: CheckpointFunctionBackward, PostBackward, autograd engine | 2,932,110 | 77.2 |

注意：autograd 线程的 total time (77.2s) > wall time (35.5s)，因为 total time 含嵌套重复计算。
实际 self time 才是不重叠的。

---

## 二、各关键操作的深度解析

### 2.1 CheckpointFunction (Forward) — Self Time 10.55s (29.3%)

**源码**：`torch/utils/checkpoint.py:224` (`CheckpointFunction.forward`)

**它做什么**：PyTorch 的 gradient checkpointing —— forward 时不保存中间激活，
backward 时重新运行 forward 计算。每个 DecoderLayer 对应一次 `CheckpointFunction.apply()`。

**Self Time 的构成**：

CheckpointFunction.forward 在主线程（tid=2205351）执行。其 self time (10.55s) 含义是：
在该函数的时间跨度内，扣除所有子 cpu_op 后剩余的时间。

通过分析其中的 CUDA runtime 调用：
```
CheckpointFunction (108次, total=13.80s):
  cudaStreamSynchronize    cnt=21,807  dur=3,349ms  ← GPU 同步等待
  cudaLaunchKernel         cnt=91,525  dur=  271ms  ← kernel 启动
  cudaMemcpyAsync          cnt=40,455  dur=  166ms  ← memcpy 调度
  其他 cuda_runtime                     dur=   50ms
  CUDA runtime 合计                     dur=3,836ms
```

Self time 10.55s 中的分解：
- **cudaStreamSynchronize**: 3.35s — CPU 等待 GPU 完成参数搬运/计算
- **Python 框架开销**: ~7.2s — ZeRO-3 hooks (pre/post forward)、参数 coordinator 调度、
  `iter_params()` 遍历、`fetch_sub_module()`/`release_sub_module()` 中的 Python 逻辑

**代码路径**（pyinstrument 映射）：
```
CheckpointFunction.forward (torch/utils/checkpoint.py:224)
  → run_function(*inputs_cuda)          # 实际执行 DecoderLayer.forward
    → inner (module.py:1791)            # nn.Module.__call__ 的 hook 机制
      ├── pre_sub_module_forward_function (parameter_offload.py:465)
      │   └── fetch_sub_module (partitioned_param_coordinator.py:285)
      │       ├── __all_gather_params → _no_gather_coalesced → tensor.to(device)  [HtoD]
      │       └── wait for params (cudaStreamSynchronize)
      ├── DecoderLayer.forward (modeling_deepseek_v2.py:418)
      │   ├── Attention (modeling_deepseek_v2.py:338)
      │   └── MoE/MLP layers
      └── post_sub_module_forward_function (parameter_offload.py:485)
          └── release_sub_module (partitioned_param_coordinator.py:425)
```

**为什么 self time 这么大**：每次进出一个子模块，ZeRO-3 都要：
1. 调用 `fetch_sub_module()` → Python 遍历参数 → 调度 HtoD memcpy
2. `cudaStreamSynchronize` 等待参数到位
3. 执行计算
4. 调用 `release_sub_module()` → Python 遍历参数 → 释放 GPU 内存

27 个 DecoderLayer × 多个子模块（Attention + MoE 等） = 大量 Python 调度开销。
这些 Python 调度代码本身不是 aten op，所以都计入了 CheckpointFunction 的 self time。

---

### 2.2 CheckpointFunctionBackward — Self Time 6.30s (17.5%)

**源码**：`deepspeed/runtime/activation_checkpointing/checkpointing.py:581`

**它做什么**：gradient checkpointing 的 backward 阶段。核心步骤：
1. 恢复保存的激活（`t.saved_data.to(device)`）
2. **重新运行 forward**（`ctx.run_function(*detached_inputs)`）以重建计算图
3. 执行 `torch.autograd.backward(outputs, grads)` 计算梯度

**Self Time 的构成**：

在 autograd 线程（tid=2207876）执行。CUDA runtime 分析：
```
CheckpointFunctionBackward (108次, total=21.97s):
  cudaStreamSynchronize    cnt=34,466  dur=2,342ms  ← 等待重计算和梯度计算
  cudaLaunchKernel         cnt=285,484 dur=  858ms  ← 重计算+bwd kernel 启动
  cudaMemcpyAsync          cnt=179,139 dur=  748ms  ← 重计算需要重新搬运参数
  CUDA runtime 合计                     dur=4,098ms
```

Self time 6.30s 分解：
- **cudaStreamSynchronize**: 2.34s — 等待重计算/梯度计算完成
- **Python 框架开销**: ~3.96s — 包括：
  - 重建 detached inputs（`merge_tensors`, `detach_variable`）
  - RNG 状态保存/恢复（`torch.set_rng_state`）
  - `torch.autograd.backward()` 的 Python 侧初始化
  - ZeRO-3 hooks 在重计算过程中的 Python 调度

**代码路径**：
```
CheckpointFunctionBackward.backward (checkpointing.py:581)
  ├── 恢复 saved tensors: t.saved_data.to(device)        # 激活从 CPU 搬回 GPU
  ├── 恢复 RNG 状态: torch.set_rng_state()
  ├── 重新 forward: ctx.run_function(*detached_inputs)    # 重建计算图
  │   └── (同 forward 路径, 再次触发 ZeRO-3 fetch/release hooks)
  ├── 恢复 RNG 状态
  └── torch.autograd.backward(outputs, grads)             # 实际 backward
      └── _EngineBase.run_backward (C++ autograd engine)
          ├── PostBackwardFunctionModuleBackward × 多次
          ├── LinearFunctionForZeroStage3Backward × 多次
          └── PreBackwardFunctionForModuleBackward × 多次
```

---

### 2.3 autograd::evaluate_function: PostBackwardFunctionModuleBackward — Self Time 3.97s (11.0%)

**源码**：`deepspeed/runtime/zero/parameter_offload.py:434`

**这是 autograd engine 调用 `PostBackwardFunctionModule.backward()` 的包装。**

`PostBackwardFunctionModule` 是 ZeRO-3 在每个子模块 forward 时通过 `register_forward_pre_hook`
注入的 autograd Function。当 backward 到达该模块时，它触发 `post_sub_module_backward_function()`：

```python
# parameter_offload.py:517
def post_sub_module_backward_function(self, sub_module):
    # 释放该子模块的参数（从 GPU 释放回 CPU）
    self.get_param_coordinator().release_sub_module(sub_module, forward=False)
```

Self time 3.97s 全部是 autograd engine 的 **C++ 调度开销**：
```
evaluate_function wrapper (2,772次, total=7.99s):
  cudaMemcpyAsync          cnt=132,378 dur=  528ms  ← 参数释放相关
  cudaLaunchKernel         cnt= 86,076 dur=  268ms
  cudaStreamSynchronize    cnt= 10,202 dur=   53ms
  cudaEventRecord/Wait                  dur=   73ms
  CUDA runtime 合计                     dur=  923ms
```

Self time 3.97s = total 7.99s - 内部子 op 时间 4.02s。
这 3.97s 主要是 autograd engine evaluate_function 本身的 C++ 开销（查找/调度 grad_fn，
管理 saved tensors 引用计数等），以及 `release_sub_module()` 中 Python 遍历参数、
调用 `__release_param()` 的开销。

**为什么次数这么多**：2,772 = 4 micro-batches × (27 layers × ~26 子模块/层)。
每个 DecoderLayer 的每个子模块（RMSNorm, Attention, MoE gate, 每个 Expert MLP 等）
都有一对 Pre/PostBackwardFunction hook。

---

### 2.4 PostBackwardFunctionModuleBackward — Self Time 1.09s (3.0%)

这是 `PostBackwardFunctionModule.backward()` 函数本身（不含 autograd evaluate_function 包装）。

```python
# parameter_offload.py:454
@staticmethod
def backward(ctx, *args):
    ctx.module.ds_grads_remaining -= 1
    if ctx.module.ds_grads_remaining == 0:
        ctx.post_backward_function(ctx.module)     # → _run_after_backward_function
    return args                                     #   → post_sub_module_backward_function
                                                    #     → release_sub_module()
```

当 `ds_grads_remaining == 0`（最后一个梯度到达时），调用 `release_sub_module()`：
```python
# partitioned_param_coordinator.py:425
def release_sub_module(self, submodule, forward=False):
    params_to_release = self.__params_to_release(...)   # 查找需要释放的参数
    for param in iter_params(submodule, recurse=...):
        param.ds_active_sub_modules.discard(submodule.ds_id)
        if param.ds_id in params_to_release:
            self.__release_param(param, free_data)       # 释放 GPU 内存
```

Self time 1.09s = Python 遍历参数 + 引用计数管理 + 调用 `__release_param`。

---

### 2.5 PreBackwardFunctionForModuleBackward — Self Time 636ms (1.8%)

**源码**：`deepspeed/runtime/zero/parameter_offload.py:404`

在 backward 进入每个子模块前触发，负责 **fetch 参数到 GPU**：

```python
# parameter_offload.py:418
@staticmethod
def backward(ctx, *args):
    ctx.pre_backward_function(ctx.module)   # → _run_before_backward_function
    return args                              #   → pre_sub_module_backward_function
                                             #     → fetch_sub_module()
```

```python
# parameter_offload.py:503
def pre_sub_module_backward_function(self, sub_module):
    param_coordinator = self.get_param_coordinator()
    param_coordinator.trace_prologue(sub_module)
    param_coordinator.fetch_sub_module(sub_module, forward=False)
```

`fetch_sub_module()`（partitioned_param_coordinator.py:285）：
1. 遍历子模块参数 `iter_params()`
2. 发起 `__all_gather_params()` → `_no_gather_coalesced()` → `tensor.to(device)` (HtoD memcpy)
3. 等待搬运完成 (`param.ds_status == AVAILABLE`)
4. 可选 prefetch 下一个模块

CUDA runtime 分析显示 `cudaMemcpyAsync` 占 34.7ms（仅 CPU 调度时间），
说明 pre_backward 主要是 **启动** memcpy 而非等待。等待在更上层的 CheckpointFunctionBackward 中。

---

### 2.6 LinearFunctionForZeroStage3 (Forward) — Self Time 1.08s (3.0%)

**源码**：`deepspeed/runtime/zero/linear.py:50`

```python
class LinearFunctionForZeroStage3(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias=None):
        ctx.save_for_backward(input, weight, bias)
        if input.dim() == 2 and bias is not None:
            ret = torch.addmm(bias, input, weight.t())
        else:
            output = input.matmul(weight.t())
            if bias is not None:
                output += bias
            ret = output
        return ret
```

Self time 1.08s = 115,124 次调用 × ~9.4μs/call 的 Python 开销。
这是 `save_for_backward`、条件判断、`torch.addmm`/`matmul` 调度的纯 Python 成本。

**为什么 115K 次调用**：4 micro-batches × (fwd + grad_ckpt_recompute) × 27 layers × 多个线性层/layer。
MoE 架构中每个 expert 有 3 个线性层（gate_proj, up_proj, down_proj），64 experts × 26 MoE layers = 巨大的调用次数。

---

### 2.7 LinearFunctionForZeroStage3Backward — Self Time 595ms (1.7%)

**源码**：`deepspeed/runtime/zero/linear.py:74`

```python
@staticmethod
def backward(ctx, grad_output):
    input, weight, bias = ctx.saved_tensors
    if ctx.needs_input_grad[0]:
        grad_input = grad_output.matmul(weight)        # dX = dY × W
    if ctx.needs_input_grad[1]:
        grad_weight = grad_output.t().matmul(input)    # dW = dY^T × X
    if bias is not None and ctx.needs_input_grad[2]:
        grad_bias = grad_output.sum(0)                 # db = sum(dY)
    return grad_input, grad_weight, grad_bias
```

Self time 595ms = 57,564 次 × ~10.3μs/call。saved_tensors 解包 + `needs_input_grad` 检查。

---

### 2.8 aten::mm — Self Time 3.15s (8.7%)

这是 leaf op（无子事件），self time = total time。

210,992 次 `aten::mm` 调用，平均 14.9μs/call。这是 **CPU 侧调度 CUDA kernel 的时间**，
包括：参数检查、选择 kernel、调用 `cudaLaunchKernel`。
实际 GPU 执行时间在 nsys 的 kernel 统计中（cutlass GEMM 合计 1.36s）。

---

### 2.9 aten::copy_ — Self Time 1.53s (4.2%)

209,233 次调用，平均 7.3μs/call。主要来源：
- ZeRO-3 `tensor.to(device)` 内部的 `copy_`（CPU→GPU 参数搬运）
- 梯度累积时的 `copy_`
- 类型转换

---

## 三、时间嵌套关系图

### 3.1 Forward 路径 (主线程 tid=2205351)

```
training_step                                    ~9.5s (per micro-batch, pyinstrument)
├── compute_loss → model.forward                 ~3.8s
│   └── gradient_checkpointing_func              ~3.7s
│       └── CheckpointFunction.forward           ~3.4s  (total, torch.profiler)
│           ├── [self: ZeRO-3 hooks Python调度]    ~2.6s  ← Python 遍历参数、sync 等待
│           │   包含:
│           │   ├── cudaStreamSynchronize          ~0.83s  ← 等待 HtoD 完成
│           │   ├── ZeRO-3 fetch/release Python    ~1.8s   ← iter_params, coordinator
│           │   └── 其他 (rng state, etc)
│           ├── LinearFunctionForZeroStage3 × ~1068
│           │   ├── [self: Python dispatch]         ~0.27s
│           │   └── aten::mm (GEMM dispatch)        ~0.79s  → GPU: cutlass GEMM
│           ├── aten::copy_ (HtoD memcpy dispatch)  ~0.38s  → GPU: 9.8s HtoD
│           ├── aten::mul, add, etc                 ~0.3s
│           └── PostBackwardFunctionModule.fwd      微小
│               └── (只是设置 hook, 几乎无开销)
└── backward                                     ~5.1s
    └── (见 backward 路径)
```

### 3.2 Backward 路径 (autograd 线程 tid=2207876)

```
_EngineBase.run_backward (C++ autograd engine)
  ├── CheckpointFunctionBackward × 27           ~21.97s total
  │   ├── [self: 重计算调度 + RNG + autograd init]  ~6.30s
  │   │   包含:
  │   │   ├── cudaStreamSynchronize               ~2.34s  ← 等待重计算完成
  │   │   ├── 恢复 saved tensors .to(device)       ~0.2s
  │   │   ├── RNG state save/restore               ~0.1s
  │   │   └── Python 框架调度                       ~3.66s
  │   ├── (重计算 forward: 同 forward 路径)
  │   │   └── LinearFunctionForZeroStage3 × ~1068  含 ZeRO-3 hooks
  │   ├── evaluate_function: PostBackward × ~26     ~3.97s self
  │   │   ├── PostBackwardFunctionModule.bwd        ~1.09s self
  │   │   │   └── release_sub_module()
  │   │   │       └── __release_param() × params
  │   │   └── evaluate_function C++ overhead         ~2.88s
  │   ├── LinearFunctionForZeroStage3Backward × ~534
  │   │   ├── [self: Python dispatch]               ~0.15s
  │   │   └── aten::mm (grad GEMM dispatch)         ~0.56s
  │   └── PreBackwardFunction × ~26                 ~0.64s self
  │       └── fetch_sub_module()
  │           └── __all_gather_params → tensor.to()
  └── evaluate_function: PostBackward (top-level modules)
```

---

## 四、Self Time 按功能分组

将 36.05s self time 按**功能意义**重新分组：

| 功能分组 | Self Time(s) | 占比 | 含义 |
|----------|-------------|------|------|
| **ZeRO-3 参数调度 (Python)** | **13.5** | **37.4%** | CheckpointFunc self 中的 Python 部分 + Pre/PostBackward self + LinearForZero3 self |
| **GPU 同步等待** | **5.7** | **15.8%** | cudaStreamSynchronize (等待 HtoD memcpy + kernel 完成) |
| **CUDA op 调度** | **5.2** | **14.4%** | aten::mm + aten::copy_ + aten::mul + 其他 leaf aten ops 的 CPU launch 时间 |
| **Autograd engine 开销** | **4.0** | **11.1%** | evaluate_function 包装器的 C++ 调度 |
| **Checkpoint 框架开销** | **3.7** | **10.3%** | CheckpointFunctionBackward self 中的 RNG/tensor 管理 |
| **内存管理** | **1.4** | **3.9%** | empty_strided + empty + 其他内存分配 |
| **其他** | **2.6** | **7.2%** | slice, as_strided, view, narrow, scalar_dense 等 |

### 关键洞察

1. **ZeRO-3 参数调度是最大单一瓶颈（37.4%）**
   - 每个子模块进出都要遍历参数、管理状态、调度搬运
   - MoE 架构放大了这个问题：64 experts/layer → 大量子模块 hook 调用

2. **GPU 同步等待（15.8%）**是 CPU 被迫等待 GPU 的时间
   - 主要等待 HtoD memcpy 完成（参数从 CPU 搬到 GPU）
   - PCIe Gen4 x16 已打满 ~25GB/s，这是硬件瓶颈

3. **CUDA op 调度（14.4%）**是不可避免的开销
   - 21 万次 aten::mm 调用，每次 ~15μs CPU 调度 + ~9.5μs GPU 执行
   - CPU 调度时间已超过 GPU 实际执行时间（3.15s vs 1.36s GPU kernel time）

4. **Gradient checkpointing 的重计算**不仅消耗 GPU 时间，
   更重要的是让 CPU 侧的所有开销（ZeRO-3 hooks、op 调度）翻倍

---

## 五、与 nsys / pyinstrument 的交叉验证

| 指标 | torch.profiler (self time) | nsys sqlite | pyinstrument |
|------|---------------------------|-------------|--------------|
| Forward CPU 时间 | CheckpointFunc self: 10.55s | - | ~3.8s/mb × 4 ≈ 15.2s |
| Backward CPU 时间 | CheckpointFuncBwd self: 6.30s | - | ~5.1s/mb × 4 ≈ 20.4s |
| GPU sync 等待 | cudaStreamSync 5.72s | sync 5.78s | 不可见 |
| HtoD 调度/实际 | copy_ self 1.53s (CPU) | HtoD **9.80s** (GPU) | 不可见 |
| 每 micro-batch wall | - | fwd ~3.5s + bwd ~5.3s (NVTX) | ~9.5s |

**时间对应关系**：
- pyinstrument 的 ~15.2s forward = torch.profiler 的 CheckpointFunction total 13.80s + 其他 forward 框架
- pyinstrument 的 ~20.4s backward = CheckpointFunctionBackward total 21.97s（吻合）
- CPU self time 36.05s > wall time 35.5s：因为两个线程有少量并行

---

## 六、代码路径汇总表

| 操作 | 源码文件 | 行号 | 功能 |
|------|---------|------|------|
| CheckpointFunction.forward | `torch/utils/checkpoint.py` | 224 | 保存 RNG 状态 → 执行 forward → 保存激活 |
| CheckpointFunction.backward | `deepspeed/runtime/activation_checkpointing/checkpointing.py` | 581 | 恢复激活 → 重新 forward → autograd.backward |
| PreBackwardFunctionForModule | `deepspeed/runtime/zero/parameter_offload.py` | 404 | backward 前 fetch 参数到 GPU |
| PostBackwardFunctionModule | `deepspeed/runtime/zero/parameter_offload.py` | 434 | backward 后释放参数回 CPU |
| pre_sub_module_forward_function | `deepspeed/runtime/zero/parameter_offload.py` | 465 | forward 前 fetch |
| post_sub_module_forward_function | `deepspeed/runtime/zero/parameter_offload.py` | 485 | forward 后 release |
| pre_sub_module_backward_function | `deepspeed/runtime/zero/parameter_offload.py` | 503 | backward 前 fetch |
| post_sub_module_backward_function | `deepspeed/runtime/zero/parameter_offload.py` | 517 | backward 后 release |
| fetch_sub_module | `deepspeed/runtime/zero/partitioned_param_coordinator.py` | 285 | 发起 all_gather → wait |
| release_sub_module | `deepspeed/runtime/zero/partitioned_param_coordinator.py` | 425 | 释放参数 GPU 内存 |
| LinearFunctionForZeroStage3 | `deepspeed/runtime/zero/linear.py` | 50 | ZeRO-3 自定义线性层 fwd |
| LinearFunctionForZeroStage3.backward | `deepspeed/runtime/zero/linear.py` | 74 | ZeRO-3 自定义线性层 bwd |
| _no_gather_coalesced | `deepspeed/runtime/zero/partition_parameters.py` | 864 | 单卡：tensor.to(device) 替代 NCCL |
| custom_gradient_checkpointing_func | `LlamaFactory/.../checkpointing.py` | 83 | 只对 trainable 层启用 checkpointing |
