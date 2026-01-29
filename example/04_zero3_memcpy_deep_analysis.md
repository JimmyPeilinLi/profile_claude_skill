# ZeRO-3 + CPU Offload 参数搬运深度分析

## 一、前次分析的重大修正

### nsys JSON 导出的 "Kernel2" 名称截断问题

前次分析中，nsys JSON 导出的 kernel name 被截断为 `Kernel2`，被错误归类为 "NCCL AllGather"。
通过查询 nsys sqlite 数据库的 `demangledName` 字段，发现其完整名称为：

```
void cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_tn_align8>(...)
```

**`Kernel2` 实际上是 cutlass GEMM kernel**，是矩阵乘法的计算核心，不是 NCCL 通信。

### 单卡 ZeRO-3 的真实瓶颈：CPU→GPU Memcpy

通过 nsys sqlite 的 `CUPTI_ACTIVITY_KIND_MEMCPY` 表，发现真正的时间杀手是 **HtoD (CPU→GPU) 数据传输**：

| 活动类型 | 时间(s) | 占比 | 数据量 |
|----------|---------|------|--------|
| **HtoD Memcpy (CPU→GPU)** | **9.80** | **24.2%** | **243 GB** |
| CPU Python 开销 | 22.8 | 56.2% | - |
| GPU Sync 等待 | 5.78 | 14.3% | - |
| GPU Kernel 计算 | 1.99 | 4.9% | - |
| DtoH Memcpy (GPU→CPU) | 0.14 | 0.3% | 1.7 GB |
| DtoD Memcpy (GPU内) | 0.05 | 0.1% | 2.6 GB |
| **合计 wall time** | **40.5** | **100%** | |

---

## 二、修正后的 GPU Kernel 时间分解

### Forward (Step 2, 4 micro-batches)

Total: **506.0ms**

| 类别 | Count | Time(ms) | 占比 |
|------|-------|----------|------|
| GEMM (TN layout - forward/bwd-input) | 42,890 | 310.2 | 61.3% |
| GEMM (MoE Expert MLP w/ ReLU) | 10,355 | 64.1 | 12.7% |
| Elementwise Mul | 25,500 | 26.5 | 5.2% |
| Elementwise Add | 22,869 | 24.4 | 4.8% |
| SplitK Reduce (GEMM epilogue) | 17,547 | 23.5 | 4.6% |
| Other | 3,780 | 15.3 | 3.0% |
| Elementwise (other) | 10,606 | 13.5 | 2.7% |
| GEMM (other) | 543 | 6.0 | 1.2% |
| Sort/TopK (MoE gate) | 208 | 2.6 | 0.5% |
| FlashAttention Forward | 108 | 1.2 | 0.2% |
| Softmax Forward | 105 | 0.6 | 0.1% |

### Backward (Step 2, 4 micro-batches)

Total: **1,484.5ms**

| 类别 | Count | Time(ms) | 占比 |
|------|-------|----------|------|
| GEMM (MoE Expert MLP w/ ReLU) | 33,654 | 405.0 | 27.3% |
| GEMM (TN layout - forward/bwd-input) | 42,890 | 317.9 | 21.4% |
| GEMM (NN layout - backward weight) | 29,761 | 191.2 | 12.9% |
| Elementwise Add | 86,231 | 106.9 | 7.2% |
| GEMM (NT layout) | 35,757 | 72.4 | 4.9% |
| Reduction (norm/sum) | 11,438 | 68.6 | 4.6% |
| Elementwise (other) | 47,848 | 68.2 | 4.6% |
| Elementwise Mul | 59,231 | 67.9 | 4.6% |
| SplitK Reduce (GEMM epilogue) | 35,121 | 49.1 | 3.3% |
| Copy kernel | 21,792 | 44.0 | 3.0% |
| FlashAttention Backward | 108 | 12.3 | 0.8% |

### Combined (Forward + Backward)

Total: **1,990.5ms** (wall time 35.3s, GPU 利用率 5.6%)

| 类别 | Count | Time(ms) | 占比 |
|------|-------|----------|------|
| **GEMM (TN layout)** | 85,780 | **628.1** | **31.6%** |
| **GEMM (MoE Expert MLP w/ ReLU)** | 44,009 | **469.1** | **23.6%** |
| GEMM (NN layout - bwd weight) | 29,761 | 191.2 | 9.6% |
| Elementwise Add | 109,100 | 131.3 | 6.6% |
| Elementwise Mul | 84,731 | 94.4 | 4.7% |
| Elementwise (other) | 58,454 | 81.8 | 4.1% |
| SplitK Reduce (GEMM epilogue) | 52,668 | 72.6 | 3.6% |
| GEMM (NT layout) | 35,757 | 72.4 | 3.6% |
| Reduction (norm/sum) | 11,978 | 71.1 | 3.6% |
| Copy kernel | 22,337 | 45.8 | 2.3% |
| FlashAttention Backward | 108 | 12.3 | 0.6% |
| Cat/Concat | 1,378 | 6.1 | 0.3% |
| Sort/TopK (MoE gate) | 520 | 5.8 | 0.3% |
| FlashAttention Forward | 216 | 2.5 | 0.1% |

**修正后结论**：GEMM 合计占 GPU kernel 时间的 **68.5%**（1360.8ms），是实际计算的主体。
但 GPU kernel 只占 wall time 的 5.6%，其余时间全在搬数据和等待。

---

## 三、DeepSeek-V2-Lite 模型结构与 ZeRO-3 搬运分析

### 3.1 模型架构概览

```
DeepSeek-V2-Lite-Chat (15.7B params, bf16 = 31.4GB)
│
├── Embedding: vocab=102400 × hidden=2048        [209.7M params, 0.4GB]
│
├── Layer 0: Dense Layer (标准 Transformer)
│   ├── MLA Attention                             [13.2M params]
│   │   ├── q_proj: 2048 → 3072 (16 heads × 192)
│   │   ├── kv_b_proj: 512 → (128+64)×16 = 3072  (KV LoRA 解压)
│   │   ├── kv_a_proj_with_mqa: 2048 → 576        (KV LoRA 压缩)
│   │   └── o_proj: 2048 → 2048
│   └── Dense MLP                                 [67.2M params]
│       ├── gate_proj: 2048 → 10944
│       ├── up_proj:   2048 → 10944
│       └── down_proj: 10944 → 2048
│
├── Layers 1-26: MoE Layers (×26)     ← 占 95% 参数量
│   ├── MLA Attention (同上)                      [13.2M × 26 = 343M params]
│   └── MoE FFN                                   [每层 554M params]
│       ├── Gate: 2048 → 64 (路由器)              [0.13M]
│       ├── Shared Experts (×2, 始终激活)
│       │   ├── gate_proj: 2048 → 1408           [每个 2.9M]
│       │   ├── up_proj:   2048 → 1408
│       │   └── down_proj: 1408 → 2048
│       └── Routed Experts (×64, top-6 激活)
│           ├── gate_proj: 2048 → 1408           [每个 2.9M × 64]
│           ├── up_proj:   2048 → 1408
│           └── down_proj: 1408 → 2048
│       共: 66 experts × 8.6M = 567M params/layer
│
├── Final LayerNorm                               [2048 params]
└── LM Head: 2048 → 102400                       [209.7M params]
```

### 3.2 参数分布

| 组件 | 参数量 | 大小(bf16) | 占比 |
|------|--------|-----------|------|
| Embedding + LM Head | 419M | 0.8GB | 2.7% |
| Attention (27 layers) | 357M | 0.7GB | 2.3% |
| Dense MLP (Layer 0) | 67M | 0.1GB | 0.4% |
| **MoE Experts (Layer 1-26)** | **14.85B** | **29.7GB** | **94.6%** |
| └── 26 layers × 64 routed experts | 14.42B | 28.8GB | 91.9% |
| └── 26 layers × 2 shared experts | 0.43B | 0.9GB | 2.7% |

**94.6% 的参数在 MoE experts 中。**

---

## 四、ZeRO-3 + CPU Offload 参数搬运流程

### 4.1 单卡场景下的搬运机制

```
                          ┌─────────────────────────────────────┐
                          │          CPU (Host Memory)          │
                          │                                     │
                          │  ┌─────────────────────────────┐   │
                          │  │  param.ds_tensor (分区存储)  │   │
                          │  │  Layer 0: Attn  67MB         │   │
                          │  │  Layer 0: MLP   134MB        │   │
                          │  │  Layer 1: Attn  67MB         │   │
                          │  │  Layer 1: MoE   1.1GB        │   │
                          │  │    ├─ gate     0.3MB         │   │
                          │  │    ├─ shared×2  12MB         │   │
                          │  │    └─ routed×64 369MB        │   │
                          │  │  ...                         │   │
                          │  │  Layer 26: MoE  1.1GB        │   │
                          │  │  Total: ~31.4GB              │   │
                          │  └─────────────────────────────┘   │
                          └──────────┬──────────────────────────┘
                                     │
                      ┌──────────────┴──────────────┐
                      │   PCIe Gen4 x16 (~25 GB/s)  │
                      │   实测: 243GB / 9.8s ≈ 25GB/s │
                      └──────────────┬──────────────┘
                                     │
                          ┌──────────┴──────────────────────────┐
                          │         GPU (RTX 4090, 48GB)        │
                          │                                     │
                          │  活动窗口 (一次只放一层的参数):      │
                          │  ┌───────────────────────────┐     │
                          │  │ 当前层全部参数 (临时)      │     │
                          │  │ MoE层: ~1.1GB             │     │
                          │  │ Dense层: ~0.2GB           │     │
                          │  └───────────────────────────┘     │
                          │                                     │
                          │  常驻: activations, gradients,      │
                          │        optimizer states (部分)      │
                          └─────────────────────────────────────┘
```

### 4.2 单个 Micro-batch 的搬运时序

```
时间 ──────────────────────────────────────────────────────────────→

Forward Pass (gradient checkpointing 关闭时只执行一次):
┌─────────┬─────────┬─────────┬─────────┬───┬──────────┐
│ Layer 0  │ Layer 1  │ Layer 2  │ Layer 3  │...│ Layer 26  │
│ fetch→   │ fetch→   │ fetch→   │ fetch→   │   │ fetch→    │
│ compute→ │ compute→ │ compute→ │ compute→ │   │ compute→  │
│ release  │ release  │ release  │ release  │   │ release   │
└─────────┴─────────┴─────────┴─────────┴───┴──────────┘

每个 Layer 的 fetch-compute-release 周期:
  ┌──────────────────────────────────────────────┐
  │ fetch:   CPU→GPU memcpy (ds_tensor → param)  │  ← PCIe 瓶颈
  │          MoE层: ~1.1GB, 耗时 ~44ms @25GB/s   │
  │ compute: GPU kernel 执行 (GEMM, etc.)        │  ← 很快
  │          MoE层 forward: ~3-5ms               │
  │ release: 释放 GPU 上的完整参数               │
  │          (反向传播前不需要 DtoH)              │
  └──────────────────────────────────────────────┘

Backward Pass (含 gradient checkpointing 重计算):
┌──────────┬───┬─────────┬─────────┬─────────┬─────────┐
│ Layer 26  │...│ Layer 2  │ Layer 1  │ Layer 0  │         │
│ RE-fetch→ │   │ RE-fetch→│ RE-fetch→│ RE-fetch→│         │
│ recompute→│   │ recompute│ recompute│ recompute│ ← grad ckpt
│ grad comp │   │ grad comp│ grad comp│ grad comp│
│ release   │   │ release  │ release  │ release  │
└──────────┴───┴─────────┴─────────┴─────────┴─────────┘
```

### 4.3 一个 Micro-batch 的完整搬运量

```
单次 Forward:
  27 layers × avg ~1.1GB/layer (MoE层) ≈ 约 31GB CPU→GPU

Backward (含 gradient checkpointing):
  27 layers × recompute forward (又搬一次) + backward gather ≈ 约 31GB × 2 = 62GB

总计单个 micro-batch: ~31 + 62 ≈ 93GB (理论)
实测: 243GB / 4 micro-batches = 60.8GB/micro-batch

差异原因:
  - gradient checkpointing 不是对所有层都重计算
  - 部分参数可能被 prefetch 提前搬运
  - prefetch 可能导致部分参数被搬运后又释放再搬运
```

### 4.4 为什么单卡还要走这个流程？

```
问题: 单卡 world_size=1，ZeRO-3 不需要通信，为什么还这么慢？

答案: ZeRO-3 + CPU Offload 的核心设计是:
  ┌─────────────────────────────────────────────────────┐
  │  参数在 CPU 上存储 → 需要时搬到 GPU → 用完释放回 CPU  │
  └─────────────────────────────────────────────────────┘

这个 "搬运" 在单卡时不走 NCCL AllGather，而是走 NoGatherCoalescedHandle:
  param.ds_tensor.data.to(device='cuda', non_blocking=True)

代码路径 (partition_parameters.py:1438):
  if self.num_partitions == 1:   # 单卡
      return _no_gather_coalesced(params)  # 不走NCCL，直接 .to()
  else:
      return _all_gather_coalesced(params)  # 多卡走NCCL

但 .to() 仍然需要走 PCIe 总线，每个 micro-batch 搬运 ~61GB!
PCIe Gen4 x16 带宽上限 ~25 GB/s → 至少需要 2.4s/micro-batch 纯搬运时间

实测 HtoD 时间: 9.8s / 4 micro-batches = 2.45s/micro-batch (与理论吻合)
```

### 4.5 DeepSeek-V2-Lite MoE 为什么搬运量特别大？

```
关键: MoE 架构的参数量远大于 Dense 模型

等效 Dense 模型 (同 hidden_size, 同层数):
  27 layers × (13.2M attn + 67.2M mlp) = 2.17B params → 4.3GB

DeepSeek-V2-Lite MoE:
  1 dense layer + 26 MoE layers
  MoE 每层: 64 routed + 2 shared = 66 experts
  每个 expert: 3 × (2048 × 1408) = 8.6M params
  MoE 每层: 66 × 8.6M + 13.2M attn = 581M params → 1.16GB
  总计: 15.7B params → 31.4GB

放大倍数: 31.4GB / 4.3GB = 7.3×

但推理时每个 token 只激活 top-6 experts (6/64 = 9.4%)
所以 "活跃参数" 只有:
  26 × (13.2M + 2×8.6M + 6×8.6M) = 26 × (13.2M + 68.8M) = 2.13B

然而 ZeRO-3 offload 不区分活跃/非活跃 expert！
它对每层的 ALL 64 experts 都做 CPU→GPU 搬运，
因为参数是按 module 整体 fetch 的。

这意味着:
  ┌────────────────────────────────────────────────────────────┐
  │ ZeRO-3 每层搬运: 66 experts × 8.6M params = 567M params   │
  │ 实际计算只用:     8 experts × 8.6M params = 69M params    │
  │                                                            │
  │ 搬运浪费率: (567 - 69) / 567 = 87.8%                     │
  │ 每层搬了 87.8% 的无用参数到 GPU !!!                       │
  └────────────────────────────────────────────────────────────┘
```

---

## 五、完整时间预算（Step 2 稳态）

```
Step 2 总 wall time: 40.5s (4 micro-batches + optimizer step)

┌─────────────────────────────────────────────────────────┐
│                    40.5s 完整分解                        │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ████████████████████████████████████████░░░░░  56.2%   │
│  CPU Python 开销 (22.8s)                                │
│  - DeepSpeed ZeRO-3 hooks (pre/post forward/backward)  │
│  - gradient checkpointing 调度                          │
│  - autograd 引擎 Python 层                              │
│  - parameter coordinator (fetch/release 调度)           │
│                                                         │
│  ██████████████████████████░░░░░░░░░░░░░░░░░░  24.2%   │
│  HtoD Memcpy - CPU→GPU 参数搬运 (9.8s, 243GB)          │
│  - 每 micro-batch ~61GB                                 │
│  - PCIe Gen4 x16 带宽打满 (~25GB/s)                    │
│                                                         │
│  ████████████████░░░░░░░░░░░░░░░░░░░░░░░░░░░  14.3%   │
│  cudaStreamSynchronize (5.8s)                           │
│  - CPU 等待 GPU 完成                                    │
│  - 主要在 aten::item (标量同步) 和参数释放时            │
│                                                         │
│  ██░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   4.9%   │
│  GPU Kernel 计算 (1.99s)                                │
│  - GEMM: 1.36s (68.5%)                                 │
│  - Elementwise: 0.39s (19.3%)                           │
│  - Reduction: 0.07s (3.6%)                              │
│  - FlashAttention: 0.015s (0.7%)                        │
│                                                         │
│  ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░   0.4%   │
│  其他 (DtoH + DtoD memcpy)                              │
│                                                         │
└─────────────────────────────────────────────────────────┘
```

---

## 六、关键发现修正

### 修正 1：GPU kernel 分类
- **前次错误**：`Kernel2` 被归为 "NCCL AllGather" 占 68.4%
- **修正**：`Kernel2` 实际是 `cutlass::Kernel2<...gemm...>`，即 **GEMM 计算 kernel**
- **修正后**：GEMM 占 GPU kernel 时间的 68.5%（合理！计算密集操作本应占主导）

### 修正 2：真正的瓶颈是 CPU→GPU 数据搬运
- HtoD Memcpy 占 wall time 的 24.2%（9.8s）
- 但更大的问题是 **CPU Python 开销** 占 56.2%（22.8s）
- GPU 利用率仅 4.9%

### 修正 3：单卡无 NCCL 通信
- 单卡 `num_partitions=1` 时，ZeRO-3 走 `NoGatherCoalescedHandle`
- 不调用 NCCL，直接用 `tensor.to(device)` 做 CPU→GPU 拷贝
- torch_trace 中的 47K `nccl:_all_gather_base` 集中在 Step 1 warmup（Step 2 仅 1 次）

### 新发现：MoE 参数搬运浪费率 87.8%
- ZeRO-3 按 module 整体 fetch 参数，不区分活跃/非活跃 expert
- 每层搬运全部 66 experts，但只有 8 个被计算使用
- 每个 micro-batch 搬运 61GB，其中约 53GB 是无用搬运
