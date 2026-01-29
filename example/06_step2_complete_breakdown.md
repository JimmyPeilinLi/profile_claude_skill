# Step 2 Forward+Backward 完整时间分解

## 概述

本文档对 Step 2 稳态（4 个 micro-batch）的 forward + backward 全过程进行完整的、不重叠的时间分解，
综合 nsys sqlite、torch.profiler self-time 分析、pyinstrument 三种数据源，
将所有时间归因到**具体的代码操作**。

**核心数据**：
- Wall time: **35.5s**（nsys NVTX: fwd 14.15s + bwd 21.16s + opt 0.20s）
- GPU kernel time: **1.99s**（GPU 利用率 5.6%）
- CPU self time: **36.05s**（torch.profiler 去重后，≈ wall time，说明 CPU 是串行瓶颈）
- HtoD 数据搬运: **9.80s** GPU 侧 / 243GB（PCIe Gen4 x16 打满 ~25GB/s）

---

## 一、Wall Time 构成原理

单卡 ZeRO-3 + CPU Offload 的执行模型是 **CPU 串行驱动 GPU**：

```
CPU 时间线（串行）：
┌─────────┬───────┬──────────┬─────────┬───────┬──────────┬────
│ Python  │ 发起  │ sync等待 │ Python  │ 发起  │ sync等待 │ ...
│ 调度    │ HtoD  │ HtoD完成 │ 调度    │kernel │ (可选)   │
│ fetch() │memcpy │          │ compute │launch │          │
└─────────┴───────┴──────────┴─────────┴───────┴──────────┴────

GPU 时间线（被 CPU 驱动）：
              ┌──────────┐          ┌────────┐
              │ HtoD     │          │ kernel │
              │ memcpy   │          │ 执行   │
              └──────────┘          └────────┘
```

因为 CPU 是串行瓶颈，**wall time ≈ CPU 执行时间**：
- CPU 主动执行（Python/C++ 代码）：**~29.8s**
- CPU 被动等待 GPU（cudaStreamSynchronize）：**~5.7s**
- 合计：**~35.5s**

GPU kernel（1.99s）和大部分 HtoD 传输（9.80s）都隐藏在 CPU 执行时间内，
只有 5.7s 的 sync 是 CPU 必须阻塞等待的。

---

## 二、一级分类：四大时间门类

基于 CPU self-time 36.05s 的功能归因：

| 一级分类 | 时间(s) | 占比 | 含义 |
|----------|---------|------|------|
| **框架调度开销** | **21.5** | **59.6%** | Python/C++ 框架代码执行（非实际计算） |
| **CPU-GPU 同步等待** | **5.7** | **15.8%** | CPU 阻塞等 GPU 完成（HtoD memcpy + kernel） |
| **CUDA 算子 CPU 侧启动** | **5.2** | **14.4%** | aten op 在 CPU 侧的参数检查、kernel 选择、launch |
| **其他** | **3.7** | **10.2%** | 内存分配、tensor view/slice、标量同步等 |

同时，GPU 侧的实际执行时间（与 CPU 并行，不增加 wall time）：

| GPU 活动 | GPU 时间(s) | 说明 |
|----------|------------|------|
| **HtoD 数据搬运** | **9.80** | 243GB 参数搬运，隐藏在 CPU 执行中 |
| **GPU kernel 计算** | **1.99** | 实际矩阵乘、attention 等计算 |
| DtoH + DtoD | 0.19 | 标量回传 + GPU 内部拷贝 |

---

## 三、二级分类：具体操作分解

### 3.1 框架调度开销（21.5s, 59.6%）

| 二级分类 | 时间(s) | 占比 | 具体操作 | 数据源 |
|----------|---------|------|----------|--------|
| **ZeRO-3 权重生命周期管理** | **11.0** | **30.5%** | fetch/release 参数的 Python 调度 | torch.profiler self-time |
| **Autograd 引擎 C++ 调度** | **4.0** | **11.1%** | evaluate_function 包装器 | torch.profiler self-time |
| **梯度检查点管理** | **3.7** | **10.3%** | RNG 状态保存恢复、tensor 管理 | torch.profiler self-time |
| **ZeRO-3 线性层 Python 包装** | **1.7** | **4.7%** | LinearFunctionForZeroStage3 fwd+bwd | torch.profiler self-time |
| **参数释放 hook Python 逻辑** | **1.1** | **3.0%** | PostBackwardFunctionModule.backward | torch.profiler self-time |

### 3.2 CPU-GPU 同步等待（5.7s, 15.8%）

| 二级分类 | 时间(s) | 占比 | 具体操作 | 数据源 |
|----------|---------|------|----------|--------|
| **等待 HtoD 参数搬运完成** | **3.35** | **9.3%** | Forward 中 fetch_sub_module 后的 sync | CheckpointFunction 内 cudaStreamSync |
| **等待重计算 + 梯度完成** | **2.34** | **6.5%** | Backward 中重计算和梯度计算的 sync | CheckpointFunctionBwd 内 cudaStreamSync |

### 3.3 CUDA 算子 CPU 侧启动（5.2s, 14.4%）

| 二级分类 | 时间(s) | 占比 | 具体操作 | 数据源 |
|----------|---------|------|----------|--------|
| **矩阵乘法启动** | **3.15** | **8.7%** | aten::mm CPU dispatch（21万次, 15μs/次） | torch.profiler leaf self-time |
| **数据拷贝启动** | **1.53** | **4.2%** | aten::copy_ CPU dispatch（含 HtoD 调度） | torch.profiler leaf self-time |
| **逐元素运算启动** | **0.52** | **1.4%** | aten::mul + aten::add + aten::add_ 等 | torch.profiler leaf self-time |

### 3.4 其他（3.7s, 10.2%）

| 二级分类 | 时间(s) | 占比 | 具体操作 | 数据源 |
|----------|---------|------|----------|--------|
| **内存分配** | **1.4** | **3.9%** | aten::empty_strided + aten::empty | torch.profiler leaf self-time |
| **GPU→CPU 标量同步** | **0.43** | **1.2%** | aten::_local_scalar_dense（37K次） | torch.profiler leaf self-time |
| **Tensor 视图操作** | **0.85** | **2.4%** | aten::slice + aten::narrow + view | torch.profiler leaf self-time |
| **其他零散操作** | **1.0** | **2.8%** | as_strided, item, contiguous 等 | torch.profiler |

---

## 四、三级分类：具体到代码与 aten 操作

### 4.1 ZeRO-3 权重生命周期管理（11.0s）

每个子模块经历完整的 fetch → compute → release 周期。MoE 架构下每层有 ~70 个子模块
（Attention 子模块 + 64 routed experts + 2 shared experts + gate + norms），
27 层 × 4 micro-batch × (fwd + bwd_recompute + bwd) ≈ 数千次 fetch/release。

| 操作 | Self Time(s) | 来源 Op | 代码位置 | 具体做什么 |
|------|-------------|---------|----------|-----------|
| **参数 fetch 调度 (Forward)** | **7.2** | CheckpointFunction self 中 Python 部分 | `partitioned_param_coordinator.py:285` `fetch_sub_module()` | `iter_params()` 遍历 → `__all_gather_params()` → `_no_gather_coalesced()` → `tensor.to(device)` |
| **参数 fetch 调度 (Backward)** | **0.64** | PreBackwardFunctionForModule self | `parameter_offload.py:404~418` | `pre_sub_module_backward_function()` → `fetch_sub_module()` |
| **参数 release (Backward)** | **1.09** | PostBackwardFunctionModule self | `parameter_offload.py:434~454` | `release_sub_module()` → `iter_params()` → `__release_param()` 释放 GPU 内存 |
| **参数 release (Forward)** | **~0.9** | CheckpointFunction self 中 release 部分 | `parameter_offload.py:485` | `post_sub_module_forward_function()` → `release_sub_module()` |
| **Coordinator 状态管理** | **~1.2** | 分散在 fetch/release 中 | `partitioned_param_coordinator.py` | `trace_prologue()`, `ds_active_sub_modules` 集合操作, prefetch 逻辑 |

**底层 aten 操作**：`aten::copy_`（HtoD 调度）、`aten::empty`（参数 buffer 分配）、`aten::narrow`/`aten::slice`（分区参数切片）

### 4.2 Autograd 引擎 C++ 调度（4.0s）

| 操作 | Self Time(s) | 来源 Op | 说明 |
|------|-------------|---------|------|
| **evaluate_function 包装** | **3.97** | evaluate_function: PostBackwardFunctionModuleBackward | C++ autograd engine 的 grad_fn 查找、saved_tensors 引用计数、调度 backward 函数。2,772 次调用（27 层 × ~26 子模块 × 4 mb） |

**为什么这么大**：MoE 架构有大量子模块，每个都注册了 Pre/Post BackwardFunction hook，
autograd engine 每次都要执行 evaluate_function 包装（C++ 层面的 grad_fn dispatch）。

### 4.3 梯度检查点管理（3.7s）

| 操作 | Self Time(s) | 来源 Op | 代码位置 | 具体做什么 |
|------|-------------|---------|----------|-----------|
| **Backward 重计算初始化** | **2.2** | CheckpointFunctionBackward self 中 Python 部分 | `checkpointing.py:581` | `merge_tensors` 恢复 saved tensors, `detach_variable` 构建 detached inputs |
| **RNG 状态保存/恢复** | **~0.3** | CheckpointFunctionBackward self | `checkpointing.py:600~620` | `torch.set_rng_state()`, CUDA RNG fork/restore |
| **autograd.backward 初始化** | **~0.5** | CheckpointFunctionBackward self | `checkpointing.py:640` | `torch.autograd.backward(outputs, grads)` 的 Python 侧准备 |
| **Forward 端 checkpoint 设置** | **~0.7** | CheckpointFunction self 中非 ZeRO-3 部分 | `torch/utils/checkpoint.py:224` | `save_for_backward`, `no_grad()` context, 输入 detach |

### 4.4 ZeRO-3 线性层 Python 包装（1.7s）

| 操作 | Self Time(s) | 来源 Op | 代码位置 | 具体做什么 |
|------|-------------|---------|----------|-----------|
| **Forward dispatch** | **1.08** | LinearFunctionForZeroStage3 | `zero/linear.py:56` | `save_for_backward(input, weight, bias)` + 条件判断 + `torch.addmm`/`matmul` 调度。115K 次 × 9.4μs/次 |
| **Backward dispatch** | **0.60** | LinearFunctionForZeroStage3Backward | `zero/linear.py:74` | `ctx.saved_tensors` 解包 + `needs_input_grad` 检查 + `matmul`/`sum` 调度。57K 次 × 10.3μs/次 |

**为什么 115K 次调用**：4 mb × (fwd + recompute) × 27 layers × (Attention 线性层 + MoE 64×3 线性层) ≈ 115K

### 4.5 CUDA 算子 CPU 侧启动（5.2s）

| 操作 | Self Time(s) | 调用次数 | 平均(μs) | GPU 对应 | GPU 时间(s) |
|------|-------------|----------|----------|----------|------------|
| **aten::mm** | **3.15** | 210,992 | 14.9 | cutlass GEMM kernels | 1.36 |
| **aten::copy_** | **1.53** | 209,233 | 7.3 | HtoD memcpy + 内部拷贝 | 9.80 (HtoD) |
| **aten::mul** | **0.81** | 88,170 | 9.2 | elementwise mul kernel | 0.09 |
| **aten::add_ / add** | **0.89** | 125,602 | 7.1 | elementwise add kernel | 0.13 |

**关键洞察**：`aten::mm` 的 CPU dispatch 时间（3.15s）已超过 GPU 实际计算时间（1.36s），
说明 CPU 侧 kernel launch 开销是 GPU 计算时间的 **2.3 倍**。

### 4.6 GPU 实际计算（1.99s，与 CPU 并行，不增加 wall time）

| 操作 | GPU Time(s) | 占 GPU% | 对应 Kernel |
|------|------------|---------|-------------|
| **GEMM (TN layout, fwd/bwd-input)** | **0.628** | **31.6%** | `cutlass::Kernel2<..._tn_...>` |
| **GEMM (MoE Expert MLP w/ ReLU)** | **0.469** | **23.6%** | `cutlass::Kernel2<..._relu_...>` |
| **GEMM (NN layout, bwd-weight)** | **0.191** | **9.6%** | `cutlass::Kernel2<..._nn_...>` |
| **GEMM (NT layout)** | **0.072** | **3.6%** | `cutlass::Kernel2<..._nt_...>` |
| **SplitK Reduce (GEMM epilogue)** | **0.073** | **3.6%** | `cublasLt::splitKreduce_kernel` |
| Elementwise (add/mul/silu/sqrt/...) | 0.32 | 16.1% | `vectorized_elementwise_kernel<...>` |
| Reduction (norm/sum) | 0.071 | 3.6% | `reduce_kernel<ReduceOp<...>>` |
| Copy kernel | 0.046 | 2.3% | `unrolled_elementwise_kernel<direct_copy>` |
| FlashAttention (fwd+bwd) | 0.015 | 0.7% | `fmha_cutlassB_bf16_...` |
| Sort/TopK (MoE gate) | 0.006 | 0.3% | |
| 其他 | 0.10 | 5.0% | |
| **合计** | **1.99** | **100%** | |

**GEMM 合计**：1.36s = 68.5% GPU 时间

### 4.7 HtoD 数据搬运（9.80s GPU 侧，与 CPU 部分并行）

| 操作 | GPU Time(s) | 数据量(GB) | 带宽(GB/s) | 说明 |
|------|------------|-----------|-----------|------|
| **ZeRO-3 参数 fetch (CPU→GPU)** | **9.80** | **243** | **24.8** | 83K 次 memcpy, 平均 2.9MB/次 |
| 梯度/标量回传 (GPU→CPU) | 0.14 | 1.7 | 12.1 | 89K 次, 平均 19KB（小包） |
| GPU 内部拷贝 | 0.05 | 2.6 | 52.0 | 48K 次 |

**搬运量分析**：243GB / 4 mb = 60.8GB/mb。模型 31.4GB，搬运比 1.9×（fwd + recompute）。
其中约 87.8% 搬运的是未被激活的 MoE expert 参数（64 experts 全部搬运，仅 top-6 被使用）。

---

## 五、综合大表：Step 2 完整时间归因

以下表格将 35.5s wall time 分解为不重叠的时间块，按一级→二级→三级层次展开。
时间基准为 **CPU self time**（因为 CPU 是串行瓶颈，CPU self time ≈ wall time）。

| 一级分类 | 二级分类 | 三级分类（具体操作/代码） | 时间(s) | 占比 | 数据源 |
|----------|----------|--------------------------|---------|------|--------|
| **框架调度开销** | | | **21.5** | **59.6%** | |
| | **ZeRO-3 权重 fetch 调度** | | **7.8** | **21.6%** | |
| | | `fetch_sub_module()` Python 逻辑 — `iter_params()` 遍历参数、`__all_gather_params()` 调度 (`partitioned_param_coordinator.py:285`) | 4.5 | 12.5% | CheckpointFunc self 分解 |
| | | `_no_gather_coalesced()` → `tensor.to(device)` 调度 (`partition_parameters.py:864`) | 1.5 | 4.2% | CheckpointFunc self 分解 |
| | | `pre_sub_module_forward_function()` / `pre_sub_module_backward_function()` Python 入口 (`parameter_offload.py:465,503`) | 0.64 | 1.8% | PreBackwardFunc self |
| | | Coordinator 状态管理 — `trace_prologue()`, prefetch, `ds_active_sub_modules` 集合操作 | 1.2 | 3.3% | 分散在多个 op self |
| | **ZeRO-3 权重 release 调度** | | **2.0** | **5.5%** | |
| | | `release_sub_module()` → `iter_params()` → `__release_param()` 释放 GPU 内存 (`partitioned_param_coordinator.py:425`) | 1.09 | 3.0% | PostBackwardFunc self |
| | | `post_sub_module_forward_function()` / `post_sub_module_backward_function()` Python 入口 (`parameter_offload.py:485,517`) | 0.9 | 2.5% | CheckpointFunc self 分解 |
| | **ZeRO-3 自定义线性层包装** | | **1.7** | **4.7%** | |
| | | `LinearFunctionForZeroStage3.forward()` — `save_for_backward` + dispatch（115K 次, 9.4μs/次）(`zero/linear.py:56`) | 1.08 | 3.0% | self-time |
| | | `LinearFunctionForZeroStage3.backward()` — saved_tensors 解包 + dispatch（57K 次, 10.3μs/次）(`zero/linear.py:74`) | 0.60 | 1.7% | self-time |
| | **Autograd 引擎 C++ 调度** | | **4.0** | **11.1%** | |
| | | `evaluate_function` C++ 包装 — grad_fn 查找、saved_tensors 引用计数、backward dispatch（2,772 次）| 3.97 | 11.0% | self-time |
| | **梯度检查点管理** | | **3.7** | **10.3%** | |
| | | `CheckpointFunctionBackward` — `merge_tensors`, `detach_variable`, autograd.backward init (`checkpointing.py:581`) | 2.2 | 6.1% | self-time CUDA runtime 扣除 |
| | | `CheckpointFunction.forward` 非 ZeRO-3 部分 — `save_for_backward`, `no_grad()`, RNG 保存 (`checkpoint.py:224`) | 0.7 | 1.9% | self-time 分解 |
| | | RNG 状态保存/恢复 — `torch.set_rng_state()`, CUDA RNG fork (`checkpointing.py:600`) | 0.3 | 0.8% | self-time 分解 |
| | | `autograd.backward()` Python 初始化 (`checkpointing.py:640`) | 0.5 | 1.4% | self-time 分解 |
| | **参数释放 hook** | | **2.3** | **6.4%** | |
| | | 含在 ZeRO-3 release 和 autograd 中，此处不重复计 | (已计入上方) | | |
| **CPU-GPU 同步等待** | | | **5.7** | **15.8%** | |
| | **Forward 参数搬运等待** | | **3.35** | **9.3%** | |
| | | `cudaStreamSynchronize` 等待 HtoD memcpy 完成 — `fetch_sub_module()` 内参数到位后同步 | 3.35 | 9.3% | CheckpointFunc 内 CUDA runtime |
| | **Backward 重计算/梯度等待** | | **2.34** | **6.5%** | |
| | | `cudaStreamSynchronize` 等待 backward 重计算 forward + 梯度计算完成 | 2.34 | 6.5% | CheckpointFuncBwd 内 CUDA runtime |
| **CUDA 算子 CPU 侧启动** | | | **5.2** | **14.4%** | |
| | **矩阵乘法 launch** | | **3.15** | **8.7%** | |
| | | `aten::mm` CPU dispatch — 参数校验 + kernel 选择 + `cudaLaunchKernel`（21 万次, 14.9μs/次）→ GPU: cutlass GEMM | 3.15 | 8.7% | leaf self-time |
| | **数据拷贝 launch** | | **1.53** | **4.2%** | |
| | | `aten::copy_` CPU dispatch — 含 HtoD memcpy 异步调度 + 类型转换拷贝（21 万次, 7.3μs/次）→ GPU: memcpy/copy kernel | 1.53 | 4.2% | leaf self-time |
| | **逐元素运算 launch** | | **0.52** | **1.4%** | |
| | | `aten::mul`（88K 次）+ `aten::add_/add`（126K 次）→ GPU: vectorized_elementwise_kernel | 0.52 | 1.4% | leaf self-time |
| **其他** | | | **3.7** | **10.2%** | |
| | **内存分配** | | **1.4** | **3.9%** | |
| | | `aten::empty_strided` + `aten::empty`（112K 次）— 参数 buffer、中间 tensor 分配 | 1.4 | 3.9% | leaf self-time |
| | **GPU→CPU 标量同步** | | **0.43** | **1.2%** | |
| | | `aten::_local_scalar_dense`（37K 次）— MoE gate routing 中 topk 结果回传 CPU | 0.43 | 1.2% | leaf self-time |
| | **Tensor 视图/切片** | | **0.85** | **2.4%** | |
| | | `aten::slice`（212K 次）+ `aten::narrow`（152K 次）+ `aten::view` — ZeRO-3 参数分区切片 | 0.85 | 2.4% | leaf self-time |
| | **其他零散** | | **1.0** | **2.8%** | |
| | | `aten::as_strided`, `aten::contiguous`, `aten::item`, `aten::t` 等 | 1.0 | 2.8% | leaf self-time |

---

## 六、概括分类：四大门类占比

将上述细分重新聚合为面向优化的四大门类：

### 6.1 最终分类

| 门类 | 时间(s) | 占比 | 说明 |
|------|---------|------|------|
| **ZeRO-3 参数管理开销** | **15.2** | **42.2%** | 权重 fetch/release 的 Python 调度 + 自定义线性层包装 + 参数状态管理 |
| **框架/引擎调度开销** | **7.7** | **21.4%** | Autograd C++ dispatch + 梯度检查点管理 + checkpoint Python 初始化 |
| **CPU-GPU 同步等待** | **5.7** | **15.8%** | cudaStreamSynchronize（等 HtoD + 等 kernel） |
| **CUDA 算子 CPU 启动 + 其他** | **6.9** | **19.2%** | aten op launch + 内存分配 + 标量同步 + 视图操作 |
| | **~1.3** | *3.6%* | *(其中不可缩减的 aten op launch 底线)* |

### 6.2 GPU 侧资源利用（与 CPU 并行，不增加 wall time）

| 门类 | GPU Time(s) | 说明 |
|------|------------|------|
| **GPU 矩阵计算 (GEMM)** | **1.36** | cutlass GEMM — forward 计算 + backward 梯度 + MoE expert MLP |
| **GPU 逐元素计算** | **0.32** | add/mul/silu/sqrt/pow — 激活函数、残差连接、归一化 |
| **GPU 规约计算** | **0.07** | norm/sum — LayerNorm、梯度 reduce |
| **GPU Attention** | **0.015** | FlashAttention forward + backward |
| **GPU 其他** | **0.23** | copy kernel, splitK reduce, concat, sort/topK, softmax |
| **HtoD 数据搬运** | **9.80** | 243GB CPU→GPU 参数搬运（PCIe Gen4 x16 打满） |
| **合计 GPU 活动** | **11.80** | 其中 1.99s 计算 + 9.80s 搬运 |
| **GPU 空闲** | **23.7** | 66.8% 时间 GPU 完全空闲 |

### 6.3 面向优化的视角

```
                    Step 2 Wall Time 35.5s
 ┌────────────────────────────────────────────────────────┐
 │                                                        │
 │  ████████████████████████████████████████  42.2%       │  ZeRO-3 参数管理
 │  ZeRO-3 权重 fetch/release Python 调度                 │  → 优化方向：减少 fetch 次数
 │  (fetch_sub_module, release_sub_module,                │    （MoE expert 按需加载、
 │   LinearForZero3, coordinator 逻辑)                    │     coalesce 更多参数、
 │                                                        │     prefetch 流水线化）
 │                                                        │
 │  ██████████████████████           21.4%                │  框架/引擎调度
 │  Autograd engine C++ dispatch +                        │  → 优化方向：减少 hook 数量
 │  梯度检查点 RNG/tensor 管理                              │    （合并子模块、减少
 │                                                        │     autograd Function 数量）
 │                                                        │
 │  ████████████████                 15.8%                │  CPU-GPU 同步等待
 │  cudaStreamSynchronize                                 │  → 优化方向：异步 prefetch
 │  (等待 HtoD memcpy 完成)                                │    流水线化（CPU 不阻塞等待）
 │                                                        │
 │  ████████████████████             19.2%                │  CUDA op launch + 其他
 │  aten::mm/copy_/mul launch +                           │  → 部分不可缩减（op launch
 │  内存分配 + 标量同步 + 视图                              │    是执行计算的必要开销）
 │                                                        │
 │  (隐藏在上述时间内，不增加 wall time):                    │
 │  GPU 计算 1.99s + HtoD 9.80s                           │
 └────────────────────────────────────────────────────────┘
```

---

## 七、关键数字速查

| 指标 | 值 | 说明 |
|------|-----|------|
| Step 2 wall time | 35.5s | nsys NVTX (fwd+bwd+opt) |
| GPU 利用率 | 5.6% | 1.99s / 35.5s |
| GPU 计算时间 | 1.99s | 其中 GEMM 1.36s (68.5%) |
| HtoD 搬运时间 (GPU) | 9.80s | 243GB, 24.8 GB/s (PCIe 满速) |
| HtoD 搬运量/micro-batch | 60.8GB | 模型 31.4GB × 1.9 (fwd+recompute) |
| MoE 无效搬运率 | 87.8% | 64 experts 全搬，仅 top-6 使用 |
| CPU self time 总计 | 36.05s | ≈ wall time（CPU 串行瓶颈） |
| ZeRO-3 参数管理开销 | 15.2s (42.2%) | 最大单一瓶颈 |
| cudaStreamSync 等待 | 5.7s (15.8%) | CPU 被阻塞等 GPU |
| aten::mm CPU dispatch | 3.15s | > GPU GEMM 执行时间 (1.36s) 的 2.3× |
| Autograd evaluate_function | 4.0s (11.1%) | MoE 子模块数量放大 |
| Gradient checkpointing 额外 | ~50% | backward 重计算让所有 CPU 开销翻倍 |
| Micro-batch 数 | 4 | gradient_accumulation_steps=4 |
| Optimizer step | 0.20s | 相对 fwd+bwd 可忽略 |

---

## 八、不同 Profile 工具贡献的信息

| 信息 | nsys sqlite | torch.profiler | pyinstrument |
|------|-------------|----------------|--------------|
| Wall time 分段 (NVTX) | **35.5s** fwd+bwd+opt | — | ~40.3s (采样偏差) |
| GPU kernel 分类与完整名称 | **1.99s**, demangled | aten 层面 | — |
| HtoD 搬运量与 GPU 时间 | **243GB / 9.80s** | 0.92s (CPU dispatch) | — |
| cudaStreamSync | **5.78s** | **5.72s** | — |
| cpu_op self time 分解 | — | **36.05s** (嵌套算法) | — |
| CUDA runtime 归因到 op | — | **分 op 统计** | — |
| Python 完整调用栈 | — | 部分 (autograd 层) | **完整** |
| 代码行号映射 | — | — | **逐帧** |

本文档的时间分解主要基于 **torch.profiler self-time**（CPU 时间归因）和 **nsys sqlite**（GPU 时间和搬运量），
并通过 **pyinstrument** 映射到具体的 Python 源码路径。
