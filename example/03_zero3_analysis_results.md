# ZeRO-3 Profile 分析结果

## 一、训练整体流程时间分布（trace_03 pyinstrument）

整个训练过程 305.67s，分解如下：

```
_training_function                              305.67s
├── get_dataset (data/loader.py:276)              3.78s   [数据加载]
├── load_model (model/loader.py:133)             53.73s   [模型加载]
│   ├── from_pretrained                          44.94s
│   │   ├── __init__ (DeepSeek-V2 模型构建)      22.89s
│   │   └── _load_pretrained_model               21.91s   [加载权重到 ZeRO-3]
│   └── init_adapter (LoRA 注入)                   7.78s
├── train → _inner_training_loop                214.26s   [训练循环]
│   ├── prepare (accelerator)                    63.88s   [DeepSpeed 引擎初始化]
│   │   ├── map_pytorch_optim_to_deepspeed        4.86s
│   │   └── initialize (deepspeed engine)        58.75s
│   │       ├── _check_for_duplicates            38.98s   [!!! 参数去重检查]
│   │       └── _configure_zero_optimizer        17.45s
│   ├── 8× training_step (fwd+bwd)             ~93s      [实际训练]
│   ├── _maybe_log_save_evaluate                 36.63s   [保存 checkpoint]
│   └── 其他（zero_grad, floating_point_ops等）   ~3s
└── 其他                                         ~30s
```

**注意**：`_check_for_duplicates` 花了 38.98s，这是 DeepSpeed 引擎初始化时检查参数是否重复的操作，是一次性开销。

---

## 二、Training Step 详细时间（nsys NVTX 标记）

### 所有 8 个 micro-batch 的 forward/backward 时间

| Micro-batch | Step | Forward (s) | Backward (s) | 说明 |
|-------------|------|-------------|---------------|------|
| 1 | 1 | 5.937 | 8.785 | warmup，含编译/首次分配 |
| 2 | 1 | 14.726 | 11.345 | warmup 仍在继续 |
| 3 | 1 | 3.508 | 4.875 | 趋于稳定 |
| 4 | 1 | 3.648 | 6.265 | |
| **Optimizer Step 1** | | **0.213** | | |
| 5 | 2 | 3.618 | 5.054 | 稳态 |
| 6 | 2 | 3.419 | 4.857 | 稳态 |
| 7 | 2 | 3.651 | 5.309 | 稳态 |
| 8 | 2 | 3.461 | 5.939 | 稳态 |
| **Optimizer Step 2** | | **0.195** | | |

**Step 2 稳态总计**：
- 4× Forward: 14.15s
- 4× Backward: 21.16s
- Optimizer: 0.20s
- **合计 fwd+bwd+opt: ~35.5s**

---

## 三、Step 2 完整时间预算（nsys sqlite 综合分析）

### 3.1 Wall Time 分解

Step 2 总 wall time: **40.5s**（含 fwd+bwd+optimizer+间隙）

| 活动类型 | 时间(s) | 占比 | 数据源 | 说明 |
|----------|---------|------|--------|------|
| **CPU Python 开销** | **22.8** | **56.2%** | 推算 | ZeRO-3 hooks, checkpoint 调度, autograd, parameter coordinator |
| **HtoD Memcpy (CPU→GPU)** | **9.80** | **24.2%** | nsys sqlite MEMCPY | ZeRO-3 offload 参数搬运，243GB |
| **cudaStreamSync** | **5.78** | **14.3%** | nsys sqlite SYNC | CPU 等待 GPU 完成 |
| **GPU Kernel 计算** | **1.99** | **4.9%** | nsys sqlite KERNEL | GEMM + elementwise + attention 等 |
| DtoH Memcpy (GPU→CPU) | 0.14 | 0.3% | nsys sqlite MEMCPY | |
| DtoD Memcpy (GPU内) | 0.05 | 0.1% | nsys sqlite MEMCPY | |

### 3.2 Memcpy 详情

| 方向 | Count | 时间(s) | 数据量(GB) | 平均(KB) | 说明 |
|------|-------|---------|-----------|----------|------|
| **HtoD (CPU→GPU)** | 83,054 | **9.80** | **243.0** | 2,925 | ZeRO-3 参数搬运主体 |
| DtoH (GPU→CPU) | 89,453 | 0.14 | 1.7 | 19 | 标量同步/梯度回传 |
| DtoD (GPU→GPU) | 48,640 | 0.05 | 2.6 | 53 | GPU 内部拷贝 |
| **Total** | **221,147** | **10.0** | **247.3** | | |

**关键指标**：
- 每 micro-batch 搬运: 243GB / 4 = **60.8GB HtoD**
- PCIe Gen4 x16 实测带宽: 243GB / 9.8s = **24.8 GB/s**（接近理论上限 ~25GB/s）
- 模型大小: 15.7B params × 2B (bf16) = 31.4GB
- 每 micro-batch 搬运量 / 模型大小 = **1.9×**（fwd + grad_ckpt_recompute + bwd ≈ 2~3× gather）

---

## 四、GPU Kernel 时间分解（Step 2 稳态，nsys sqlite demangled 名称）

> **注意**：此节数据来自 nsys sqlite 的完整 demangled kernel 名称，修正了早期 nsys JSON 导出的名称截断问题
> （`Kernel2` 实为 `cutlass::Kernel2<...gemm...>` 即 cutlass GEMM，不是 NCCL AllGather）。

### 4.1 Forward GPU Kernel 分类（4 micro-batches 合计）

Total forward GPU kernel time: **506.0ms**（wall time 14.1s，GPU 利用率 3.6%）

| 类别 | Count | Time(ms) | 占比 |
|------|-------|----------|------|
| GEMM (TN layout - forward/bwd-input) | 42,890 | 310.2 | 61.3% |
| GEMM (MoE Expert MLP w/ ReLU) | 10,355 | 64.1 | 12.7% |
| Elementwise Mul | 25,500 | 26.5 | 5.2% |
| Elementwise Add | 22,869 | 24.4 | 4.8% |
| SplitK Reduce (GEMM epilogue) | 17,547 | 23.5 | 4.6% |
| Other | 3,780 | 15.3 | 3.0% |
| Elementwise (other) | 10,606 | 13.5 | 2.7% |
| Elementwise (unrolled) | 6,395 | 6.4 | 1.3% |
| GEMM (other) | 543 | 6.0 | 1.2% |
| Elementwise (generic) | 1,721 | 4.7 | 0.9% |
| Sort/TopK (MoE gate) | 208 | 2.6 | 0.5% |
| Reduction (norm/sum) | 540 | 2.4 | 0.5% |
| Copy kernel | 545 | 1.8 | 0.4% |
| Cat/Concat | 320 | 1.7 | 0.3% |
| FlashAttention Forward | 108 | 1.2 | 0.2% |
| Elementwise (dtype cast/copy) | 648 | 0.8 | 0.2% |
| Softmax Forward | 105 | 0.6 | 0.1% |
| Gather | 108 | 0.3 | 0.1% |
| NLL Loss | 1 | 0.0 | 0.0% |

### 4.2 Backward GPU Kernel 分类（4 micro-batches 合计）

Total backward GPU kernel time: **1,484.5ms**（wall time 21.2s，GPU 利用率 7.0%）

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
| Other | 7,560 | 32.7 | 2.2% |
| GEMM (other) | 3,806 | 17.3 | 1.2% |
| FlashAttention Backward | 108 | 12.3 | 0.8% |
| Elementwise (generic) | 3,733 | 10.8 | 0.7% |
| Elementwise (unrolled) | 6,398 | 6.6 | 0.4% |
| Cat/Concat | 1,058 | 4.5 | 0.3% |
| Sort/TopK (MoE gate) | 312 | 3.1 | 0.2% |
| Elementwise (dtype cast/copy) | 1,400 | 2.2 | 0.2% |
| FlashAttention Forward | 108 | 1.2 | 0.1% |
| Softmax Backward | 108 | 1.0 | 0.1% |
| Index/Embedding | 104 | 0.6 | 0.0% |

### 4.3 Forward+Backward 合计

Total GPU kernel time: **1,990.5ms** (wall time 35.3s, **GPU 利用率 5.6%**)

| 类别 | Count | Time(ms) | 占比 |
|------|-------|----------|------|
| **GEMM (TN layout - forward/bwd-input)** | 85,780 | **628.1** | **31.6%** |
| **GEMM (MoE Expert MLP w/ ReLU)** | 44,009 | **469.1** | **23.6%** |
| GEMM (NN layout - backward weight) | 29,761 | 191.2 | 9.6% |
| Elementwise Add | 109,100 | 131.3 | 6.6% |
| Elementwise Mul | 84,731 | 94.4 | 4.7% |
| Elementwise (other) | 58,454 | 81.8 | 4.1% |
| SplitK Reduce (GEMM epilogue) | 52,668 | 72.6 | 3.6% |
| GEMM (NT layout) | 35,757 | 72.4 | 3.6% |
| Reduction (norm/sum) | 11,978 | 71.1 | 3.6% |
| Other | 11,340 | 48.0 | 2.4% |
| Copy kernel | 22,337 | 45.8 | 2.3% |
| GEMM (other) | 4,349 | 23.3 | 1.2% |
| Elementwise (generic) | 5,454 | 15.5 | 0.8% |
| Elementwise (unrolled) | 12,793 | 13.0 | 0.7% |
| FlashAttention Backward | 108 | 12.3 | 0.6% |
| Cat/Concat | 1,378 | 6.1 | 0.3% |
| Sort/TopK (MoE gate) | 520 | 5.8 | 0.3% |
| Elementwise (dtype cast/copy) | 2,048 | 3.0 | 0.2% |
| FlashAttention Forward | 216 | 2.5 | 0.1% |
| Softmax Backward | 108 | 1.0 | 0.0% |
| Softmax Forward | 209 | 0.7 | 0.0% |
| Index/Embedding | 104 | 0.6 | 0.0% |
| NLL Loss | 5 | 0.0 | 0.0% |

**GEMM 合计**：1,360.8ms = **68.5%** GPU kernel 时间（TN 31.6% + MoE ReLU 23.6% + NN 9.6% + NT 3.6% + other 1.2%）
- TN layout：前向计算和反向输入梯度（`C = A^T × B`）
- MoE Expert MLP w/ ReLU：MoE expert 的门控/上投影/下投影（含 ReLU 融合）
- NN layout：反向权重梯度（`dW = X × dY^T`）
- NT layout：其他矩阵乘布局

### 4.4 Top Kernel 完整名称（nsys sqlite demangled，按时间排序，>1ms）

| Demangled Kernel Name | Count | Time(ms) |
|-----------------------|-------|----------|
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_**tn**> | 59,250 | 320.9 |
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_**tn**> | 23,580 | 284.4 |
| cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_**relu**_bf16_128x64_64x3_**nn**> | 11,790 | 269.4 |
| vectorized_elementwise_kernel<CUDAFunctor_add<BFloat16>> | 101,982 | 123.2 |
| cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_**relu**_bf16_64x64_32x6_**tn**> | 20,235 | 122.9 |
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_128x2_**nn**> | 8,298 | 100.9 |
| cublasLt::splitKreduce_kernel<32,16,int,bf16> | 52,460 | 72.2 |
| cutlass::Kernel2<cutlass_80_tensorop_bf16_s16816gemm_**relu**_bf16_64x64_32x6_**nn**> | 11,315 | 69.6 |
| reduce_kernel<ReduceOp<NormTwoOps>> | 10,362 | 63.9 |
| vectorized_elementwise_kernel<AUnaryFunctor<BFloat16>> | 57,456 | 61.4 |
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x2_**nn**> | 3,492 | 55.7 |
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_**nt**> | 17,778 | 38.5 |
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_**nt**> | 17,503 | 32.1 |
| vectorized_elementwise_kernel<BinaryFunctor<BFloat16>> | 24,960 | 29.1 |
| unrolled_elementwise_kernel<direct_copy_kernel_cuda> | 11,974 | 25.3 |
| vectorized_elementwise_kernel<pow_tensor_scalar> | 20,724 | 23.1 |
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_64x1_**tn**> | 2,504 | 21.2 |
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_32x32_32x1_**nn**> | 11,792 | 20.7 |
| gemvx::kernel<bf16,bf16> (variant 1) | 2,520 | 20.6 |
| unrolled_elementwise_kernel<direct_copy_kernel_cuda> (variant 2) | 10,362 | 20.6 |
| vectorized_elementwise_kernel<silu_kernel> | 12,480 | 17.3 |
| vectorized_elementwise_kernel<FillFunctor<BFloat16>> | 9,704 | 17.3 |
| vectorized_elementwise_kernel<sqrt_kernel_cuda> | 10,362 | 14.7 |
| cutlass::Kernel2<cutlass_80_wmma_tensorop_bf16_s161616gemm_bf16_16x16_128x1_**nn**> | 5,901 | 13.3 |
| fmha_cutlassB_bf16_aligned_128x64_k65536_sm80 (FlashAttn bwd) | 108 | 12.3 |
| vectorized_elementwise_kernel<CUDAFunctor_add<double>> | 10,361 | 12.4 |
| gemvx::kernel<bf16,bf16> (variant 2) | 1,260 | 11.2 |
| vectorized_elementwise_kernel<silu_backward_kernel> | 6,240 | 10.3 |

---

## 五、CPU 操作级分析（torch.profiler, Step 2）

### 5.1 cpu_op Total Time vs Self Time

> **重要**：cpu_op 事件是嵌套的（CheckpointFunctionBackward 包含 PostBackward 包含 LinearForZero3 包含 aten::mm）。
> **Total Time** 含子事件会重复计算；**Self Time** 才是每个操作自身独占的 CPU 时间。
> 详细分析方法见 `02_analysis_methods.md` 第 9-11 节。

Total cpu_op inclusive time: **97.816s**（嵌套总和，含大量重复）
Total self time: **36.05s**（去重后的实际 CPU 执行时间）

两个线程分工：
- 主线程 (tid=2205351)：Forward，821K events，inclusive=20.6s
- Autograd 线程 (tid=2207876)：Backward，2.93M events，inclusive=77.2s

### 5.2 Self Time 排名 Top 15

| 排名 | 操作 | Count | Total(ms) | **Self(ms)** | **Self%** | 代码位置 |
|------|------|-------|-----------|------------|---------|----------|
| **1** | **CheckpointFunction** | 108 | 13,797 | **10,548** | **29.3%** | `checkpoint.py:224` fwd |
| **2** | **CheckpointFunctionBackward** | 108 | 21,975 | **6,295** | **17.5%** | `checkpointing.py:581` bwd |
| **3** | **eval: PostBackwardFunc...** | 2,772 | 7,986 | **3,968** | **11.0%** | autograd C++ 调度 |
| **4** | **aten::mm** | 210,992 | 3,152 | **3,152** | **8.7%** | GEMM CPU launch (leaf) |
| **5** | **aten::copy_** | 209,233 | 1,527 | **1,527** | **4.2%** | memcpy 调度 (leaf) |
| **6** | PostBackwardFunctionModule... | 2,772 | 1,181 | **1,094** | **3.0%** | `parameter_offload.py:454` |
| **7** | LinearFunctionForZeroStage3 | 115,124 | 3,415 | **1,077** | **3.0%** | `zero/linear.py:56` |
| **8** | aten::mul | 88,170 | 822 | **812** | **2.3%** | (leaf) |
| **9** | PreBackwardFunctionForModule... | 2,896 | 740 | **636** | **1.8%** | `parameter_offload.py:418` |
| **10** | LinearFunctionForZeroStage3Bwd | 57,564 | 2,195 | **595** | **1.7%** | `zero/linear.py:74` |
| 11 | aten::add_ | 73,622 | 470 | 470 | 1.3% | |
| 12 | aten::_local_scalar_dense | 37,644 | 433 | 433 | 1.2% | GPU→CPU 标量同步 |
| 13 | aten::add | 51,980 | 424 | 424 | 1.2% | |
| 14 | aten::slice | 211,624 | 485 | 369 | 1.0% | |
| 15 | aten::empty_strided | 111,908 | 350 | 350 | 1.0% | |

### 5.3 Self Time 按功能分组

| 功能分组 | Self Time(s) | 占比 | 含义 |
|----------|-------------|------|------|
| **ZeRO-3 参数调度 (Python)** | **13.5** | **37.4%** | fetch/release hooks、参数遍历、coordinator 逻辑 |
| **GPU 同步等待** | **5.7** | **15.8%** | cudaStreamSynchronize（等 HtoD memcpy 完成） |
| **CUDA op 调度** | **5.2** | **14.4%** | aten::mm/copy_/mul 等 leaf op 的 CPU launch 时间 |
| **Autograd engine 开销** | **4.0** | **11.1%** | evaluate_function C++ 调度 (2,772次) |
| **Checkpoint 框架开销** | **3.7** | **10.3%** | RNG 保存恢复、tensor 管理、autograd init |
| **内存管理** | **1.4** | **3.9%** | empty_strided、empty |
| **其他** | **2.6** | **7.2%** | slice, view, narrow, scalar_dense 等 |

### 5.4 关键 Op 内部 CUDA Runtime 分解

**CheckpointFunction (Forward, self=10.55s)**：
- cudaStreamSynchronize: 3.35s — 等 GPU 完成参数搬运
- Python 框架调度: ~7.2s — ZeRO-3 hooks、iter_params()、coordinator

**CheckpointFunctionBackward (self=6.30s)**：
- cudaStreamSynchronize: 2.34s — 等重计算/梯度完成
- cudaLaunchKernel: 0.86s — 重计算+bwd kernel 启动
- cudaMemcpyAsync: 0.75s — 重计算需重新搬运参数
- Python 框架调度: ~2.2s

**PostBackwardFunctionModuleBackward (eval_func self=3.97s)**：
- CUDA runtime 合计仅 0.92s → 绝大部分是 autograd C++ 调度 + release_sub_module Python 开销

### 5.5 cpu_op Total Time Top 20（参考，含嵌套重复）

| 操作 | Count | Total Time(ms) | % | 说明 |
|------|-------|----------|---|------|
| CheckpointFunctionBackward | 108 | 21,977 | 22.5% | gradient checkpointing 反向重计算 |
| CheckpointFunction | 108 | 13,798 | 14.1% | gradient checkpointing 前向 |
| PostBackwardFunctionModuleBackward | 2,772 | 7,986 | 8.2% | ZeRO-3 post-backward hooks |
| aten::matmul | 210,996 | 3,423 | 3.5% | 矩阵乘法调度 |
| LinearFunctionForZeroStage3 | 115,124 | 3,415 | 3.5% | ZeRO-3 线性层包装 |
| aten::mm | 210,992 | 3,152 | 3.2% | 实际矩阵乘法 |
| LinearFunctionForZeroStage3Backward | 57,564 | 2,713 | 2.8% | ZeRO-3 线性层反向 |
| LinearFunctionForZeroStage3Backward (eval) | 57,564 | 2,195 | 2.2% | (autograd wrapper) |
| aten::copy_ | 209,233 | 1,527 | 1.6% | 数据拷贝 |
| aten::to | 210,977 | 1,497 | 1.5% | 设备/类型转换 |
| aten::_to_copy | 108,227 | 1,358 | 1.4% | 拷贝转换 |
| PostBackwardFunctionModuleBackward (inner) | 2,772 | 1,181 | 1.2% | |
| aten::mul | 88,170 | 822 | 0.8% | 标量/向量乘法 |
| PreBackwardFunctionForModuleBackward | 2,896 | 752 | 0.8% | ZeRO-3 pre-backward hooks |
| aten::t | 153,428 | 512 | 0.5% | 转置 |
| aten::narrow | 151,776 | 507 | 0.5% | 窄切片 |
| aten::slice | 211,624 | 485 | 0.5% | 切片 |
| aten::item | 37,644 | 472 | 0.5% | GPU→CPU 标量同步 |
| aten::add_ | 73,622 | 470 | 0.5% | 原地加法 |
| aten::add | 51,980 | 424 | 0.4% | |

### 5.6 CUDA Runtime 调用

| 调用 | Count | Time(s) | % | 说明 |
|------|-------|---------|---|------|
| cudaStreamSynchronize | 56,470 | 5.718 | 71.2% | **同步等待，大量idle** |
| cudaLaunchKernel | 399,287 | 1.191 | 14.8% | kernel 启动开销 |
| cudaMemcpyAsync | 221,169 | 0.921 | 11.5% | CPU 侧 memcpy 调度（异步） |
| cudaEventRecordWithFlags | 92,011 | 0.063 | 0.8% | |
| cudaStreamIsCapturing | 143,134 | 0.042 | 0.5% | |
| cudaDeviceGetAttribute | 195,179 | 0.040 | 0.5% | |
| cudaStreamWaitEvent | 50,116 | 0.030 | 0.4% | |
| **Total** | | **8.033** | | |

注意：`cudaMemcpyAsync` 的 0.921s 是 **CPU 侧调度时间**（异步返回），
**GPU 侧实际传输时间**见 nsys sqlite 的 MEMCPY 表：HtoD 9.80s。

### 5.7 NCCL 通信操作（torch.profiler user_annotation）

| 操作 | Count (全程) | Step 2 Count | 说明 |
|------|-------------|-------------|------|
| nccl:_all_gather_base | 47,072 | **1** | 集中在 Step 1 warmup |
| nccl:broadcast | 52,254 | **0** | 集中在 Step 1 warmup |
| nccl:_reduce_scatter_base | 280 | - | 梯度 reduce-scatter |
| nccl:all_reduce | 4 | - | |

**关键发现**：单卡 `world_size=1` 时，Step 2 稳态几乎无 NCCL 调用。
ZeRO-3 走 `NoGatherCoalescedHandle`（`partition_parameters.py:1438`），
使用 `tensor.to(device)` 而非 NCCL 做 CPU→GPU 拷贝。
47K NCCL 调用集中在 Step 1 warmup/初始化阶段。

---

## 六、Pyinstrument 代码路径映射

### 6.1 Forward 完整调用链

```
training_step (transformers/trainer.py:3981)
└── compute_loss (train/sft/trainer.py:120)
    └── compute_loss (transformers/trainer.py:4075)
        └── _wrapped_call_impl (torch/nn/modules/module.py:1771)
            └── _call_impl (torch/nn/modules/module.py:1779)
                └── wrapped_fn (deepspeed/utils/nvtx.py:17)              ← NVTX: DeepSpeedEngine.forward
                    └── forward (deepspeed/runtime/engine.py:2057)
                        └── _call_impl (torch/nn/modules/module.py:1779)
                            └── inner (torch/nn/modules/module.py:1791)  ← ZeRO-3 pre/post hooks
                                └── forward (peft/peft_model.py:1818)    ← PEFT LoRA 包装
                                    └── forward (peft/tuners/tuners_utils.py:221)
                                        └── forward (transformers/utils/generic.py:912)
                                            └── forward (modeling_deepseek_v2.py:570)  ← DeepseekV2ForCausalLM
                                                └── forward (modeling_deepseek_v2.py:494)  ← DeepseekV2Model
                                                    └── __call__ (transformers/modeling_layers.py:60)
                                                        └── custom_gradient_checkpointing_func
                                                            (model/model_utils/checkpointing.py:83)
                                                            └── checkpoint (torch/utils/checkpoint.py:342)
                                                                └── forward (torch/utils/checkpoint.py:224)
                                                                    └── forward (modeling_deepseek_v2.py:418)
                                                                        ← DeepseekV2DecoderLayer
                                                                        ├── forward (modeling_deepseek_v2.py:338)
                                                                        │   ← DeepseekV2Attention
                                                                        └── (MoE layers)
```

### 6.2 Backward 调用链

```
backward (accelerate/accelerator.py:2708)
└── backward (accelerate/utils/deepspeed.py:264)
    └── wrapped_fn (deepspeed/utils/nvtx.py:17)              ← NVTX: DeepSpeedEngine.backward
        └── backward (deepspeed/runtime/engine.py:2220)
            └── _do_optimizer_backward (deepspeed/runtime/engine.py:2175)
                └── backward (deepspeed/runtime/zero/stage3.py:2275)  ← ZeRO-3 backward
                    └── backward (deepspeed/runtime/fp16/loss_scaler.py:61)
                        └── backward (torch/_tensor.py:570)
                            └── backward (torch/autograd/__init__.py:243)
                                └── _engine_run_backward (torch/autograd/graph.py:832)
                                    └── _EngineBase.run_backward (<built-in>)
                                        ← C++ autograd 引擎，不可进一步分解
```

### 6.3 _inner_training_loop 直接子节点时间

```
_inner_training_loop (transformers/trainer.py:2353)          214.26s
├── free_memory (accelerate/accelerator.py:3785)               0.54s
├── deepspeed_init (transformers/integrations/deepspeed.py)    3.14s
├── train (torch/nn/modules/module.py:2872)                    0.32s  [model.train()]
├── prepare (accelerate/accelerator.py:1413)                  63.88s  [DeepSpeed 初始化]
├── get_model_param_count                                      0.25s
├── zero_grad                                                  0.22s
├── training_step [step1, mb1]                                15.45s  ← warmup
├── floating_point_ops                                         0.38s
├── training_step [step1, mb2]                                27.45s  ← warmup (最慢)
├── training_step [step1, mb3]                                 9.26s
├── training_step [step1, mb4]                                12.79s
├── zero_grad                                                  0.23s
├── training_step [step2, mb1]                                 9.42s  ← 稳态
├── training_step [step2, mb2]                                 8.99s  ← 稳态
├── training_step [step2, mb3]                                 9.68s  ← 稳态
├── training_step [step2, mb4]                                12.23s  ← 稳态
├── zero_grad                                                  0.23s
└── _maybe_log_save_evaluate                                  36.63s  [保存]
```

**稳态单 step（4 micro-batches）**：~40.3s（pyinstrument 采样，与 nsys 的 35.5s 有差异因采样开销）

### 6.4 每个 training_step 内部分解（pyinstrument）

以稳态 step 为例（~9-12s）：
- **Forward (compute_loss)**：~6.33s
  - DeepSeek-V2 model forward：~5.96s
    - gradient checkpointing：~5.75s（含 ZeRO-3 CPU→GPU 参数搬运等待）
- **Backward**：~8.78s
  - autograd _EngineBase.run_backward：~8.78s（C++ 引擎内部）

---

## 七、关键发现与瓶颈总结

### 发现 1：GPU 利用率极低（4.9%），主要瓶颈是 CPU Python 开销和 PCIe 搬运
- 40.5s wall time 中仅 1.99s GPU 在执行 kernel
- CPU Python 开销 22.8s (56.2%)：ZeRO-3 hooks, parameter coordinator, autograd 调度
- HtoD 参数搬运 9.8s (24.2%)：CPU→GPU 通过 PCIe 搬运参数
- GPU 同步等待 5.8s (14.3%)：`cudaStreamSynchronize`

### 发现 2：GEMM 是 GPU kernel 时间的主体（68.5%）
- 修正了早期将 `Kernel2`（cutlass GEMM）误认为 NCCL AllGather 的错误
- GEMM 1,360.8ms / 1,990.5ms = 68.5%，这是合理的（计算密集操作占主导）
- 其中 MoE Expert MLP GEMM (w/ ReLU) 占 23.6%，是 MoE 架构的 expert 计算

### 发现 3：ZeRO-3 + CPU Offload 每个 micro-batch 搬运 ~61GB 参数
- 模型 31.4GB (bf16)，每 micro-batch 搬运 61GB ≈ 1.9× 模型大小
- 原因：forward 搬运一次 + backward（含 gradient checkpointing 重计算）再搬运
- PCIe Gen4 x16 带宽打满 ~25GB/s

### 发现 4：单卡 ZeRO-3 稳态不走 NCCL，而是用 tensor.to() 做 CPU→GPU 拷贝
- `partition_parameters.py:1438`: `if num_partitions == 1: return _no_gather_coalesced(params)`
- `NoGatherCoalescedHandle` 直接用 `param.ds_tensor.data.to(device=...)` 搬运
- 47K NCCL AllGather 和 52K broadcast 集中在 Step 1 warmup，Step 2 仅 1 次

### 发现 5：CPU 侧 gradient checkpointing 开销大（self time 分解）
- CheckpointFunction self time: **10.55s** (29.3%) — 其中 cudaStreamSync 3.35s + Python 调度 ~7.2s
- CheckpointFunctionBackward self time: **6.30s** (17.5%) — 其中 cudaStreamSync 2.34s + Python ~2.2s + kernel launch 0.86s
- 两者 self time 合计 **16.85s**，占 CPU self time 的 **46.7%**
- Self time 的主体不是子 op 执行，而是 ZeRO-3 hooks 的 Python 遍历 + GPU 同步等待

### 发现 6：DeepSpeed 初始化开销大（一次性）
- `_check_for_duplicates`：38.98s（参数去重检查）
- `_configure_zero_optimizer`：17.45s（ZeRO-3 优化器配置）
- `prepare` 总计：63.88s

### 发现 7：ZeRO-3 框架层 Python 开销（self time 视角）
- `LinearFunctionForZeroStage3` self: 1.08s（115K次, ~9.4μs/call Python 调度）
- `LinearFunctionForZeroStage3Backward` self: 0.60s（57K次）
- `PostBackwardFunctionModuleBackward` self: 1.09s + evaluate_function self: 3.97s → 共 **5.06s**
- `PreBackwardFunctionForModuleBackward` self: 0.64s
- ZeRO-3 hooks 相关 self time 合计 ~7.4s
- 加上 CheckpointFunction/Backward 中的 Python 调度 ~9.4s → 总 Python 框架 **~13.5s (37.4%)**

### 发现 8：数据拷贝/类型转换开销
- `aten::copy_` + `aten::to` + `aten::_to_copy`：~4.4s（CPU 侧调度时间）
- 对应 nsys 的 HtoD 9.8s（GPU 侧实际传输时间）
- 主要来自 ZeRO-3 offload 的 CPU→GPU 参数搬运

### 发现 9：MoE 路由开销（Sort/TopK）本身不大，但放大了搬运量
- Sort/TopK 仅占 GPU kernel 时间的 0.3%（5.8ms）
- 但 MoE 架构（64 experts/layer × 26 layers）导致参数量从 ~4GB 膨胀到 31.4GB
- ZeRO-3 按 module 整体 fetch，不区分活跃/非活跃 expert，搬运了大量无用参数

### 发现 10：Self Time vs Total Time 的重要区分
- cpu_op total time 合计 97.8s（含嵌套重复），self time 合计 36.05s（去重）
- CheckpointFunction total=13.80s → self=10.55s（76%是自身，24%在子op）—— 主要是 Python 调度 + sync
- CheckpointFunctionBackward total=21.97s → self=6.30s（29%是自身，71%在子op）—— 大部分时间在子 op（重计算 forward + backward）
- aten::mm total=self=3.15s（leaf op）—— CPU 调度时间已超 GPU 执行时间（3.15s vs 1.36s GEMM kernel）
- 详细分析方法和分解见 `02_analysis_methods.md` 第 9-11 节，完整结果见 `05_cpu_time_deep_analysis.md`

---

## 八、数据交叉验证

| 指标 | nsys sqlite | nsys JSON | torch.profiler | pyinstrument | 说明 |
|------|-------------|-----------|----------------|--------------|------|
| Step 2 fwd wall time | 14.15s (NVTX) | 14.15s | - | ~6.33s×? | nsys 是 NVTX 精确范围 |
| Step 2 bwd wall time | 21.16s (NVTX) | 21.16s | - | ~8.78s×? | |
| GPU kernel time | 1,990.5ms | 1,990.5ms* | - | - | *JSON 数据正确但名称截断 |
| HtoD memcpy time | **9.80s** | **不可见** | 0.921s(CPU侧) | 不可见 | nsys sqlite 独有 |
| Sync wait | **5.78s** | 不可见 | 5.72s | 不可见 | sqlite 和 torch.profiler 吻合 |
| GEMM GPU time | 1,360.8ms | 误标为"Kernel2" | aten::mm 3,152ms(CPU) | 不可见 | sqlite 给出正确分类 |
| NCCL (Step 2) | 无 NCCL kernel | 无 | 1次 all_gather_base | 不可见 | 单卡稳态无 NCCL |
| Python 调用栈 | 不可见 | 不可见 | 部分 (autograd层) | **完整** | pyinstrument 最详细 |
| HtoD 数据量 | **243GB** | 不可见 | 不可见 | 不可见 | 仅 nsys sqlite 可见 |
| CPU self time | 不可见 | 不可见 | **36.05s** (嵌套分析) | ~40.3s (采样) | torch.profiler 支持嵌套分解 |

### 关键教训
1. **nsys JSON 导出会截断 kernel 名称**，必须用 sqlite 的 `demangledName` 获取完整名称
2. **nsys JSON 不包含 MEMCPY 和 SYNC 事件**，这些关键数据仅在 sqlite 中
3. **torch.profiler 的 CUDA runtime 时间是 CPU 侧异步调度时间**，与 GPU 实际执行时间差异巨大（memcpy: 0.9s vs 9.8s）
4. 三种工具必须联合使用才能获得完整画面
