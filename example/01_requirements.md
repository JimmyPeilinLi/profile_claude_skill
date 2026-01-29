# Profile 分析功能需求

## 背景
对 DeepSeek-V2-Lite-Chat 模型进行 LoRA SFT 微调，使用 DeepSpeed ZeRO-3 offload，
基于 LlamaFactory 框架。需要深入理解训练过程中各阶段的性能瓶颈。

## 训练配置
- 模型：DeepSeek-V2-Lite-Chat（MoE 架构，15.7B 参数，64 routed + 2 shared experts/layer）
- 微调方式：LoRA
- DeepSpeed：ZeRO Stage 3 + CPU offload
- 精度：bf16
- batch_size=1, gradient_accumulation_steps=4, max_steps=2
- 单卡训练（单 GPU, RTX 4090 48GB）

## Profile 采集方案

### trace_03：nsys + pyinstrument
```bash
LLAMAFACTORY_NSYS_RANGE=cuda \
CUDA_VISIBLE_DEVICES=4 FORCE_TORCHRUN=1 \
  nsys profile -t cuda,nvtx,osrt,cudnn,cublas \
    -o /mnt/data/lpl/kernel_new_test_adapter/baseline_zero/trace_03 \
    python -m torch.distributed.run \
    --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_addr 127.0.0.1 --master_port 37393 \
  /home/lpl/klora-baseline/LlamaFactory/src/llamafactory/launcher.py \
  --model_name_or_path /mnt/data3/models/DeepSeek-V2-Lite-Chat \
  --stage sft --do_train --finetuning_type lora \
  --dataset identity,alpaca_en_demo \
  --deepspeed examples/deepspeed/ds_z3_offload_config.json \
  --bf16 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --output_dir /mnt/data/lpl/kernel_new_test_adapter/baseline_zero/trace_03/ --max_steps 2
```
- 目的：获取精确的 CUDA 时间线 + Python 热点
- nsys 捕获 CUDA kernel、NVTX 标记、OS runtime、cuDNN、cuBLAS
- pyinstrument 捕获 Python 调用栈采样
- **重要**：nsys 同时生成 `.nsys-rep`（可导出 JSON）和 `.sqlite` 数据库。
  sqlite 包含完整的 demangled kernel 名（JSON 导出会截断），以及 memcpy、sync 等详细信息。

### trace_04：torch.profiler
```bash
LLAMAFACTORY_TORCH_PROFILER=1 \
CUDA_VISIBLE_DEVICES=6 FORCE_TORCHRUN=1 \
    python -m torch.distributed.run \
    --nnodes 1 --node_rank 0 --nproc_per_node 1 --master_addr 127.0.0.1 --master_port 37393 \
  /home/lpl/klora-baseline/LlamaFactory/src/llamafactory/launcher.py \
  --model_name_or_path /mnt/data3/models/DeepSeek-V2-Lite-Chat \
  --stage sft --do_train --finetuning_type lora \
  --dataset identity,alpaca_en_demo \
  --deepspeed examples/deepspeed/ds_z3_offload_config.json \
  --bf16 --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 4 \
  --output_dir /mnt/data/lpl/kernel_new_test_adapter/baseline_zero/trace_04 --max_steps 2
```
- 目的：获取 PyTorch 操作级详情（cpu_op, cuda_runtime, autograd 等）
- 注意：torch.profiler 自身有额外开销，不用于精确计时

## 分析需求
1. 去掉开头的 prepare/load 阶段和结尾的 save 阶段，只关注中间的 forward + backward
2. 统计 forward/backward 中每一步底层调用的时间
3. 区分各种操作的时间占比
4. 给出 pyinstrument 中对应的代码位置
5. 三种 profile 工具的数据互补分析：
   - nsys：精确的 GPU kernel 时间线、NVTX 标记、**memcpy (HtoD/DtoH)**、**sync 事件**
   - torch.profiler：PyTorch aten 操作级别、autograd 引擎、CUDA runtime 调用
   - pyinstrument：Python 代码热点和调用栈
6. **nsys JSON 导出截断问题**：nsys 导出的 JSON 会截断 kernel 名称（如 `cutlass::Kernel2<...>` 变成 `Kernel2`），
   必须通过 nsys sqlite 的 `demangledName` 字段获取完整名称
7. **CPU↔GPU 数据搬运分析**：通过 nsys sqlite 的 `CUPTI_ACTIVITY_KIND_MEMCPY` 表分析
   HtoD/DtoH/DtoD 的数据量和时间
8. **CPU 时间深度分析（self time vs total time）**：
   - torch.profiler 的 cpu_op 事件是嵌套的（如 CheckpointFunctionBackward 包含 PostBackwardFunction 包含 LinearFunctionForZeroStage3 包含 aten::mm）
   - 必须区分 total time（含子调用）和 self time（自身开销），否则会重复计算
   - 使用 stack-based interval containment 算法从 3.7M 事件中构建父子关系，计算 self time
   - 进一步分析每个关键 op 内部的 CUDA runtime 调用（cudaStreamSynchronize, cudaLaunchKernel, cudaMemcpyAsync），
     区分"Python 框架调度"和"GPU 同步等待"两类开销
   - 映射到 DeepSpeed/LlamaFactory 源码的具体函数和行号
9. **Step 2 完整时间归因（操作级别）**：
   - 将 self time 的抽象分类（如 "ZeRO-3 参数调度"）替换为具体代码操作（如 "fetch_sub_module Python 遍历"、"权重搬运同步等待"）
   - 建立一级→二级→三级层次分类：大门类（计算/同步/框架调度/其他）→ 具体操作 → aten op 或源码行
   - 综合所有 profile 数据源，对 Step 2 forward+backward 给出完整的、不重叠的时间预算表
   - 最终概括为面向优化的四大门类占比

## Profile 数据文件
- trace_03/profile/trace_03_nsys.json (310MB) - nsys 导出的 Chrome trace 格式（kernel 名称被截断）
- trace_03/profile/trace_03_nsys.sqlite (1.8GB) - nsys sqlite 数据库（包含完整 demangled 名称、memcpy、sync）
- trace_03/profile/pyinstrument_trace.json (149MB) - pyinstrument JSON
- trace_03/profile/pyinstrument_profile.html (6.9MB) - pyinstrument HTML 报告
- trace_04/profile/torch_trace.json (4.5GB) - torch.profiler Chrome trace 格式
- trace_04/profile/pyinstrument_trace.json (152MB) - trace_04 的 pyinstrument
