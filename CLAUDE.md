# CLAUDE.md - Training Profile Toolkit

## 项目简介

这是一个 PyTorch + DeepSpeed 训练性能 Top-Down 分析工具包，包含一个 Claude Code Skill 和配套的分析脚本。

## 目录结构

```
profile_toolkit/
├── .claude-plugin/
│   └── marketplace.json          # Claude Code plugin 注册
├── skills/
│   └── profile-training/
│       └── SKILL.md              # Skill 定义（核心）
├── scripts/                      # 独立可运行的分析脚本
│   ├── 01_explore_data.py        # 数据探索
│   ├── 02_nsys_nvtx_timeline.py  # NVTX 时间线提取
│   ├── 03_nsys_gpu_kernels.py    # GPU kernel 分类
│   ├── 04_nsys_memcpy_sync.py    # Memcpy + Sync 分析
│   ├── 05_torch_cpu_ops.py       # CPU ops Total Time
│   ├── 06_self_time.py           # Self Time 计算（核心）
│   ├── 07_cuda_runtime_attribution.py  # CUDA Runtime 归因
│   └── 08_pyinstrument_analysis.py     # 代码路径分析
├── CLAUDE.md                     # 本文件
└── README.md                     # 项目说明
```

## 输入数据要求

Skill 需要以下三种 profile 数据（至少提供两种即可启动部分分析）：

1. **nsys**: `.sqlite` 文件（必须）+ `.json` 文件（可选）
2. **torch.profiler**: `torch_trace.json`（Chrome trace 格式）
3. **pyinstrument**: `pyinstrument_trace.json`

## 分析输出

Skill 会生成以下 markdown 文档：
- 训练整体时间分布
- Step 级 forward/backward wall time
- GPU kernel 分类统计
- 数据搬运（Memcpy）深度分析
- CPU Self Time 层次化分解
- 完整时间归因大表（一级→二级→三级分类）

## 关键注意事项

1. **nsys JSON 会截断 kernel 名称**：必须用 sqlite 的 `demangledName` 获取完整名称
2. **torch.profiler cpu_op 是嵌套的**：必须用 self time 而非 total time 避免重复计算
3. **CUDA runtime 时间是 CPU 侧异步调度时间**：与 GPU 实际执行时间有巨大差异
4. **单卡 ZeRO-3 不走 NCCL**：使用 `tensor.to(device)` 替代 AllGather
