#!/usr/bin/env python3
"""
Step 5: torch.profiler cpu_op 分析 — Total Time 聚合 + CUDA Runtime 统计
输入：torch_trace.json + Step 2 时间范围 (微秒)
输出：Top CPU ops (total time), CUDA runtime 调用统计, NCCL 通信调用
"""
import json
import sys
from collections import defaultdict


def load_step2_events(torch_trace_path, step2_start_us, step2_end_us):
    """加载 Step 2 范围内的 torch.profiler 事件"""
    print(f"Loading {torch_trace_path} (may take a while for large files)...")
    with open(torch_trace_path) as f:
        data = json.load(f)
    trace_events = data['traceEvents']
    print(f"Total events: {len(trace_events)}")

    step2_events = []
    for e in trace_events:
        ts = e.get('ts', 0)
        if ts < step2_start_us or ts > step2_end_us:
            continue
        if e.get('ph') != 'X':
            continue
        step2_events.append(e)

    print(f"Step 2 events (ph=X): {len(step2_events)}")
    return step2_events, trace_events


def analyze_cpu_ops(events, step2_start_us, step2_end_us):
    """分析 cpu_op 事件 Total Time（含嵌套重复）"""
    cpu_ops = defaultdict(lambda: {'count': 0, 'dur': 0.0})
    for e in events:
        if e.get('cat') != 'cpu_op':
            continue
        name = e.get('name', '')
        dur = e.get('dur', 0)
        cpu_ops[name]['count'] += 1
        cpu_ops[name]['dur'] += dur

    total_cpu = sum(v['dur'] for v in cpu_ops.values())
    print(f"\n{'='*60}")
    print(f"=== CPU Ops Total Time (includes nesting) ===")
    print(f"{'='*60}")
    print(f"Total cpu_op inclusive time: {total_cpu/1e6:.3f}s")
    print(f"\n| Rank | Operation | Count | Total(ms) | % |")
    print(f"|------|-----------|-------|-----------|---|")

    for rank, (name, v) in enumerate(sorted(cpu_ops.items(), key=lambda x: -x[1]['dur'])[:30], 1):
        pct = v['dur'] / total_cpu * 100
        print(f"| {rank:>4} | {name[:60]:<60} | {v['count']:>7} | {v['dur']/1e3:>9.1f} | {pct:>4.1f}% |")

    return cpu_ops


def analyze_cuda_runtime(events):
    """分析 CUDA Runtime 调用统计"""
    cuda_rt = defaultdict(lambda: {'count': 0, 'dur': 0.0})
    for e in events:
        if e.get('cat') != 'cuda_runtime':
            continue
        name = e.get('name', '')
        cuda_rt[name]['count'] += 1
        cuda_rt[name]['dur'] += e.get('dur', 0)

    total_rt = sum(v['dur'] for v in cuda_rt.values())
    print(f"\n{'='*60}")
    print(f"=== CUDA Runtime Calls ===")
    print(f"{'='*60}")
    print(f"Total CUDA runtime time: {total_rt/1e6:.3f}s")
    print(f"\n| Call | Count | Time(s) | % |")
    print(f"|------|-------|---------|---|")

    for name, v in sorted(cuda_rt.items(), key=lambda x: -x[1]['dur'])[:15]:
        pct = v['dur'] / total_rt * 100 if total_rt else 0
        print(f"| {name:<40} | {v['count']:>7} | {v['dur']/1e6:>7.3f} | {pct:>4.1f}% |")

    return cuda_rt


def analyze_nccl(events):
    """分析 NCCL 通信操作"""
    nccl_ops = defaultdict(lambda: {'count': 0, 'dur': 0.0})
    for e in events:
        if e.get('cat') != 'user_annotation':
            continue
        name = e.get('name', '')
        if 'nccl' not in name:
            continue
        nccl_ops[name]['count'] += 1
        nccl_ops[name]['dur'] += e.get('dur', 0)

    print(f"\n{'='*60}")
    print(f"=== NCCL Communication (Step 2) ===")
    print(f"{'='*60}")

    if not nccl_ops:
        print("No NCCL calls in Step 2 (expected for single-GPU ZeRO-3)")
    else:
        for name, v in sorted(nccl_ops.items(), key=lambda x: -x[1]['dur']):
            print(f"  {name}: count={v['count']} dur={v['dur']/1e6:.3f}s")

    return nccl_ops


def identify_threads(events):
    """识别各线程的角色（主线程 vs autograd 线程等）"""
    by_thread = defaultdict(lambda: {'count': 0, 'dur': 0})
    for e in events:
        if e.get('cat') != 'cpu_op':
            continue
        tid = e.get('tid', '')
        by_thread[tid]['count'] += 1
        by_thread[tid]['dur'] += e.get('dur', 0)

    print(f"\n{'='*60}")
    print(f"=== Thread Identification ===")
    print(f"{'='*60}")
    print(f"\n| TID | Event Count | Total(s) | Role |")
    print(f"|-----|------------|----------|------|")

    threads = sorted(by_thread.items(), key=lambda x: -x[1]['dur'])
    for tid, v in threads:
        role = "main (forward)" if v['count'] < 1000000 else "autograd (backward)"
        print(f"| {tid} | {v['count']:>10} | {v['dur']/1e6:>8.1f} | {role} |")

    return {tid: v for tid, v in threads}


def main():
    if len(sys.argv) < 4:
        print("Usage: python 05_torch_cpu_ops.py <torch_trace_path> <step2_start_us> <step2_end_us>")
        print("  step2_start_us, step2_end_us: Step 2 time range in microseconds")
        sys.exit(1)

    torch_trace_path = sys.argv[1]
    step2_start_us = float(sys.argv[2])
    step2_end_us = float(sys.argv[3])

    events, all_events = load_step2_events(torch_trace_path, step2_start_us, step2_end_us)

    analyze_cpu_ops(events, step2_start_us, step2_end_us)
    analyze_cuda_runtime(events)
    analyze_nccl(events)
    identify_threads(events)


if __name__ == '__main__':
    main()
