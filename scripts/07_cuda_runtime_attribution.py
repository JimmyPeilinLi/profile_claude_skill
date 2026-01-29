#!/usr/bin/env python3
"""
Step 7: CUDA Runtime 归因到关键 cpu_op — 分解 self time 为 "GPU sync 等待" vs "Python 调度"
输入：torch_trace.json + Step 2 时间范围 (微秒)
输出：每个关键 op 内部的 cudaStreamSync/cudaLaunchKernel/cudaMemcpyAsync 时间

通过 bisect 二分查找，将 cuda_runtime 事件匹配到包含它的 cpu_op 事件。
"""
import json
import sys
import bisect
from collections import defaultdict


def attribute_cuda_runtime(torch_trace_path, step2_start_us, step2_end_us):
    """将 CUDA runtime 调用归因到关键 cpu_op"""
    print(f"Loading {torch_trace_path}...")
    with open(torch_trace_path) as f:
        data = json.load(f)
    trace_events = data['traceEvents']

    # 关键 op 列表
    key_op_names = [
        'CheckpointFunction',
        'CheckpointFunctionBackward',
        'autograd::engine::evaluate_function: PostBackwardFunctionModuleBackward',
        'PostBackwardFunctionModuleBackward',
        'PreBackwardFunctionForModuleBackward',
        'LinearFunctionForZeroStage3',
        'LinearFunctionForZeroStage3Backward',
    ]

    # 收集关键 op 事件并按线程分组
    key_ops = defaultdict(lambda: {'events': [], 'tid': None})
    for e in trace_events:
        ts = e.get('ts', 0)
        if ts < step2_start_us or ts > step2_end_us:
            continue
        if e.get('ph') != 'X' or e.get('cat') != 'cpu_op':
            continue
        name = e.get('name', '')
        if name in key_op_names:
            key_ops[name]['events'].append(e)
            key_ops[name]['tid'] = e.get('tid')

    # 收集 cuda_runtime 事件按线程分组
    rt_by_thread = defaultdict(list)
    for e in trace_events:
        ts = e.get('ts', 0)
        if ts < step2_start_us or ts > step2_end_us:
            continue
        if e.get('ph') != 'X' or e.get('cat') != 'cuda_runtime':
            continue
        rt_by_thread[e.get('tid', '')].append(e)

    print(f"\n{'='*60}")
    print(f"=== CUDA Runtime Attribution to Key Ops ===")
    print(f"{'='*60}")

    for op_name, info in sorted(key_ops.items(), key=lambda x: -sum(e.get('dur', 0) for e in x[1]['events'])):
        events = info['events']
        tid = info['tid']
        if not events:
            continue

        total_dur = sum(e.get('dur', 0) for e in events)

        # 构建排序的区间列表用于二分查找
        intervals = sorted([(e['ts'], e['ts'] + e.get('dur', 0)) for e in events])
        starts = [iv[0] for iv in intervals]

        # 在同一线程的 cuda_runtime 事件中查找被包含的
        rt_agg = defaultdict(lambda: {'count': 0, 'dur': 0})
        rt_events = rt_by_thread.get(tid, [])

        for e in rt_events:
            ts = e['ts']
            idx = bisect.bisect_right(starts, ts) - 1
            if idx >= 0 and intervals[idx][0] <= ts <= intervals[idx][1]:
                rt_agg[e['name']]['count'] += 1
                rt_agg[e['name']]['dur'] += e.get('dur', 0)

        rt_total = sum(v['dur'] for v in rt_agg.values())

        print(f"\n--- {op_name} ---")
        print(f"  Instances: {len(events)}, Total dur: {total_dur/1e6:.3f}s, TID: {tid}")
        print(f"  CUDA Runtime inside:")
        for rn, v in sorted(rt_agg.items(), key=lambda x: -x[1]['dur']):
            print(f"    {rn:<40} cnt={v['count']:>6} dur={v['dur']/1e3:>8.1f}ms")
        print(f"  CUDA Runtime total: {rt_total/1e3:.1f}ms")
        print(f"  Non-CUDA (Python/C++ dispatch): {(total_dur - rt_total)/1e3:.1f}ms")


def main():
    if len(sys.argv) < 4:
        print("Usage: python 07_cuda_runtime_attribution.py <torch_trace_path> <step2_start_us> <step2_end_us>")
        sys.exit(1)

    attribute_cuda_runtime(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))


if __name__ == '__main__':
    main()
