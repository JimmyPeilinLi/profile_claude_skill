#!/usr/bin/env python3
"""
Step 2: 从 nsys JSON 提取 NVTX 标记的 forward/backward/optimizer 时间线
输入：nsys JSON (Chrome trace format)
输出：每个 micro-batch 的 forward/backward wall time，识别 warmup vs 稳态 step
"""
import json
import sys
from collections import defaultdict

def extract_nvtx_timeline(nsys_json_path):
    """提取 NVTX forward/backward/optimizer 事件时间线"""
    print(f"Loading {nsys_json_path}...")
    with open(nsys_json_path) as f:
        events = json.load(f)
    print(f"Loaded {len(events)} events")

    # 查找训练相关 NVTX markers
    keywords = ['forward', 'backward', 'step', 'train', 'loss', 'optim',
                'zero', 'allreduce', 'allgather', 'reduce_scatter']

    marker_names = set()
    for e in events:
        n = e.get('name', '')
        if any(kw in n.lower() for kw in keywords):
            marker_names.add(n)

    print(f"\nTraining-related NVTX markers:")
    for m in sorted(marker_names):
        count = sum(1 for e in events if e.get('name') == m)
        print(f"  {m}: {count}")

    # 提取 forward/backward/step 事件
    fwd_bwd = []
    for e in events:
        n = e.get('name', '')
        if n in ('DeepSpeedEngine.forward', 'DeepSpeedEngine.backward',
                 'DeepSpeedZeroOptimizer_Stage3.backward',
                 'DeepSpeedZeroOptimizer_Stage3.step'):
            fwd_bwd.append({
                'name': n,
                'ts': e['ts'],
                'dur': e.get('dur', 0),
                'end': e['ts'] + e.get('dur', 0)
            })

    fwd_bwd.sort(key=lambda x: x['ts'])

    # 按 forward/backward 配对分析
    print(f"\n{'='*80}")
    print(f"Forward/Backward/Step Timeline:")
    print(f"{'='*80}")

    fwd_events = [e for e in fwd_bwd if 'forward' in e['name'].lower()]
    bwd_events = [e for e in fwd_bwd if 'backward' in e['name'].lower()
                  and 'DeepSpeedEngine' in e['name']]
    step_events = [e for e in fwd_bwd if 'step' in e['name'].lower()]

    print(f"\n| MB# | Forward (s) | Backward (s) | Note |")
    print(f"|-----|------------|-------------|------|")

    for i, (f, b) in enumerate(zip(fwd_events, bwd_events)):
        note = "warmup" if i < 4 else "steady"
        print(f"| {i+1:3d} | {f['dur']/1e6:10.3f} | {b['dur']/1e6:11.3f} | {note} |")

        if i == 3 and step_events:
            print(f"| **Optimizer Step 1** | {step_events[0]['dur']/1e6:.3f} | | |")

    if len(step_events) > 1:
        print(f"| **Optimizer Step 2** | {step_events[1]['dur']/1e6:.3f} | | |")

    # 计算稳态 step 统计
    if len(fwd_events) >= 8:
        steady_fwd = fwd_events[4:8]
        steady_bwd = bwd_events[4:8]
        total_fwd = sum(e['dur'] for e in steady_fwd) / 1e6
        total_bwd = sum(e['dur'] for e in steady_bwd) / 1e6
        opt_time = step_events[1]['dur'] / 1e6 if len(step_events) > 1 else 0

        print(f"\n--- Step 2 (Steady State) Summary ---")
        print(f"4× Forward:  {total_fwd:.2f}s")
        print(f"4× Backward: {total_bwd:.2f}s")
        print(f"Optimizer:   {opt_time:.2f}s")
        print(f"Total:       {total_fwd + total_bwd + opt_time:.2f}s")

        # 输出 time ranges for downstream scripts
        print(f"\n--- Step 2 Time Ranges (microseconds, for downstream scripts) ---")
        print(f"fwd_ranges = [")
        for e in steady_fwd:
            print(f"    ({e['ts']:.3f}, {e['ts'] + e['dur']:.3f}),")
        print(f"]")
        print(f"bwd_ranges = [")
        for e in steady_bwd:
            print(f"    ({e['ts']:.3f}, {e['ts'] + e['dur']:.3f}),")
        print(f"]")
        if len(step_events) > 1:
            s = step_events[1]
            print(f"step2_range = ({s['ts']:.3f}, {s['ts'] + s['dur']:.3f})")

    return {
        'fwd_events': fwd_events,
        'bwd_events': bwd_events,
        'step_events': step_events,
    }


def main():
    if len(sys.argv) < 2:
        print("Usage: python 02_nsys_nvtx_timeline.py <nsys_json_path>")
        sys.exit(1)
    extract_nvtx_timeline(sys.argv[1])


if __name__ == '__main__':
    main()
