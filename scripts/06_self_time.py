#!/usr/bin/env python3
"""
Step 6: cpu_op Self Time 计算 — Stack-based Interval Containment 算法
输入：torch_trace.json + Step 2 时间范围 (微秒)
输出：去重后的 self time 排名、按功能分组的 self time

核心算法：
  1. 按线程分组 cpu_op 事件
  2. 每个线程内按 (ts, -dur) 排序（相同起始时间，长事件先入栈）
  3. 维护栈结构，栈顶是当前事件的父事件
  4. child_dur[parent] += child.dur
  5. self_time = dur - child_dur
"""
import json
import sys
from collections import defaultdict


def compute_self_time(torch_trace_path, step2_start_us, step2_end_us):
    """计算所有 cpu_op 的 self time"""
    print(f"Loading {torch_trace_path}...")
    with open(torch_trace_path) as f:
        data = json.load(f)
    trace_events = data['traceEvents']

    # 按线程收集 cpu_op 事件
    by_thread = defaultdict(list)
    for e in trace_events:
        ts = e.get('ts', 0)
        if ts < step2_start_us or ts > step2_end_us:
            continue
        if e.get('ph') != 'X' or e.get('cat') != 'cpu_op':
            continue
        by_thread[e.get('tid', '')].append(e)

    total_events = sum(len(v) for v in by_thread.values())
    print(f"Step 2 cpu_op events: {total_events} across {len(by_thread)} threads")

    # 对每个线程计算 self time
    all_self = defaultdict(lambda: {'count': 0, 'total': 0, 'self': 0})

    for tid, ops in by_thread.items():
        print(f"  Processing thread {tid}: {len(ops)} events...")

        ops_list = [{'name': e['name'], 'ts': e['ts'], 'dur': e.get('dur', 0),
                     'end': e['ts'] + e.get('dur', 0)} for e in ops]

        # 按 (ts, -dur) 排序：相同起始时间，长事件先入栈成为父事件
        ops_list.sort(key=lambda x: (x['ts'], -x['dur']))

        child_dur = [0] * len(ops_list)
        stack = []  # 栈中存储索引

        for i, e in enumerate(ops_list):
            # 弹出已结束的事件
            while stack and ops_list[stack[-1]]['end'] < e['ts']:
                stack.pop()
            # 栈顶是当前事件的父事件
            if stack:
                child_dur[stack[-1]] += e['dur']
            stack.append(i)

        # 聚合 self time
        for i, e in enumerate(ops_list):
            self_time = max(0, e['dur'] - child_dur[i])
            all_self[e['name']]['count'] += 1
            all_self[e['name']]['total'] += e['dur']
            all_self[e['name']]['self'] += self_time

    total_self = sum(v['self'] for v in all_self.values())
    total_inclusive = sum(v['total'] for v in all_self.values())

    print(f"\nTotal inclusive time: {total_inclusive/1e6:.3f}s")
    print(f"Total self time:     {total_self/1e6:.3f}s")

    # Self Time Top 20
    print(f"\n{'='*60}")
    print(f"=== Self Time Ranking Top 20 ===")
    print(f"{'='*60}")
    print(f"\n| Rank | Operation | Count | Total(ms) | Self(ms) | Self% |")
    print(f"|------|-----------|-------|-----------|----------|-------|")

    for rank, (name, v) in enumerate(sorted(all_self.items(), key=lambda x: -x[1]['self'])[:20], 1):
        pct = v['self'] / total_self * 100
        print(f"| {rank:>4} | {name[:55]:<55} | {v['count']:>7} | {v['total']/1e3:>9.1f} | {v['self']/1e3:>8.1f} | {pct:>4.1f}% |")

    # 功能分组
    groups = {
        'ZeRO-3 参数调度 (Python)': [],
        'GPU 同步等待': [],
        'CUDA op 调度': [],
        'Autograd engine 开销': [],
        'Checkpoint 框架开销': [],
        '内存管理': [],
        '其他': [],
    }

    for name, v in all_self.items():
        nl = name.lower()
        if any(k in nl for k in ['checkpointfunction', 'checkpoint']):
            if 'backward' in nl:
                groups['Checkpoint 框架开销'].append(v['self'])
            else:
                # CheckpointFunction forward self time 含 ZeRO-3 调度
                groups['ZeRO-3 参数调度 (Python)'].append(v['self'])
        elif any(k in nl for k in ['postbackward', 'prebackward', 'linearfunctionforzero']):
            groups['ZeRO-3 参数调度 (Python)'].append(v['self'])
        elif 'evaluate_function' in nl:
            groups['Autograd engine 开销'].append(v['self'])
        elif nl.startswith('aten::') and v['self'] == v['total']:  # leaf ops
            if any(k in nl for k in ['empty', 'zeros', 'ones']):
                groups['内存管理'].append(v['self'])
            elif any(k in nl for k in ['mm', 'matmul', 'addmm', 'copy_', 'mul', 'add']):
                groups['CUDA op 调度'].append(v['self'])
            else:
                groups['其他'].append(v['self'])
        else:
            groups['其他'].append(v['self'])

    print(f"\n{'='*60}")
    print(f"=== Self Time by Functional Group ===")
    print(f"{'='*60}")
    print(f"\n| Group | Self Time(s) | % |")
    print(f"|-------|-------------|---|")

    for group, times in sorted(groups.items(), key=lambda x: -sum(x[1])):
        total = sum(times)
        pct = total / total_self * 100
        print(f"| {group:<30} | {total/1e6:>11.1f} | {pct:>4.1f}% |")

    return all_self, total_self


def main():
    if len(sys.argv) < 4:
        print("Usage: python 06_self_time.py <torch_trace_path> <step2_start_us> <step2_end_us>")
        sys.exit(1)

    compute_self_time(sys.argv[1], float(sys.argv[2]), float(sys.argv[3]))


if __name__ == '__main__':
    main()
