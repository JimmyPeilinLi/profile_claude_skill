#!/usr/bin/env python3
"""
Step 8: Pyinstrument 代码路径分析 — 调用栈展开 + Step 2 micro-batch 分解
输入：pyinstrument_trace.json
输出：training_step 内部分解、forward/backward 调用链、代码路径映射
"""
import json
import sys


def find_frame(frame, name):
    """递归查找包含指定名称的 frame"""
    if name in frame.get('function', ''):
        return frame
    for c in frame.get('children', []):
        r = find_frame(c, name)
        if r:
            return r
    return None


def find_all_frames(frame, name, results=None):
    """查找所有包含指定名称的 frames"""
    if results is None:
        results = []
    if name in frame.get('function', ''):
        results.append(frame)
    for c in frame.get('children', []):
        find_all_frames(c, name, results)
    return results


def print_tree(frame, depth=0, min_time=0.1, max_depth=12):
    """打印调用树，含 self time"""
    if depth > max_depth:
        return
    t = frame.get('time', 0)
    if t < min_time:
        return
    fn = frame.get('function', '')
    fp = frame.get('file_path_short', '')
    ln = frame.get('line_no', '')
    child_t = sum(c.get('time', 0) for c in frame.get('children', []))
    self_t = t - child_t
    self_str = f"  [self={self_t:.2f}s]" if self_t > 0.05 else ""
    print(f"{'  ' * depth}{fn} ({fp}:{ln}) {t:.2f}s{self_str}")
    for c in sorted(frame.get('children', []), key=lambda x: -x.get('time', 0)):
        print_tree(c, depth + 1, min_time, max_depth)


def analyze_pyinstrument(pyinstrument_path):
    """完整的 pyinstrument 分析"""
    print(f"Loading {pyinstrument_path}...")
    with open(pyinstrument_path) as f:
        data = json.load(f)

    root = data['root_frame']
    print(f"Total time: {data.get('duration', root.get('time', 0)):.2f}s")

    # 1. 顶层调用树
    print(f"\n{'='*60}")
    print(f"=== Top-level Call Tree (min 2s) ===")
    print(f"{'='*60}")
    print_tree(root, min_time=2.0, max_depth=6)

    # 2. _inner_training_loop 直接子节点
    inner = find_frame(root, '_inner_training_loop')
    if inner:
        print(f"\n{'='*60}")
        print(f"=== _inner_training_loop Direct Children ===")
        print(f"{'='*60}")
        for c in sorted(inner.get('children', []), key=lambda x: -x.get('time', 0)):
            t = c.get('time', 0)
            if t >= 0.2:
                fn = c.get('function', '')
                fp = c.get('file_path_short', '')
                ln = c.get('line_no', '')
                print(f"  {fn} ({fp}:{ln}) {t:.2f}s")

    # 3. 每个 training_step 的时间
    ts_frames = find_all_frames(root, 'training_step')
    if ts_frames:
        print(f"\n{'='*60}")
        print(f"=== Training Step Times ===")
        print(f"{'='*60}")
        for i, ts in enumerate(ts_frames):
            step = i // 4 + 1
            mb = i % 4 + 1
            note = "warmup" if step == 1 else "steady"
            print(f"  Step {step} MB {mb}: {ts.get('time', 0):.2f}s ({note})")

    # 4. 稳态 step 的深度展开
    if len(ts_frames) >= 5:
        print(f"\n{'='*60}")
        print(f"=== Steady State Micro-batch Deep Expansion ===")
        print(f"{'='*60}")
        # 取第一个稳态 micro-batch
        steady_mb = ts_frames[4]
        print_tree(steady_mb, min_time=0.05, max_depth=10)

    # 5. Forward 调用链
    print(f"\n{'='*60}")
    print(f"=== Forward Call Chain ===")
    print(f"{'='*60}")
    fwd_frame = find_frame(root, 'compute_loss')
    if fwd_frame:
        print_tree(fwd_frame, min_time=0.1, max_depth=12)

    # 6. Backward 调用链
    print(f"\n{'='*60}")
    print(f"=== Backward Call Chain ===")
    print(f"{'='*60}")
    bwd_frame = find_frame(root, 'run_backward')
    if not bwd_frame:
        bwd_frame = find_frame(root, '_engine_run_backward')
    if bwd_frame:
        print_tree(bwd_frame, min_time=0.1, max_depth=8)


def main():
    if len(sys.argv) < 2:
        print("Usage: python 08_pyinstrument_analysis.py <pyinstrument_trace_path>")
        sys.exit(1)
    analyze_pyinstrument(sys.argv[1])


if __name__ == '__main__':
    main()
