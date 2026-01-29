#!/usr/bin/env python3
"""
Step 3: 从 nsys sqlite 分析 GPU kernel（使用完整 demangled 名称，避免 JSON 截断问题）
输入：nsys sqlite 数据库 + Step 2 时间范围 (纳秒)
输出：GPU kernel 分类统计（forward/backward/合计），带完整 kernel 名称
"""
import sqlite3
import sys
import json
from collections import defaultdict


def categorize_kernel(name):
    """根据 demangled kernel 名称分类"""
    nl = name.lower()
    if 'cutlass::kernel2' in nl or 'gemm' in nl or 'gemmk' in nl:
        if 'relu' in nl:
            return 'GEMM (MoE Expert MLP w/ ReLU)'
        if '_nn_' in nl or '_nn>' in nl:
            return 'GEMM (NN layout - backward weight)'
        if '_tn_' in nl or '_tn>' in nl:
            return 'GEMM (TN layout - forward/bwd-input)'
        if '_nt_' in nl or '_nt>' in nl:
            return 'GEMM (NT layout)'
        return 'GEMM (other)'
    if 'gemvx' in nl:
        return 'GEMM (other)'
    if 'fmha' in nl or 'flash' in nl:
        if 'backward' in nl or 'cutlassb' in nl or 'dgrad' in nl:
            return 'FlashAttention Backward'
        return 'FlashAttention Forward'
    if 'softmax' in nl:
        return 'Softmax Backward' if 'backward' in nl else 'Softmax Forward'
    if 'splitkreduce' in nl:
        return 'SplitK Reduce (GEMM epilogue)'
    if 'reduce_kernel' in nl:
        return 'Reduction (norm/sum)'
    if 'vectorized_elementwise' in nl:
        if 'add' in nl: return 'Elementwise Add'
        if 'mul' in nl: return 'Elementwise Mul'
        return 'Elementwise (other)'
    if 'unrolled_elementwise' in nl:
        if 'copy' in nl: return 'Copy kernel'
        return 'Elementwise (unrolled)'
    if 'elementwise_kernel' in nl:
        return 'Elementwise (generic)'
    if 'radixsort' in nl or 'gathertopk' in nl:
        return 'Sort/TopK (MoE gate)'
    if 'cat_batch' in nl or 'catarray' in nl:
        return 'Cat/Concat'
    if 'nll_loss' in nl:
        return 'NLL Loss'
    if 'indexing' in nl or 'index_element' in nl:
        return 'Index/Embedding'
    return 'Other'


def query_kernels_in_ranges(cursor, ranges_ns, label):
    """查询指定时间范围内的 GPU kernels"""
    cats = defaultdict(lambda: {'count': 0, 'dur_ns': 0})

    for start, end in ranges_ns:
        cursor.execute("""
            SELECT s.value, k.end - k.start as dur
            FROM CUPTI_ACTIVITY_KIND_KERNEL k
            JOIN StringIds s ON k.demangledName = s.id
            WHERE k.start >= ? AND k.start <= ?
        """, (start, end))
        for name, dur in cursor.fetchall():
            cat = categorize_kernel(name)
            cats[cat]['count'] += 1
            cats[cat]['dur_ns'] += dur

    total_ns = sum(v['dur_ns'] for v in cats.values())
    total_cnt = sum(v['count'] for v in cats.values())
    print(f"\n--- {label} GPU Kernels ---")
    print(f"Total: {total_cnt} kernels, {total_ns/1e6:.1f}ms")
    print(f"\n| Category | Count | Time(ms) | % |")
    print(f"|----------|-------|----------|---|")
    for cat, v in sorted(cats.items(), key=lambda x: -x[1]['dur_ns']):
        pct = v['dur_ns'] / total_ns * 100 if total_ns else 0
        print(f"| {cat:<45} | {v['count']:>5} | {v['dur_ns']/1e6:>8.1f} | {pct:>4.1f}% |")

    return cats, total_ns


def query_top_kernels(cursor, step2_start_ns, step2_end_ns, limit=25):
    """查询 Step 2 中按时间排序的 Top Kernels（完整 demangled 名称）"""
    cursor.execute("""
        SELECT s.value as name, COUNT(*) as cnt, SUM(k.end - k.start) as total_ns
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        JOIN StringIds s ON k.demangledName = s.id
        WHERE k.start >= ? AND k.start <= ?
        GROUP BY k.demangledName
        ORDER BY total_ns DESC
        LIMIT ?
    """, (step2_start_ns, step2_end_ns, limit))

    print(f"\n--- Top {limit} Kernels (Complete Demangled Names) ---")
    print(f"\n| Kernel Name | Count | Time(ms) |")
    print(f"|-------------|-------|----------|")
    for row in cursor.fetchall():
        print(f"| {row[0][:90]:<90} | {row[1]:>5} | {row[2]/1e6:>8.1f} |")


def main():
    if len(sys.argv) < 3:
        print("Usage: python 03_nsys_gpu_kernels.py <nsys_sqlite_path> <time_ranges_json>")
        print("  time_ranges_json: JSON file with fwd_ranges_ns, bwd_ranges_ns, step2_start_ns, step2_end_ns")
        print("  (output from 02_nsys_nvtx_timeline.py, converted to nanoseconds)")
        sys.exit(1)

    sqlite_path = sys.argv[1]
    ranges_path = sys.argv[2]

    with open(ranges_path) as f:
        ranges = json.load(f)

    conn = sqlite3.connect(sqlite_path)
    cursor = conn.cursor()

    # Forward kernels
    fwd_cats, fwd_total = query_kernels_in_ranges(
        cursor, ranges['fwd_ranges_ns'], "Forward")

    # Backward kernels
    bwd_cats, bwd_total = query_kernels_in_ranges(
        cursor, ranges['bwd_ranges_ns'], "Backward")

    # Combined
    combined = defaultdict(lambda: {'count': 0, 'dur_ns': 0})
    for cats in [fwd_cats, bwd_cats]:
        for cat, v in cats.items():
            combined[cat]['count'] += v['count']
            combined[cat]['dur_ns'] += v['dur_ns']

    combined_total = fwd_total + bwd_total
    print(f"\n--- Forward + Backward Combined ---")
    print(f"Total GPU kernel time: {combined_total/1e6:.1f}ms")
    print(f"\n| Category | Count | Time(ms) | % |")
    print(f"|----------|-------|----------|---|")
    for cat, v in sorted(combined.items(), key=lambda x: -x[1]['dur_ns']):
        pct = v['dur_ns'] / combined_total * 100 if combined_total else 0
        print(f"| {cat:<45} | {v['count']:>5} | {v['dur_ns']/1e6:>8.1f} | {pct:>4.1f}% |")

    # GEMM subtotal
    gemm_ns = sum(v['dur_ns'] for c, v in combined.items() if 'GEMM' in c)
    print(f"\nGEMM subtotal: {gemm_ns/1e6:.1f}ms = {gemm_ns/combined_total*100:.1f}%")

    # Top kernels with full names
    query_top_kernels(cursor, ranges['step2_start_ns'], ranges['step2_end_ns'])

    conn.close()


if __name__ == '__main__':
    main()
