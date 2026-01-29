#!/usr/bin/env python3
"""
Step 4: 从 nsys sqlite 分析 Memcpy (HtoD/DtoH/DtoD) 和 Sync 事件
输入：nsys sqlite 数据库 + Step 2 时间范围 (纳秒)
输出：数据搬运量、时间、带宽；同步等待时间
"""
import sqlite3
import sys
import json


def analyze_memcpy(cursor, step2_start_ns, step2_end_ns):
    """分析 CPU↔GPU 数据传输"""
    print(f"\n{'='*60}")
    print(f"=== Memcpy Analysis (Step 2) ===")
    print(f"{'='*60}")

    # copyKind: 1=HtoD, 2=DtoH, 8=DtoD (may vary by CUPTI version)
    cursor.execute("""
        SELECT copyKind,
               COUNT(*) as cnt,
               SUM(end - start) as time_ns,
               SUM(bytes) as total_bytes,
               AVG(bytes) as avg_bytes,
               MIN(bytes) as min_bytes,
               MAX(bytes) as max_bytes
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start >= ? AND start <= ?
        GROUP BY copyKind
        ORDER BY time_ns DESC
    """, (step2_start_ns, step2_end_ns))

    kind_names = {1: 'HtoD (CPU→GPU)', 2: 'DtoH (GPU→CPU)', 8: 'DtoD (GPU→GPU)'}
    total_time = 0
    total_bytes = 0

    print(f"\n| Direction | Count | Time(s) | Data(GB) | Avg(KB) | Bandwidth(GB/s) |")
    print(f"|-----------|-------|---------|----------|---------|-----------------|")

    for row in cursor.fetchall():
        kind = kind_names.get(row[0], f'Unknown({row[0]})')
        time_s = row[2] / 1e9
        data_gb = row[3] / 1e9
        avg_kb = row[4] / 1e3
        bw = data_gb / time_s if time_s > 0 else 0
        print(f"| {kind:<20} | {row[1]:>5} | {time_s:>7.2f} | {data_gb:>8.1f} | {avg_kb:>7.1f} | {bw:>15.1f} |")
        total_time += row[2]
        total_bytes += row[3]

    print(f"| {'Total':<20} | | {total_time/1e9:>7.2f} | {total_bytes/1e9:>8.1f} | | |")

    # HtoD 详细分析
    cursor.execute("""
        SELECT COUNT(*), SUM(bytes), SUM(end-start)
        FROM CUPTI_ACTIVITY_KIND_MEMCPY
        WHERE start >= ? AND start <= ? AND copyKind = 1
    """, (step2_start_ns, step2_end_ns))
    htod = cursor.fetchone()
    if htod and htod[0] > 0:
        print(f"\n--- HtoD Deep Analysis ---")
        print(f"Total HtoD: {htod[0]} transfers, {htod[1]/1e9:.1f}GB, {htod[2]/1e9:.2f}s")
        print(f"Bandwidth: {htod[1]/1e9 / (htod[2]/1e9):.1f} GB/s")
        print(f"Per micro-batch (÷4): {htod[1]/4/1e9:.1f} GB")

        # Size distribution
        cursor.execute("""
            SELECT
                CASE
                    WHEN bytes < 1024 THEN '< 1KB'
                    WHEN bytes < 1048576 THEN '1KB-1MB'
                    WHEN bytes < 10485760 THEN '1MB-10MB'
                    ELSE '> 10MB'
                END as size_bucket,
                COUNT(*),
                SUM(bytes),
                SUM(end-start)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY
            WHERE start >= ? AND start <= ? AND copyKind = 1
            GROUP BY size_bucket
            ORDER BY SUM(bytes) DESC
        """, (step2_start_ns, step2_end_ns))

        print(f"\n  HtoD Size Distribution:")
        print(f"  | Bucket | Count | Data(GB) | Time(s) |")
        print(f"  |--------|-------|----------|---------|")
        for row in cursor.fetchall():
            print(f"  | {row[0]:<10} | {row[1]:>5} | {row[2]/1e9:>8.2f} | {row[3]/1e9:>7.2f} |")


def analyze_sync(cursor, step2_start_ns, step2_end_ns):
    """分析 GPU 同步事件"""
    print(f"\n{'='*60}")
    print(f"=== Synchronization Analysis (Step 2) ===")
    print(f"{'='*60}")

    try:
        cursor.execute("""
            SELECT syncType, COUNT(*), SUM(end - start) as total_ns
            FROM CUPTI_ACTIVITY_KIND_SYNCHRONIZATION
            WHERE start >= ? AND start <= ?
            GROUP BY syncType
            ORDER BY total_ns DESC
        """, (step2_start_ns, step2_end_ns))

        print(f"\n| Sync Type | Count | Time(s) |")
        print(f"|-----------|-------|---------|")
        total = 0
        for row in cursor.fetchall():
            time_s = row[2] / 1e9
            print(f"| Type {row[0]:<5} | {row[1]:>5} | {time_s:>7.2f} |")
            total += row[2]
        print(f"| {'Total':<10} | | {total/1e9:>7.2f} |")
    except Exception as e:
        print(f"  Sync table not available: {e}")
        # Fallback: check cuda_runtime sync from torch trace
        print(f"  (Use torch.profiler cuda_runtime analysis instead)")


def main():
    if len(sys.argv) < 3:
        print("Usage: python 04_nsys_memcpy_sync.py <nsys_sqlite_path> <time_ranges_json>")
        sys.exit(1)

    sqlite_path = sys.argv[1]
    ranges_path = sys.argv[2]

    with open(ranges_path) as f:
        ranges = json.load(f)

    conn = sqlite3.connect(sqlite_path)
    cursor = conn.cursor()

    analyze_memcpy(cursor, ranges['step2_start_ns'], ranges['step2_end_ns'])
    analyze_sync(cursor, ranges['step2_start_ns'], ranges['step2_end_ns'])

    conn.close()


if __name__ == '__main__':
    main()
