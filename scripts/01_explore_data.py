#!/usr/bin/env python3
"""
Step 1: 探索 profile 数据文件结构
输入：pyinstrument JSON, nsys JSON/sqlite, torch.profiler JSON
输出：各文件的结构摘要（键、事件数、字段等）
"""
import json
import sqlite3
import sys
import os

def explore_pyinstrument(path):
    """探索 pyinstrument JSON 结构"""
    print(f"\n{'='*60}")
    print(f"=== Pyinstrument: {path}")
    print(f"{'='*60}")
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        print(f"Type: dict, keys: {list(data.keys())}")
        for k, v in data.items():
            if isinstance(v, (str, int, float, bool)):
                print(f"  {k}: {v}")
            elif isinstance(v, list):
                print(f"  {k}: list len={len(v)}")
            elif isinstance(v, dict):
                print(f"  {k}: dict keys={list(v.keys())[:10]}")
        if 'root_frame' in data:
            rf = data['root_frame']
            print(f"\n  root_frame keys: {list(rf.keys())}")
            print(f"  root_frame.function: {rf.get('function','')}")
            print(f"  root_frame.time: {rf.get('time',0):.2f}s")
            print(f"  root_frame.children count: {len(rf.get('children',[]))}")
    print(f"  File size: {os.path.getsize(path)/1e6:.1f}MB")


def explore_nsys_json(path):
    """探索 nsys JSON (Chrome trace format) 结构"""
    print(f"\n{'='*60}")
    print(f"=== NSys JSON: {path}")
    print(f"{'='*60}")
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        print(f"Type: list, length: {len(data)}")
        if data:
            print(f"First event: {json.dumps(data[0], indent=2)[:500]}")
            cats = {}
            for e in data[:100000]:
                c = e.get('cat', 'N/A')
                cats[c] = cats.get(c, 0) + 1
            print(f"\nCategories (first 100K events): {dict(sorted(cats.items(), key=lambda x:-x[1]))}")
    elif isinstance(data, dict):
        print(f"Type: dict, keys: {list(data.keys())}")
        if 'traceEvents' in data:
            events = data['traceEvents']
            print(f"traceEvents count: {len(events)}")
    print(f"  File size: {os.path.getsize(path)/1e6:.1f}MB")


def explore_nsys_sqlite(path):
    """探索 nsys sqlite 数据库结构"""
    print(f"\n{'='*60}")
    print(f"=== NSys SQLite: {path}")
    print(f"{'='*60}")
    conn = sqlite3.connect(path)
    cursor = conn.cursor()

    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [r[0] for r in cursor.fetchall()]
    print(f"Tables ({len(tables)}): {tables}")

    key_tables = [t for t in tables if 'CUPTI' in t or 'NVTX' in t or 'STRING' in t.upper()]
    for t in key_tables:
        try:
            cursor.execute(f"SELECT COUNT(*) FROM [{t}]")
            cnt = cursor.fetchone()[0]
            cursor.execute(f"SELECT * FROM [{t}] LIMIT 1")
            cols = [d[0] for d in cursor.description]
            print(f"\n  {t}: {cnt} rows")
            print(f"    Columns: {cols}")
        except Exception as e:
            print(f"\n  {t}: ERROR {e}")

    conn.close()
    print(f"  File size: {os.path.getsize(path)/1e6:.1f}MB")


def explore_torch_trace(path):
    """探索 torch.profiler JSON 结构"""
    print(f"\n{'='*60}")
    print(f"=== Torch Trace: {path}")
    print(f"{'='*60}")
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, dict):
        print(f"Type: dict, keys: {list(data.keys())}")
        if 'traceEvents' in data:
            events = data['traceEvents']
            print(f"traceEvents count: {len(events)}")
            cats = {}
            phs = {}
            for e in events:
                c = e.get('cat', 'N/A')
                cats[c] = cats.get(c, 0) + 1
                p = e.get('ph', 'N/A')
                phs[p] = phs.get(p, 0) + 1
            print(f"\nCategories: {dict(sorted(cats.items(), key=lambda x:-x[1]))}")
            print(f"Phase types: {dict(sorted(phs.items(), key=lambda x:-x[1]))}")
            # Sample first few X events
            x_events = [e for e in events if e.get('ph') == 'X'][:3]
            for e in x_events:
                print(f"  Sample: cat={e.get('cat')} name={e.get('name','')[:80]} "
                      f"ts={e.get('ts',0)} dur={e.get('dur',0)}")
    print(f"  File size: {os.path.getsize(path)/1e6:.1f}MB")


def main():
    if len(sys.argv) < 2:
        print("Usage: python 01_explore_data.py <profile_dir>")
        print("  profile_dir should contain trace_03/ and trace_04/ subdirectories")
        sys.exit(1)

    profile_dir = sys.argv[1]

    # Pyinstrument
    for p in [f"{profile_dir}/trace_03/profile/pyinstrument_trace.json",
              f"{profile_dir}/trace_04/profile/pyinstrument_trace.json"]:
        if os.path.exists(p):
            explore_pyinstrument(p)

    # NSys JSON
    for p in [f"{profile_dir}/trace_03/profile/trace_03_nsys.json"]:
        if os.path.exists(p):
            explore_nsys_json(p)

    # NSys SQLite
    for p in [f"{profile_dir}/trace_03/profile/trace_03_nsys.sqlite"]:
        if os.path.exists(p):
            explore_nsys_sqlite(p)

    # Torch trace
    for p in [f"{profile_dir}/trace_04/profile/torch_trace.json"]:
        if os.path.exists(p):
            explore_torch_trace(p)

    print("\n" + "="*60)
    print("Data exploration complete.")


if __name__ == '__main__':
    main()
