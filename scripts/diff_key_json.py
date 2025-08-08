#!/usr/bin/env python3
import json
import sys

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def compare_json(a, b, prefix=""):
    diffs = []
    if isinstance(a, dict) and isinstance(b, dict):
        all_keys = set(a.keys()) | set(b.keys())
        for key in sorted(all_keys):
            pa = prefix + key
            if key not in a:
                diffs.append(f"Key only in B: {pa} = {b[key]!r}")
            elif key not in b:
                diffs.append(f"Key only in A: {pa} = {a[key]!r}")
            else:
                diffs.extend(compare_json(a[key], b[key], pa + "."))
    elif a != b:
        diffs.append(f"Value differs at {prefix[:-1]}: {a!r} != {b!r}")
    return diffs

if __name__ == "__main__":
    if len(sys.argv) != 3:
        print(f"Usage: {sys.argv[0]} file1.json file2.json")
        sys.exit(1)

    a = load_json(sys.argv[1])
    b = load_json(sys.argv[2])

    diffs = compare_json(a, b)
    if diffs:
        print("\n".join(diffs))
    else:
        print("No differences found.")
