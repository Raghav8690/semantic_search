"""Compare keyword vs hybrid vs auto on the judged set (guide §11).

Metrics per query: expected-doc rank in top-10 (Recall@10 binary, MRR@10),
plus route used and latency for auto. Aggregated by query class.
"""

from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.search_service import SearchService  # noqa: E402


def rank_of(ids, expected):
    for i, doc_id in enumerate(ids, start=1):
        if doc_id in expected:
            return i
    return None


def main() -> None:
    queries = json.loads((Path(__file__).parent / "suites" / "queries.json").read_text(encoding="utf-8"))
    svc = SearchService()
    modes = ["keyword", "hybrid", "semantic", "auto"]
    agg = defaultdict(lambda: defaultdict(list))  # mode -> class -> recalls
    lat = defaultdict(list)

    print(f"{'class':<20} {'query':<48} {'mode':<8} {'rank@10':<8} route")
    print("-" * 110)
    for item in queries:
        for mode in modes:
            r = svc.search(item["query"], mode=mode, size=10)
            ids = [h["_id"] for h in r["hits"]]
            rank = rank_of(ids, set(item["expected_ids"])) if item["expected_ids"] else None
            hit = 1.0 if rank else 0.0
            agg[mode][item["class"]].append(hit)
            agg[mode]["ALL"].append(hit)
            if mode == "auto":
                lat[item["class"]].append(r["took_ms"])
            print(f"{item['class']:<20} {item['query'][:46]:<48} {mode:<8} {str(rank or '-'): <8} {r['effective_route']}")

    print("\n=== Recall@10 by mode ===")
    header = f"{'class':<20}" + "".join(f"{m:>10}" for m in modes)
    print(header)
    classes = sorted({c for m in modes for c in agg[m]})
    for cls in classes:
        row = f"{cls:<20}"
        for m in modes:
            vals = agg[m][cls]
            row += f"{(sum(vals)/len(vals) if vals else 0):>10.2f}"
        print(row)
    print("\n=== Auto latency (ms, mean) by class ===")
    for cls, vals in sorted(lat.items()):
        if vals:
            print(f"{cls:<20} {sum(vals)/len(vals):.0f} ms (n={len(vals)})")


if __name__ == "__main__":
    main()
