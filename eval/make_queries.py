"""Generate a judged query set from real docs in the pilot index (guide §11).

Each query knows 1+ truly relevant doc ids (the doc it was derived from),
covering: exact serial/id, buyer/seller names, building name, NL property,
NL category+village, and pincode lookups.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from backend.search_service import INDEX, SearchService  # noqa: E402

CATEGORY_PHRASE = {
    "URBAN_FLAT": "flat for sale",
    "PLOT_LAND": "plot of land for sale",
    "AGRI_LAND": "agricultural land",
    "ROW_HOUSE": "row house for sale",
    "CHAWL_ROOM": "room for sale",
}


def main() -> None:
    svc = SearchService()
    client = svc.client
    from elasticsearch import helpers

    docs = []
    for h in helpers.scan(client, query={"query": {"match_all": {}}}, index=INDEX, size=200,
                         _source_excludes=["combined_vector"]):
        docs.append((h["_id"], h["_source"]))
        if len(docs) >= 2000:  # ingestion order was strided across the source file, so this is diverse
            break

    used: set[str] = set()

    def first(pred):
        for doc_id, s in docs:
            if doc_id not in used and pred(s):
                used.add(doc_id)
                return doc_id, s
        return None, None

    queries = []

    def add(cls, q, doc_id, note=""):
        if q and doc_id:
            queries.append({"class": cls, "query": q, "expected_ids": [doc_id], "note": note})

    # exact serial / id
    doc_id, s = first(lambda s: s.get("serials"))
    add("exact_serial", s["serials"], doc_id)
    add("exact_id", s.get("id", ""), doc_id)

    # buyer / seller names (first + a middle name token for realism)
    doc_id, s = first(lambda s: s.get("buyer_names"))
    add("buyer_name", " ".join(s["buyer_names"][0].split()[:3]), doc_id)
    doc_id, s = first(lambda s: s.get("seller_names"))
    add("seller_name", " ".join(s["seller_names"][0].split()[:3]), doc_id)

    # building name
    doc_id, s = first(lambda s: len(s.get("building_name", "")) > 8)
    add("building_name", s["building_name"], doc_id)

    # natural-language property + village
    doc_id, s = first(lambda s: s.get("village") and s.get("property_category") in CATEGORY_PHRASE)
    if s:
        add("nl_property", f"{CATEGORY_PHRASE[s['property_category']]} in {s['village']} village", doc_id)
        add("nl_property_type", f"{s.get('property_type','')} property in {s['village']}", doc_id)

    # pincode filter-style lookup (expected doc has this pincode)
    doc_id, s = first(lambda s: s.get("pincode"))
    add("pincode", s["pincode"], doc_id)

    # name + village combined (hybrid territory)
    doc_id, s = first(lambda s: s.get("buyer_names") and s.get("village"))
    if s:
        add("name_plus_village", f"{' '.join(s['buyer_names'][0].split()[:2])} {s['village']}", doc_id)

    # no-match control
    queries.append({"class": "no_match", "query": "zzqqxxyy nonexistententity12345", "expected_ids": [], "note": "control"})

    out = Path(__file__).parent / "suites" / "queries.json"
    out.write_text(json.dumps(queries, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(queries)} judged queries -> {out}")
    for q in queries:
        print(f"  [{q['class']}] {q['query']!r} -> {q['expected_ids']}")


if __name__ == "__main__":
    main()
