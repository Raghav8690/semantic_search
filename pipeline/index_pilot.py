"""Build the pilot semantic index from exports/rv_transactions.jsonl.

Pipeline: strided sample -> preprocess (Recipe A search_text) -> e5 embeddings
(int8 ONNX, CPU) -> bulk index into rv_transactions_semantic_v1.

Examples:
    python -m pipeline.index_pilot --limit 512            # smoke test
    python -m pipeline.index_pilot --limit 10000 --stride 20   # pilot (default)
    python -m pipeline.index_pilot --limit 200034 --stride 1 --index rv_transactions_semantic_v1  # full (later)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from elasticsearch import helpers  # noqa: E402

from export import get_client  # noqa: E402
from pipeline.embedder import E5Embedder  # noqa: E402
from pipeline.preprocess import build_semantic_doc  # noqa: E402

INDEX_BODY = {
    "settings": {
        "index": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"},
    },
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "combined_vector": {
                "type": "dense_vector", "dims": 768, "index": True, "similarity": "cosine",
                "index_options": {"type": "int8_hnsw", "m": 16, "ef_construction": 100},
            },
            "search_text": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 1024}}},
            "property_description": {"type": "text"},
            "buyer_name_text": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "seller_name_text": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "buyer_names": {"type": "keyword"},
            "seller_names": {"type": "keyword"},
            "buyer_addresses": {"type": "text"},
            "seller_addresses": {"type": "text"},
            "building_name": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "buyer_pan": {"type": "keyword"},
            "seller_pan": {"type": "keyword"},
            "property_type": {"type": "keyword"},
            "property_category": {"type": "keyword"},
            "district_name": {"type": "keyword"},
            "taluka": {"type": "keyword"},
            "village": {"type": "keyword"},
            "pincode": {"type": "keyword"},
            "survey_no": {"type": "keyword"},
            "serials": {"type": "keyword"},
            "doc_no": {"type": "keyword"},
            "year": {"type": "keyword"},
            "sro_code": {"type": "keyword"},
            "sro_name": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "id": {"type": "keyword"},
            "flat_no": {"type": "keyword"},
            "doc_date": {"type": "date", "format": "dd/MM/yyyy"},
            "market_value": {"type": "float"},
            "area_sq_feet": {"type": "float"},
        },
    },
}


def clean_doc(d: dict) -> dict:
    return {k: v for k, v in d.items() if v not in (None, "", [])}


def iter_sample(path: Path, stride: int, limit: int):
    selected = 0
    with path.open(encoding="utf-8") as fh:
        for i, line in enumerate(fh):
            if selected >= limit:
                break
            if i % stride != 0:
                continue
            hit = json.loads(line)
            yield hit["_id"], build_semantic_doc(hit["_source"])
            selected += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("exports/rv_transactions.jsonl"))
    ap.add_argument("--index", default="rv_transactions_semantic_v1")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=1000, help="Docs embedded+bulk-indexed per checkpoint chunk")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--recreate", action="store_true", help="Delete index if it exists")
    args = ap.parse_args()

    client = get_client()
    if client.indices.exists(index=args.index):
        if not args.recreate:
            sys.exit(f"Index {args.index} exists. Use --recreate to rebuild.")
        client.indices.delete(index=args.index)
        print(f"Deleted existing index {args.index}")
    client.indices.create(index=args.index, body=INDEX_BODY)
    print(f"Created index {args.index}")

    embedder = E5Embedder()
    print(f"Embedder ready ({args.batch_size}/batch, model={embedder.session.get_modelmeta().custom_metadata_map})")

    total = 0
    start = time.time()
    chunk_ids, chunk_docs = [], []

    def flush():
        nonlocal total
        if not chunk_docs:
            return
        vectors = embedder.encode_passages([d["search_text"] for d in chunk_docs], batch_size=args.batch_size)
        actions = (
            {"_index": args.index, "_id": doc_id, "_source": {**clean_doc(d), "combined_vector": vec.tolist()}}
            for doc_id, d, vec in zip(chunk_ids, chunk_docs, vectors)
        )
        ok, errors = helpers.bulk(client, actions, chunk_size=250, raise_on_error=False, stats_only=True)
        total += len(chunk_docs)
        elapsed = time.time() - start
        print(f"  indexed {total:,} docs ({ok:,} ok, {errors} errors) | {elapsed/60:.1f} min | "
              f"{total/elapsed:.2f} docs/s", flush=True)
        chunk_ids.clear(); chunk_docs.clear()

    for doc_id, doc in iter_sample(args.input, args.stride, args.limit):
        chunk_ids.append(doc_id); chunk_docs.append(doc)
        if len(chunk_docs) >= args.chunk:
            flush()
    flush()

    client.indices.put_settings(index=args.index, settings={"refresh_interval": "1s"})
    client.indices.refresh(index=args.index)
    count = client.count(index=args.index)["count"]
    print(f"DONE: {args.index} doc_count={count:,} in {(time.time()-start)/60:.1f} min")


if __name__ == "__main__":
    main()
