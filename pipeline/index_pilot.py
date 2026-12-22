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
import hashlib
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from elasticsearch import helpers  # noqa: E402
import numpy as np

from export import get_client  # noqa: E402
from pipeline.embedder import E5Embedder  # noqa: E402
from pipeline.search_document import IDENTIFIER_LABELS, build_search_document, embedding_row  # noqa: E402

TEXT_WITH_EXACT = {
    "type": "text",
    "fields": {"exact": {"type": "keyword", "normalizer": "lookup", "ignore_above": 256}},
}
LOCATION = {
    "type": "keyword",
    "fields": {"text": {"type": "text"}},
}

INDEX_BODY = {
    "settings": {
        "index": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"},
        "analysis": {"normalizer": {"lookup": {"type": "custom", "filter": ["lowercase"]}}},
    },
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "combined_vector": {
                "type": "dense_vector", "dims": 768, "index": True, "similarity": "cosine",
                "index_options": {"type": "int8_hnsw", "m": 16, "ef_construction": 100},
            },
            "search_text": {"type": "text"},
            "property_description": {"type": "text"},
            "property_description_native": {"type": "text"},
            "buyer_name_text": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "seller_name_text": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "buyer_names": {"type": "keyword"},
            "seller_names": {"type": "keyword"},
            "buyer_addresses": {"type": "text"},
            "seller_addresses": {"type": "text"},
            "buyer_name_aliases": TEXT_WITH_EXACT,
            "seller_name_aliases": TEXT_WITH_EXACT,
            "building_name": {**TEXT_WITH_EXACT, "fields": {
                **TEXT_WITH_EXACT["fields"], "keyword": {"type": "keyword", "ignore_above": 256}
            }},
            "buyer_pan": {"type": "keyword"},
            "seller_pan": {"type": "keyword"},
            "property_type": {"type": "keyword"},
            "property_category": {"type": "keyword"},
            "district_name": LOCATION,
            "taluka": LOCATION,
            "village": LOCATION,
            **{f"{level}_aliases": TEXT_WITH_EXACT for level in ("district", "taluka", "village")},
            **{f"{level}_id": {"type": "integer"} for level in ("district", "taluka", "village")},
            "pincode": {"type": "keyword"},
            "survey_no": {"type": "keyword"},
            "serials": {"type": "keyword"},
            "doc_no": {"type": "keyword"},
            "year": {"type": "keyword"},
            "sro_code": {"type": "keyword"},
            "sro_name": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "id": {"type": "keyword"},
            "flat_no": {"type": "keyword"},
            **{field: {"type": "keyword", "ignore_above": 128} for field in IDENTIFIER_LABELS},
            "final_plot_numbers": {"type": "keyword", "ignore_above": 128},
            "building_wing": TEXT_WITH_EXACT,
            "bedrooms": {"type": "byte"},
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
            yield hit["_id"], build_search_document(hit["_source"])
            selected += 1


def load_embedding_bundle(bundle: Path, rows: list[tuple[str, dict]]) -> np.ndarray:
    digest = hashlib.sha256()
    for row_id, (_, doc) in enumerate(rows):
        digest.update(embedding_row(row_id, doc))
    with np.load(bundle, allow_pickle=False) as packed:
        meta = json.loads(packed["metadata_json"].item())
        if (meta.get("schema_version") != 1
            or meta.get("model") != "intfloat/multilingual-e5-base"
            or meta.get("input_sha256") != digest.hexdigest()
            or not np.array_equal(packed["row_ids"], np.arange(len(rows)))):
            raise ValueError("Embedding bundle does not match the sampled input and model")
        vectors = packed["vectors"]
    if (vectors.dtype != np.float32 or vectors.shape != (len(rows), 768)
        or not np.isfinite(vectors).all()
        or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4)):
        raise ValueError("Expected normalized float32 E5 vectors")
    return vectors


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("exports/rv_transactions.jsonl"))
    ap.add_argument("--index", required=True, help="Exact name of the destination index")
    ap.add_argument("--limit", type=int, default=10000)
    ap.add_argument("--stride", type=int, default=20)
    ap.add_argument("--chunk", type=int, default=1000, help="Docs embedded+bulk-indexed per checkpoint chunk")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--embeddings", type=Path, help="Use vectors returned by the enriched Kaggle notebook")
    ap.add_argument("--recreate", action="store_true", help="Delete index if it exists")
    args = ap.parse_args()
    if not re.fullmatch(r"rv_transactions_semantic_[a-z0-9_-]+|rv_vector_benchmark_[a-z0-9_-]+", args.index):
        ap.error("Use an exact semantic or benchmark index name")
    if min(args.limit, args.stride, args.chunk, args.batch_size) < 1:
        ap.error("Limit, stride, chunk and batch size must be positive")

    rows = iter_sample(args.input, args.stride, args.limit)
    vectors = None
    if args.embeddings:
        rows = list(rows)
        if len(rows) != args.limit or len({doc_id for doc_id, _ in rows}) != len(rows):
            ap.error("The export did not provide the requested number of unique records")
        vectors = load_embedding_bundle(args.embeddings, rows)
    embedder = E5Embedder() if vectors is None else None

    client = get_client()
    if client.indices.exists(index=args.index):
        if not args.recreate:
            sys.exit(f"Index {args.index} exists. Use --recreate to rebuild.")
        client.indices.delete(index=args.index)
        print(f"Deleted existing index {args.index}")
    client.indices.create(index=args.index, body=INDEX_BODY)
    print(f"Created index {args.index}")

    total = 0
    start = time.time()
    chunk_ids, chunk_docs = [], []

    def flush():
        nonlocal total
        if not chunk_docs:
            return
        batch = (vectors[total:total + len(chunk_docs)] if vectors is not None else
                 embedder.encode_passages([d["search_text"] for d in chunk_docs], batch_size=args.batch_size))
        actions = (
            {"_index": args.index, "_id": doc_id, "_source": {**clean_doc(d), "combined_vector": vec.tolist()}}
            for doc_id, d, vec in zip(chunk_ids, chunk_docs, batch, strict=True)
        )
        ok, errors = helpers.bulk(client, actions, chunk_size=250, raise_on_error=False, stats_only=True)
        if errors:
            raise RuntimeError(f"{errors} documents failed to index in {args.index}")
        total += len(chunk_docs)
        elapsed = time.time() - start
        print(f"  indexed {total:,} docs ({ok:,} ok, {errors} errors) | {elapsed/60:.1f} min | "
              f"{total/elapsed:.2f} docs/s", flush=True)
        chunk_ids.clear(); chunk_docs.clear()

    for doc_id, doc in rows:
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
