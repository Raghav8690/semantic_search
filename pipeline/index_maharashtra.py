"""Index preprocessed Maharashtra RERA docs + Kaggle vectors into a NEW index.

Reads exports/maharashtra_rera_data/maharashtra_rera_preprocessed.jsonl and
eval/artifacts/embeddings/maharashtra_vectors.npz (joined by _id), creates
maharashtra_rera_index (unique name, never touches the source index), bulk-loads.

Usage:
    python -m pipeline.index_maharashtra              # create + load (fails if exists)
    python -m pipeline.index_maharashtra --recreate   # drop + recreate (new index only)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402
from elasticsearch import helpers  # noqa: E402

from export import get_client  # noqa: E402

INDEX_BODY = {
    "settings": {"index": {"number_of_shards": 1, "number_of_replicas": 0, "refresh_interval": "-1"}},
    "mappings": {
        "dynamic": "strict",
        "properties": {
            "combined_vector": {
                "type": "dense_vector", "dims": 768, "index": True, "similarity": "cosine",
                "index_options": {"type": "int8_hnsw", "m": 16, "ef_construction": 100},
            },
            "search_text": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 2048}}},
            "project_name": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "advertised_building_names": {"type": "keyword"},
            "building_names": {"type": "keyword"},
            "building_statuses": {"type": "keyword"},
            "project_type": {"type": "keyword"},
            "project_status": {"type": "keyword"},
            "promoter_name": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "promoter_type": {"type": "keyword"},
            "partner_names": {"type": "keyword"},
            "professionals": {"type": "keyword"},
            "amenities": {"type": "keyword"},
            "unit_types": {"type": "keyword"},
            "project_address": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 1024}}},
            "village": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "street": {"type": "text"},
            "locality": {"type": "text", "fields": {"keyword": {"type": "keyword", "ignore_above": 256}}},
            "city": {"type": "keyword"},
            "district": {"type": "keyword"},
            "pincode": {"type": "keyword"},
            "project_reg_id": {"type": "keyword"},
            "project_id_num": {"type": "long"},
            "certificate_id": {"type": "keyword"},
            "land_area_sqmts": {"type": "float"},
            "estimated_project_cost": {"type": "float"},
            "project_cost": {"type": "float"},
            "total_units": {"type": "long"},
            "residential_units": {"type": "long"},
            "start_date": {"type": "date", "format": "yyyy-MM-dd", "ignore_malformed": True},
            "end_date": {"type": "date", "format": "yyyy-MM-dd", "ignore_malformed": True},
            "approved_date": {"type": "date", "format": "yyyy-MM-dd", "ignore_malformed": True},
            "geo_point": {"type": "geo_point"},
        },
    },
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, default=Path("exports/maharashtra_rera_data/maharashtra_rera_preprocessed.jsonl"))
    ap.add_argument("--vectors", type=Path, default=Path("eval/artifacts/embeddings/maharashtra_vectors.npz"))
    ap.add_argument("--index", default="maharashtra_rera_index")
    ap.add_argument("--recreate", action="store_true", help="Drop the TARGET index if it exists (never the source)")
    args = ap.parse_args()

    z = np.load(args.vectors, allow_pickle=False)
    ids, vectors = z["ids"].tolist(), z["vectors"]
    assert vectors.shape == (len(ids), 768), vectors.shape
    row_of = {doc_id: i for i, doc_id in enumerate(ids)}
    print(f"vectors: {vectors.shape} | ids unique={len(row_of)}")

    client = get_client()
    if client.indices.exists(index=args.index):
        if not args.recreate:
            sys.exit(f"Target index {args.index} already exists. Use --recreate to rebuild it.")
        client.indices.delete(index=args.index)
        print(f"Deleted existing target index {args.index}")
    client.indices.create(index=args.index, body=INDEX_BODY)
    print(f"Created target index {args.index}")

    def actions():
        n = 0
        with args.input.open(encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                doc_id = d.pop("_id")
                d["combined_vector"] = vectors[row_of[doc_id]].tolist()
                yield {"_index": args.index, "_id": doc_id, "_source": d}
                n += 1
                if n % 10000 == 0:
                    print(f"  queued {n:,} docs", flush=True)

    t0 = time.time()
    ok, errors = helpers.bulk(client, actions(), chunk_size=250, raise_on_error=False, stats_only=True)
    print(f"bulk done: ok={ok:,} errors={errors} in {(time.time()-t0)/60:.1f} min")

    client.indices.put_settings(index=args.index, settings={"refresh_interval": "1s"})
    client.indices.refresh(index=args.index)
    count = client.count(index=args.index)["count"]
    with_vec = client.count(index=args.index, query={"exists": {"field": "combined_vector"}})["count"]
    print(f"DONE: {args.index} doc_count={count:,} with_vector={with_vec:,}")


if __name__ == "__main__":
    main()
