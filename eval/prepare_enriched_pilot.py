"""Export just the passage text and row number for Kaggle embedding."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile

from pipeline.index_pilot import iter_sample
from pipeline.search_document import embedding_row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("exports/rv_transactions.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("exports/vector_enriched_input.jsonl"))
    parser.add_argument("--limit", type=int, default=10_000)
    parser.add_argument("--stride", type=int, default=20)
    args = parser.parse_args()
    if args.limit < 1 or args.stride < 1:
        parser.error("Limit and stride must be positive")
    if args.output.exists():
        parser.error("Choose a new output path")
    digest = hashlib.sha256()
    seen = set()
    with NamedTemporaryFile(dir=args.output.parent, delete_on_close=False) as pending:
        for row_id, (doc_id, doc) in enumerate(iter_sample(args.source, args.stride, args.limit)):
            if doc_id in seen:
                raise ValueError("Duplicate transaction ID")
            seen.add(doc_id)
            payload = embedding_row(row_id, doc)
            pending.write(payload)
            digest.update(payload)
        if len(seen) != args.limit:
            raise ValueError(f"Expected {args.limit} unique records, got {len(seen)}")
        pending.flush()
        args.output.hardlink_to(pending.name)
    print(f"Exported {len(seen):,} passages to {args.output}")
    print(f"Input SHA-256 {digest.hexdigest()}")


if __name__ == "__main__":
    main()
