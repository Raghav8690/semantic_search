"""
Export Elasticsearch indices to JSON files for data understanding.

Optimized approach:
  * Point-in-Time (PIT) + `search_after` pagination — stable, deep-pagination-safe,
    and avoids the deprecated Scroll API. Sorted by `_shard_doc` (fastest sort in ES).
  * Streaming writes — documents are written batch-by-batch, never held fully in memory,
    so this works on indices with millions of docs.
  * Edits per index: one `.jsonl` file (one JSON document per line, with `_id`/`_index`
    preserved) + one `.mapping.json` file (mapping + settings + doc count).

Usage:
    # 1. Paste your Elasticsearch IP into .env (ELASTICSEARCH_HOST=...)
    # 2. List indices and their sizes/counts:
    python export.py --list-indices

    # 3. Export everything (all non-system indices -> exports/<index>.jsonl):
    python export.py

    # 4. Export one index, first 1000 docs only (quick peek at the data):
    python export.py --index transactions --limit 1000

    # 5. Export one index to a single JSON array file instead of NDJSON:
    python export.py --index transactions --format json --output exports/transactions.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

from dotenv import load_dotenv
from elasticsearch import Elasticsearch

load_dotenv()

DEFAULT_EXPORT_DIR = Path("exports")
PLACEHOLDER = "PASTE_YOUR_ELASTICSEARCH_IP"


# --------------------------------------------------------------------------- #
# Connection
# --------------------------------------------------------------------------- #
def normalize_host(raw: str) -> str:
    """Accept a bare IP/host with or without scheme/port, e.g. `10.0.0.5` -> `http://10.0.0.5:9200`."""
    raw = raw.strip()
    if "://" not in raw:
        raw = f"http://{raw}"
    # Strip any path (e.g. http://1.2.3.4:9200/rv_transactions/ pasted from a browser URL —
    # the index belongs in ELASTICSEARCH_INDEX, not in the host) and add the default port.
    scheme, _, rest = raw.partition("://")
    host_port = rest.split("/", 1)[0]
    if ":" not in host_port:
        host_port = f"{host_port}:9200"
    return f"{scheme}://{host_port}"


def get_client() -> Elasticsearch:
    raw_host = os.getenv("ELASTICSEARCH_HOST", "").strip()
    if not raw_host or PLACEHOLDER in raw_host:
        sys.exit(
            "ERROR: ELASTICSEARCH_HOST is not set in .env\n"
            "Open .env and set e.g.  ELASTICSEARCH_HOST=http://YOUR_IP:9200"
        )
    host = normalize_host(raw_host)

    kwargs: dict = {
        "hosts": [host],
        "request_timeout": 120,
        "retry_on_timeout": True,
        "max_retries": 3,
    }

    api_key = os.getenv("ELASTICSEARCH_API_KEY", "").strip()
    username = os.getenv("ELASTICSEARCH_USERNAME", "").strip()
    password = os.getenv("ELASTICSEARCH_PASSWORD", "").strip()
    if api_key:
        kwargs["api_key"] = api_key
    elif username:
        kwargs["basic_auth"] = (username, password)

    if host.startswith("https://"):
        kwargs["verify_certs"] = os.getenv("ELASTICSEARCH_VERIFY_CERTS", "false").lower() == "true"
        if not kwargs["verify_certs"]:
            import urllib3

            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

    client = Elasticsearch(**kwargs)
    if not client.ping():
        sys.exit(f"ERROR: could not connect to Elasticsearch at {host}\n"
                 "Check the IP/port in .env and that the cluster is reachable.")
    return client


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def safe_filename(index: str) -> str:
    return re.sub(r"[^\w.\-]", "_", index)


def list_indices(client: Elasticsearch, include_system: bool = False) -> list[str]:
    """Return real (non-data-stream/system) indices, optionally including system ones."""
    resp = client.cat.indices(index="*", format="json", expand_wildcards="open")
    # cat response is a list of dicts: {"index": ..., "docs.count": ..., "store.size": ...}
    names = [row["index"] for row in resp if row.get("index")]
    if not include_system:
        names = [n for n in names if not n.startswith(".")]
    return sorted(names)


def print_indices(client: Elasticsearch) -> None:
    resp = client.cat.indices(index="*", format="json", expand_wildcards="open", bytes="mb")
    if not resp:
        print("No indices found.")
        return
    print(f"{'INDEX':<45} {'DOCS':>12} {'SIZE (MB)':>12} {'HEALTH':<8} {'STATUS'}")
    print("-" * 95)
    for row in sorted(resp, key=lambda r: r.get("index", "")):
        print(f"{row.get('index',''):<45} {row.get('docs.count',''):>12} "
              f"{row.get('store.size',''):>12} {row.get('health',''):<8} {row.get('status','')}")


def save_mapping(client: Elasticsearch, index: str, output_dir: Path) -> Path:
    """Save mapping/settings/count next to the data file — essential for understanding fields."""
    def _body(resp):
        # elasticsearch-py responses are ObjectApiResponse; unwrap to plain dicts
        return getattr(resp, "body", resp)

    meta = {
        "index": index,
        "doc_count": client.count(index=index)["count"],
        "mapping": _body(client.indices.get_mapping(index=index)),
        "settings": _body(client.indices.get_settings(index=index)),
    }
    path = output_dir / f"{safe_filename(index)}.mapping.json"
    path.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# Export one index — PIT + search_after, streaming
# --------------------------------------------------------------------------- #
def export_index(
    client: Elasticsearch,
    index: str,
    output: Path,
    batch_size: int = 1000,
    limit: int | None = None,
    fmt: str = "ndjson",
    with_mapping: bool = True,
    output_dir: Path = DEFAULT_EXPORT_DIR,
) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)

    pit_id = None
    exported = 0
    search_after = None
    first = True

    try:
        pit = client.open_point_in_time(index=index, keep_alive="5m")
        pit_id = pit["id"]

        # ensure_ascii=True (below): source text may contain lone surrogates from
        # scraping, which crash a raw utf-8 write with ensure_ascii=False.
        with output.open("w", encoding="utf-8", buffering=1024 * 1024) as fh:
            if fmt == "json":
                fh.write("[\n")

            while True:
                page_size = batch_size if limit is None else min(batch_size, limit - exported)
                if page_size <= 0:
                    break

                body: dict = {
                    "size": page_size,
                    "query": {"match_all": {}},
                    "pit": {"id": pit_id, "keep_alive": "5m"},
                    "sort": [{"_shard_doc": "asc"}],
                    "track_total_hits": False,
                }
                if search_after is not None:
                    body["search_after"] = search_after

                hits = client.search(**body)["hits"]["hits"]
                if not hits:
                    break

                for hit in hits:
                    doc = {"_index": hit["_index"], "_id": hit["_id"], "_source": hit.get("_source", {})}
                    if fmt == "ndjson":
                        fh.write(json.dumps(doc, ensure_ascii=True, default=str) + "\n")
                    else:  # json array, streamed
                        fh.write(("" if first else ",\n") + json.dumps(doc, ensure_ascii=True, default=str))
                        first = False

                exported += len(hits)
                search_after = hits[-1]["sort"]
                print(f"  {index}: exported {exported:,} docs...", end="\r")
                if limit is not None and exported >= limit:
                    break

            if fmt == "json":
                fh.write("\n]\n" if exported else "]\n")
    finally:
        if pit_id:
            try:
                client.close_point_in_time(id=pit_id)
            except Exception:
                pass

    print(f"\nDone: {index} -> {output} ({exported:,} docs)")

    if with_mapping:
        try:
            meta_path = save_mapping(client, index, output_dir)
            print(f"      mapping/settings -> {meta_path}")
        except Exception as exc:  # mapping is a bonus; never fail the export over it
            print(f"      (warning: could not save mapping for {index}: {exc})")

    return exported


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    parser = argparse.ArgumentParser(description="Export Elasticsearch indices to JSON files.")
    parser.add_argument("--index", nargs="*", help="Index name(s) to export. Default: all non-system indices "
                                                    "(or ELASTICSEARCH_INDEX from .env if set).")
    parser.add_argument("--list-indices", action="store_true", help="List indices with doc counts/sizes and exit.")
    parser.add_argument("--include-system", action="store_true", help="Include system indices (those starting with '.').")
    parser.add_argument("--output", type=Path, help="Output file (single-index export only).")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_EXPORT_DIR, help="Output directory (default: exports/)")
    parser.add_argument("--batch-size", type=int, default=1000, help="Docs fetched per request (default: 1000).")
    parser.add_argument("--limit", type=int, help="Max docs per index (e.g. --limit 1000 for a quick sample).")
    parser.add_argument("--format", choices=("ndjson", "json"), default="ndjson",
                        help="ndjson = one JSON doc per line (recommended, streaming). "
                             "json = single JSON array (single-index only recommended).")
    parser.add_argument("--no-mapping", action="store_true", help="Skip saving .mapping.json files.")
    args = parser.parse_args()

    client = get_client()

    if args.list_indices:
        print_indices(client)
        return

    indices = args.index or ([os.getenv("ELASTICSEARCH_INDEX", "").strip()] if os.getenv("ELASTICSEARCH_INDEX", "").strip() else None)
    if not indices:
        indices = list_indices(client, include_system=args.include_system)
        if not indices:
            print("No indices found to export.")
            return
        print(f"No --index given: exporting all {len(indices)} index/indices: {', '.join(indices)}\n")

    if args.output and len(indices) > 1:
        sys.exit("ERROR: --output can only be used with a single --index. Use --output-dir instead.")

    ext = "jsonl" if args.format == "ndjson" else "json"
    for index in indices:
        output = args.output or (args.output_dir / f"{safe_filename(index)}.{ext}")
        export_index(
            client=client,
            index=index,
            output=output,
            batch_size=args.batch_size,
            limit=args.limit,
            fmt=args.format,
            with_mapping=not args.no_mapping,
            output_dir=args.output_dir,
        )
    client.close()


if __name__ == "__main__":
    main()
