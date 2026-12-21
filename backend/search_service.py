"""Adaptive hybrid search (guide §1/§3): Exact -> BM25 -> kNN, fused with app-side RRF (§5).

Modes: auto (default adaptive) | keyword (BM25 only) | hybrid (BM25 ∥ kNN).
Filters are applied identically to every branch (guide §4) and are never relaxed.
"""

from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict

from elasticsearch import Elasticsearch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from export import get_client  # noqa: E402
from pipeline.embedder import E5Embedder  # noqa: E402

INDEX = os.getenv("SEMANTIC_INDEX", "rv_transactions_semantic_v1")
WINDOW = 50          # candidates per branch (guide §5: k enough for fusion, not whole collection)
KNN_K = 50
NUM_CANDIDATES = 150
RRF_CONSTANT = 60

# --- exact identifier detectors (deterministic routing first, guide §3) ---
OID_RE = re.compile(r"^[0-9a-f]{24}$", re.I)
PARTIAL_ID_RE = re.compile(r"^[0-9a-f]{8,23}$", re.I)   # fix (a): partial ID prefix lookup
PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
SERIAL_RE = re.compile(r"^[A-Za-z0-9]{1,12}/\d{4}$")
PINCODE_RE = re.compile(r"^\d{6}$")
DOC_NO_RE = re.compile(r"^\d{3,5}$|^\d{7,8}$")          # fix (a): serial/doc-no without year (6-digit = pincode, excluded)
STOPWORDS = {"the", "for", "in", "near", "with", "and", "are", "this", "that", "hai", "mein", "mujhe", "kya"}


def _token_coverage(q: str, source: dict) -> float:
    """Fraction of meaningful latin tokens present (or prefix-matching) in the top hit.

    Fix (b) quality gate: gibberish queries ('zzzzqq plot sale asdfgh') match only the
    generic words, so coverage stays <= 0.5. Non-latin-dominant queries skip the gate
    (Marathi/Hindi wording legitimately won't substring-match latin fields).
    """
    tokens = {t for t in re.findall(r"[a-z]{3,}", q.lower()) if t not in STOPWORDS}
    if not tokens:
        return 1.0
    nonlatin = sum(1 for c in q if ord(c) > 127)
    if nonlatin > len(q) / 3:
        return 1.0
    text = " ".join(str(source.get(k, "")) for k in (
        "search_text", "property_description", "buyer_name_text", "seller_name_text",
        "building_name", "village", "taluka", "district_name")).lower()
    matched = sum(1 for t in tokens if t in text or t[:4] in text)
    return matched / len(tokens)


NL_HINTS = {
    "in", "near", "for", "sale", "flat", "plot", "bhk", "under", "with", "house", "land",
    "aahe", "madhe", "mhanje", "ghar", "jaga", "kimmat", "lakh", "crore", "rs",
    "rahate", "ikri", "flat aahe", "2bhk", "3bhk", "1bhk", "commercial", "shop",
}


def detect_exact(q: str):
    """Return (field, value, kind) if the query is a known identifier, else None."""
    q = q.strip()
    if OID_RE.match(q):
        return ("id", q, "document_id")
    if PARTIAL_ID_RE.match(q) and not PAN_RE.match(q.upper()):
        return ("id", q.lower(), "partial_id")
    if PAN_RE.match(q.upper()):
        return ("buyer_pan", q.upper(), "pan_buyer")  # seller checked via should in query builder
    if SERIAL_RE.match(q):
        return ("serials", q, "serial")
    if PINCODE_RE.match(q):
        return ("pincode", q, "pincode")
    if DOC_NO_RE.match(q):
        return ("doc_no", q, "doc_no_no_year")
    return None


class QueryEmbedder:
    """Lazy singleton e5 query embedder with a bounded LRU cache (guide §8)."""

    def __init__(self, maxsize: int = 512):
        self._emb: E5Embedder | None = None
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._maxsize = maxsize
        self._lock = threading.Lock()

    def embed(self, text: str) -> list[float]:
        key = text.strip().lower()
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
            if self._emb is None:
                self._emb = E5Embedder()
            vec = self._emb.encode_query(text)
            self._cache[key] = vec
            while len(self._cache) > self._maxsize:
                self._cache.popitem(last=False)
            return vec

    @property
    def loaded(self) -> bool:
        return self._emb is not None


class SearchService:
    def __init__(self):
        self.client: Elasticsearch = get_client()
        self.embedder = QueryEmbedder()
        self._source_excludes = {"excludes": ["combined_vector"]}

    # -- filter clause shared by every branch -------------------------------
    @staticmethod
    def _filter_clause(filters: dict) -> list:
        clauses = []
        for field in ("property_type", "property_category", "district_name", "taluka", "village", "pincode", "year"):
            vals = filters.get(field)
            if vals:
                clauses.append({"terms": {field: vals if isinstance(vals, list) else [vals]}})
        rng = {}
        if filters.get("min_market_value") is not None:
            rng["gte"] = filters["min_market_value"]
        if filters.get("max_market_value") is not None:
            rng["lte"] = filters["max_market_value"]
        if rng:
            clauses.append({"range": {"market_value": rng}})
        return clauses

    # -- branches -------------------------------------------------------------
    def _lexical(self, q: str, filters: dict, facets: bool = False) -> dict:
        body: dict = {
            "size": WINDOW,
            "track_total_hits": False,
            "_source": self._source_excludes,
            "query": {
                "bool": {
                    "must": [{
                        "multi_match": {
                            "query": q,
                            "fields": [
                                "buyer_name_text^5", "seller_name_text^5",
                                "building_name^4", "property_description^3",
                                "search_text^2", "village^2", "taluka^2",
                                "buyer_addresses^1", "seller_addresses^1", "district_name^1",
                                "serials^3", "doc_no^3", "survey_no^2", "pincode^2",
                            ],
                            "type": "best_fields",
                            "fuzziness": "AUTO",
                        }
                    }],
                    **({"filter": self._filter_clause(filters)} if self._filter_clause(filters) else {}),
                }
            },
        }
        if facets:
            body["aggs"] = {
                f: {"terms": {"field": f, "size": 10}}
                for f in ("property_type", "property_category", "district_name")
            }
        return self.client.search(index=INDEX, body=body)

    def _knn(self, qvec: list[float], filters: dict) -> dict:
        knn = {"field": "combined_vector", "query_vector": qvec, "k": KNN_K, "num_candidates": NUM_CANDIDATES}
        clauses = self._filter_clause(filters)
        if clauses:
            knn["filter"] = {"bool": {"filter": clauses}}
        return self.client.search(
            index=INDEX,
            body={"size": WINDOW, "track_total_hits": False, "_source": self._source_excludes, "knn": knn},
        )

    def _exact(self, field: str, value: str, kind: str, filters: dict) -> dict:
        clauses = self._filter_clause(filters)
        if kind == "pan_buyer":
            term: dict = {"bool": {"should": [{"term": {"buyer_pan": value}}, {"term": {"seller_pan": value}}],
                                   "minimum_should_match": 1}}
        elif kind == "partial_id":
            term = {"wildcard": {"id": value + "*"}}
        else:
            term = {"term": {field: value}}
        query = {"bool": {"must": [term], **({"filter": clauses} if clauses else {})}}
        return self.client.search(
            index=INDEX,
            body={"size": WINDOW, "track_total_hits": False, "_source": self._source_excludes, "query": query},
        )

    # -- fusion (guide §5: RRF, never sum uncalibrated scores) ---------------
    @staticmethod
    def _fuse(lex_hits: list, knn_hits: list) -> list[dict]:
        merged: dict[str, dict] = {}
        for rank, hit in enumerate(lex_hits, start=1):
            e = merged.setdefault(hit["_id"], {"_id": hit["_id"], "_source": hit.get("_source", {}),
                                                "bm25_rank": None, "knn_rank": None, "knn_score": None, "rrf": 0.0})
            e["bm25_rank"] = rank
            e["rrf"] += 1.0 / (RRF_CONSTANT + rank)
        for rank, hit in enumerate(knn_hits, start=1):
            e = merged.setdefault(hit["_id"], {"_id": hit["_id"], "_source": hit.get("_source", {}),
                                                "bm25_rank": None, "knn_rank": None, "knn_score": None, "rrf": 0.0})
            e["knn_rank"] = rank
            e["knn_score"] = hit.get("_score")
            e["rrf"] += 1.0 / (RRF_CONSTANT + rank)
        return sorted(merged.values(), key=lambda e: (-e["rrf"], e["_id"]))

    # -- main entry -------------------------------------------------------------
    def search(self, q: str, mode: str = "auto", filters: dict | None = None,
               size: int = 10, offset: int = 0, facets: bool = False) -> dict:
        filters = filters or {}
        t_start = time.time()
        timings: dict = {}
        # Fix (b): single-character queries can only return junk -> reject before routing.
        if len(q.strip()) < 2:
            return {"query": q, "mode_requested": mode, "effective_route": "quality_gate:too_short",
                    "degraded": False, "partial": False, "took_ms": 0, "timings": {},
                    "total_in_window": 0, "offset": offset, "size": size, "hits": []}
        degraded = False
        route = None
        lex_hits, knn_hits, exact_hits = [], [], []
        exact_info = detect_exact(q)

        def run_lexical():
            t0 = time.time()
            r = self._lexical(q, filters, facets=facets)
            timings["bm25_ms"] = round((time.time() - t0) * 1000)
            return r

        def run_semantic():
            """Returns (hits, ok). ok=False marks degraded (guide §7)."""
            nonlocal degraded
            t0 = time.time()
            try:
                vec = self.embedder.embed(q)
                timings["embed_ms"] = round((time.time() - t0) * 1000)
                t1 = time.time()
                r = self._knn(vec, filters)
                timings["knn_ms"] = round((time.time() - t1) * 1000)
                return r["hits"]["hits"], True
            except Exception:
                degraded = True
                return [], False

        facet_data = None
        if mode == "keyword":
            route = "keyword"
            r = run_lexical()
            lex_hits = r["hits"]["hits"]
            facet_data = r.get("aggregations")
        elif mode == "hybrid":
            route = "hybrid"
            lex_hits = run_lexical()["hits"]["hits"]
            knn_hits, _ = run_semantic()
        else:  # auto — adaptive hybrid
            if exact_info:
                field, value, kind = exact_info
                route = f"exact:{kind}"
                t0 = time.time()
                exact_hits = self._exact(field, value, kind, filters)["hits"]["hits"]
                timings["exact_ms"] = round((time.time() - t0) * 1000)
                if not exact_hits:  # zero hits on an identifier: fall through to lexical, never broaden silently
                    route = "auto:lexical_fallback_after_exact_miss"
                    lex_hits = run_lexical()["hits"]["hits"]
            elif any(h in q.lower() for h in NL_HINTS) or re.search(r"[ऀ-ॿ]", q):  # + Devanagari (Marathi/Hindi) NL
                route = "auto:hybrid_nl"
                lex_hits = run_lexical()["hits"]["hits"]
                knn_hits, _ = run_semantic()
            else:
                r = run_lexical()
                lex_hits = r["hits"]["hits"]
                facet_data = r.get("aggregations")
                route = "auto:lexical"
                if len(lex_hits) < 3:  # weak lexical window -> bounded semantic fallback (guide §3)
                    extra, ok = run_semantic()
                    if ok and extra:
                        route = "auto:lexical+semantic_fallback"
                        knn_hits = extra

        if exact_hits:
            fused = [{"_id": h["_id"], "_source": h.get("_source", {}), "bm25_rank": None,
                      "knn_rank": None, "knn_score": None, "rrf": None} for h in exact_hits]
        elif knn_hits:
            fused = self._fuse(lex_hits, knn_hits)
        else:
            fused = [{"_id": h["_id"], "_source": h.get("_source", {}), "bm25_rank": i + 1,
                      "knn_rank": None, "knn_score": None, "rrf": None} for i, h in enumerate(lex_hits)]

        # Fix (b): Auto-mode quality gate — if the best hit barely covers the query's
        # meaningful tokens (and isn't a strong semantic match), return empty honestly
        # instead of junk hits. Forced keyword/hybrid modes are exempt (explicit user choice).
        if mode == "auto" and fused and route and not route.startswith("exact"):
            cov = max(_token_coverage(q, h["_source"]) for h in fused[:5])
            if cov <= 0.5:
                route = route + "+quality_gate:empty"
                fused = []

        page = fused[offset:offset + size]
        result = {
            "query": q,
            "mode_requested": mode,
            "effective_route": route,
            "degraded": degraded,
            "partial": False,
            "took_ms": round((time.time() - t_start) * 1000),
            "timings": timings,
            "total_in_window": len(fused),
            "offset": offset,
            "size": size,
            "hits": page,
        }
        if facets and facet_data:
            result["facets"] = {
                name: [{"key": b["key"], "count": b["doc_count"]} for b in agg.get("buckets", [])]
                for name, agg in facet_data.items()
            }
        return result

    def health(self) -> dict:
        try:
            ok = bool(self.client.ping())
        except Exception:
            ok = False
        count = None
        if ok:
            try:
                count = self.client.count(index=INDEX)["count"]
            except Exception:
                count = None
        return {"elasticsearch": ok, "index": INDEX, "doc_count": count,
                "embedder_loaded": self.embedder.loaded, "model": "intfloat/multilingual-e5-base (onnx int8, cpu)"}
