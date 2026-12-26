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
from concurrent.futures import ThreadPoolExecutor

from elasticsearch import Elasticsearch

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from export import get_client  # noqa: E402
from pipeline.embedder import E5Embedder  # noqa: E402
from pipeline.preprocess_maharashtra import redact_document  # noqa: E402
from pipeline.search_document import normalized_identifier, normalized_text  # noqa: E402
from backend.query_intent import (  # noqa: E402
    FILLER, NEGATION, PLACE_ALIAS_FIELDS, PLACE_NAME_FIELDS, SQFT_PER_SQM, _within_edits, concepts,
    correct_property_spelling, evidence, explicit_identifier, extract_constraints,
    place_suffix, place_words, required_amenities, property_intent, semantic_query, words,
)

# Serving is restricted to these two reviewed indexes, including health/settings calls.
PROFILES = {
    "rv": "rv_vector_benchmark_dcad23b9c90c40769211934cf6314a20",
    "maharashtra": "mahrastra_rera_index_semantic_testing",
}
DEFAULT_SCOPE = next((profile for profile, index in PROFILES.items()
                      if index == os.getenv("SEMANTIC_INDEX")), "rv")
INDEX = PROFILES[DEFAULT_SCOPE]
WINDOW = 50
KNN_K = 50
NUM_CANDIDATES = 150
RRF_CONSTANT = 60
AUTO_RRF_CONSTANT = 10
SEARCH_TIMEOUT = "3s"
# Elasticsearch cosine score is (1 + cosine) / 2. Require independent token evidence.
SEMANTIC_EVIDENCE_SCORE = 0.90

OID_RE = re.compile(r"^[0-9a-f]{24}$", re.I)
PARTIAL_ID_RE = re.compile(r"^[0-9a-f]{8,23}$", re.I)
RERA_REG_RE = re.compile(r"(?:P[0-9]{11}|PR[0-9]{13})", re.I)
CERTIFICATE_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?:;[0-9]+(?:\.[0-9]+)*)?", re.I)
PAN_RE = re.compile(r"^[A-Z]{5}[0-9]{4}[A-Z]$")
SERIAL_RE = re.compile(r"^[A-Za-z0-9]{1,12}/[0-9]{4}$")
BARE_NUMBER = re.compile(r"[0-9]+(?:[./-][0-9]+)*")
PLACE_FIELDS = PLACE_ALIAS_FIELDS
EXACT_PLACE_FIELDS = (*(f"{field}.exact" for field in PLACE_FIELDS),
                      *PLACE_NAME_FIELDS)


def detect_exact(q: str):
    """Return the dedicated lookup for a confident identifier or a bare number."""
    q = normalized_text(q)
    if RERA_REG_RE.fullmatch(q):
        return ("project_reg_id", q, "rera_registration")
    if CERTIFICATE_RE.fullmatch(q):
        return ("certificate_id", q, "rera_certificate")
    if OID_RE.fullmatch(q):
        return ("id", q.lower(), "document_id")
    if PAN_RE.fullmatch(q.upper()):
        return ("buyer_pan", q.upper(), "pan_buyer")
    value = normalized_identifier(q)
    if SERIAL_RE.fullmatch(value):
        return ("serials", value, "serial")
    if BARE_NUMBER.fullmatch(value):
        return ("survey_numbers", value, "number")
    if PARTIAL_ID_RE.fullmatch(q):
        return ("id", q.lower(), "partial_id")
    return None


def exact_term(field: str, value: str, boost: int = 1) -> dict:
    return {"term": {field: {"value": value, "boost": boost, "case_insensitive": True}}}


class SearchUnavailable(RuntimeError):
    """Elasticsearch could not return a complete result within the search budget."""


class QueryEmbedder:
    """Lazy singleton e5 query embedder with a bounded LRU cache (guide §8)."""

    def __init__(self, maxsize: int = 512):
        self._emb: E5Embedder | None = None
        self._cache: OrderedDict[str, list[float]] = OrderedDict()
        self._maxsize = maxsize
        self._lock = threading.Lock()

    def embed(self, text: str) -> list[float]:
        key = text.strip()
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
        self.client: Elasticsearch = get_client().options(request_timeout=5, max_retries=0)
        self.embedder = QueryEmbedder()
        self._source_excludes = {"excludes": ["combined_vector"]}

    # -- filter clause shared by every branch -------------------------------
    @staticmethod
    def _filter_clause(filters: dict, index: str | None = None) -> list:
        clauses = []
        maha = index == PROFILES["maharashtra"]
        fields = {
            "property_type": "project_type" if maha else "property_type",
            "property_category": "property_category",
            "project_status": "project_status", "project_type": "project_type",
            "district_name": "district" if maha else "district_name",
            "taluka": "city" if maha else "taluka", "village": "village", "pincode": "pincode",
            "year": "year",
        }
        for key, field in fields.items():
            vals = filters.get(key)
            if vals:
                vals = vals if isinstance(vals, list) else [vals]
                if maha and key == "district_name":
                    clauses.append({"bool": {"should": [exact_term(field, val) for val in vals],
                                             "minimum_should_match": 1}})
                elif maha and key == "village":
                    clauses.append({"bool": {"should": [exact_term("village.keyword", val) for val in vals],
                                             "minimum_should_match": 1}})
                else:
                    clauses.append({"terms": {field: vals}})
        rng = {}
        if filters.get("min_market_value") is not None:
            rng["gte"] = filters["min_market_value"]
        if filters.get("max_market_value") is not None:
            rng["lte"] = filters["max_market_value"]
        if rng:
            clauses.append({"range": {"market_value": rng}})
        clauses.extend(filters.get("_query_constraints", []))
        return SearchService._adapt_constraints(clauses) if maha else clauses

    @staticmethod
    def _adapt_constraints(clauses: list) -> list:
        """Translate transaction field names into RERA cost, area and approval-date fields."""
        adapted = []
        for clause in clauses:
            if "market_value" in clause.get("range", {}):
                clause = {"range": {"estimated_project_cost": clause["range"]["market_value"]}}
            elif "area_sq_feet" in clause.get("range", {}):
                bounds = clause["range"]["area_sq_feet"]
                clause = {"range": {"land_area_sqmts": {op: value / SQFT_PER_SQM for op, value in bounds.items()}}}
            elif "year" in clause.get("term", {}) or "year" in clause.get("terms", {}):
                years = clause["terms"]["year"] if "terms" in clause else [clause["term"]["year"]]
                years = sorted({int(y) for y in years if re.fullmatch(r"(?:19|20)[0-9]{2}", str(y))})
                bands = []
                for year in years:
                    if bands and bands[-1][1] + 1 == year:
                        bands[-1][1] = year
                    else:
                        bands.append([year, year])
                ranges = [{"range": {"approved_date": {"gte": f"{lo}-01-01", "lte": f"{hi}-12-31"}}}
                          for lo, hi in bands]
                if len(ranges) == 1:
                    clause = ranges[0]
                elif ranges:
                    clause = {"bool": {"should": ranges, "minimum_should_match": 1}}
                else:
                    clause = {"match_none": {}}
            adapted.append(clause)
        return adapted

    # -- branches -------------------------------------------------------------
    def _search_index(self, body: dict, index: str | None = None) -> dict:
        target = index or INDEX
        if target not in PROFILES.values():
            raise ValueError("Search index is outside the allowed profiles")
        response = self.client.search(
            index=target,
            body={**body, "timeout": SEARCH_TIMEOUT},
            allow_partial_search_results=False,
        )
        if response.get("timed_out") or response.get("_shards", {}).get("failed"):
            raise SearchUnavailable("Elasticsearch timed out or returned incomplete results")
        return response

    def _lexical(self, q: str, filters: dict, facets: bool = False, *, fuzzy_place: str | None = None,
                 index: str | None = None) -> dict:
        matches = concepts(q)
        text_fields = ["property_description^3", "property_description_native^3",
                       "search_text", "district_aliases^2", "taluka_aliases^2", "village_aliases^2",
                       "village.text^2", "taluka.text^2", "district_name.text",
                       "village", "taluka", "district_name",
                       "buyer_name_aliases^5", "seller_name_aliases^5",
                       "buyer_name_text^5", "seller_name_text^5", "building_name^4",
                       "serials^3", "doc_no^3", "survey_no^2", "pincode^2",
                       # Maharashtra RERA index fields (absent fields simply don't match)
                       "project_name^5", "promoter_name^5", "building_names^3",
                       "district^2", "city^2", "amenities^2", "unit_types^2", "professionals^2"]
        phrase_fields = ["buyer_name_aliases^5", "seller_name_aliases^5", "buyer_name_text^4",
                         "seller_name_text^4", "building_name^4", "property_description^2",
                         "property_description_native^2", *PLACE_FIELDS,
                         "project_name^4", "promoter_name^4", "amenities^3", "search_text^2"]
        if index == PROFILES["maharashtra"]:
            text_fields = ["search_text", "project_name^5", "promoter_name^5", "building_names^3",
                           "district^2", "city^2", "village", "locality", "pincode",
                           "amenities^2", "unit_types^2", "professionals^2"]
            phrase_fields = ["project_name^4", "promoter_name^4", "search_text^2", "village", "locality"]
        should = [
            {"multi_match": {"query": q, "type": "best_fields", "fields": text_fields}},
            {"multi_match": {"query": q, "type": "phrase", "fields": phrase_fields, "boost": 2}},
        ]
        if fuzzy_place:
            should.append({"multi_match": {
                "query": fuzzy_place,
                "fields": [*PLACE_FIELDS, *PLACE_NAME_FIELDS, *(f"{field}.text" for field in PLACE_NAME_FIELDS)],
                "fuzziness": 1, "max_expansions": 20, "boost": 2,
            }})
        if not property_intent(q, matches):
            fuzzy_fields = ["buyer_name_text^3", "seller_name_text^3", "buyer_name_aliases^3",
                            "seller_name_aliases^3", "building_name^2", *PLACE_FIELDS]
            if index == PROFILES["maharashtra"]:
                fuzzy_fields = ["project_name^3", "promoter_name^3", "village", "locality"]
            should.append({"multi_match": {
                "query": q, "fields": fuzzy_fields, "fuzziness": "AUTO", "operator": "and",
            }})
            should.extend(exact_term(field, q, 12) for field in (
                "buyer_name_aliases.exact", "seller_name_aliases.exact", "buyer_names",
                "seller_names", "building_name.exact", "building_name.keyword", *EXACT_PLACE_FIELDS,
                # Maharashtra RERA exact fields (registration id, project/promoter names)
                "project_reg_id", "project_name.keyword", "promoter_name.keyword",
                "building_names", "amenities", "unit_types", "partner_names", "professionals",
            ))
        for label, aliases in matches.items():
            should.append({"dis_max": {"queries": [
                {"multi_match": {"query": alias, "type": "phrase",
                                 "fields": ["property_description^3", "property_description_native^3",
                                            "search_text"]}}
                for alias in dict.fromkeys((label, *aliases))
            ]}})
            if label.endswith(" BHK"):
                should.append({"term": {"bedrooms": {"value": int(label.split()[0]), "boost": 8}}})
        query = ({"should": should, "minimum_should_match": 1} if q else {})
        body = {
            "size": WINDOW,
            "track_total_hits": False,
            "_source": self._source_excludes,
            "query": {"bool": {**query, "filter": self._filter_clause(filters, index)}},
        }
        if facets:
            body["aggs"] = {
                f: {"terms": {"field": f, "size": 10}}
                for f in (("project_type", "project_status", "district") if index == PROFILES["maharashtra"]
                          else ("property_type", "property_category", "district_name"))
            }
        return self._search_index(body, index)

    def _knn(self, qvec: list[float], filters: dict, index: str | None = None) -> dict:
        knn = {"field": "combined_vector", "query_vector": qvec, "k": KNN_K, "num_candidates": NUM_CANDIDATES}
        clauses = self._filter_clause(filters, index)
        if clauses:
            knn["filter"] = {"bool": {"filter": clauses}}
        return self._search_index({
            "size": WINDOW, "track_total_hits": False, "_source": self._source_excludes, "knn": knn,
        }, index)

    def _exact(self, field: str, value: str, kind: str, filters: dict, index: str | None = None) -> dict:
        if index == PROFILES["maharashtra"] and kind == "number":
            terms = [exact_term("pincode", value)]
            if value.isascii() and value.isdigit() and len(value) <= 19 and int(value) < 2**63:
                terms.append({"term": {"project_id_num": {"value": int(value), "boost": 10}}})
        elif kind == "pan_buyer":
            terms = [exact_term("buyer_pan", value), exact_term("seller_pan", value)]
        elif kind == "partial_id":
            terms = [{"prefix": {"id": value}}]
        elif kind in ("serial", "number"):
            # A successful lookup should not depend on the user's guess at the number's type.
            fields = ("survey_numbers", "survey_no", "gat_numbers", "cts_numbers", "hissa_numbers",
                      "plot_numbers", "final_plot_numbers", "doc_no", "pincode")
            terms = [exact_term(name, value) for name in fields]
            if kind == "serial":
                terms.insert(0, exact_term("serials", value, 10))
            elif PARTIAL_ID_RE.fullmatch(value):
                terms.append({"prefix": {"id": {"value": value, "boost": 0.1}}})
        else:
            terms = [exact_term(field, value)]
        return self._lookup(terms, filters, index=index)

    def _lookup(self, terms: list[dict], filters: dict, location: str | None = None,
                index: str | None = None) -> dict:
        clauses = self._filter_clause(filters, index)
        if location:
            clauses.append({"bool": {"should": [
                *(exact_term(field, location) for field in EXACT_PLACE_FIELDS),
                {"multi_match": {"query": location, "type": "phrase", "fields": list(PLACE_FIELDS)}},
            ], "minimum_should_match": 1}})
        query = {"bool": {"should": terms, "minimum_should_match": 1, "filter": clauses}}
        return self._search_index({
            "size": WINDOW, "track_total_hits": False, "_source": self._source_excludes, "query": query,
        }, index)

    # -- fusion (guide §5: RRF, never sum uncalibrated scores) ---------------
    @staticmethod
    def _fuse(lex_hits: list, knn_hits: list, constant: int = RRF_CONSTANT) -> list[dict]:
        merged: dict[str, dict] = {}
        for rank, hit in enumerate(lex_hits, start=1):
            e = merged.setdefault(hit["_id"], {"_id": hit["_id"], "_source": hit.get("_source", {}),
                                                "bm25_rank": None, "knn_rank": None, "knn_score": None, "rrf": 0.0})
            e["bm25_rank"] = rank
            e["rrf"] += 1.0 / (constant + rank)
        for rank, hit in enumerate(knn_hits, start=1):
            e = merged.setdefault(hit["_id"], {"_id": hit["_id"], "_source": hit.get("_source", {}),
                                                "bm25_rank": None, "knn_rank": None, "knn_score": None, "rrf": 0.0})
            e["knn_rank"] = rank
            e["knn_score"] = hit.get("_score")
            e["rrf"] += 1.0 / (constant + rank)
        return sorted(merged.values(), key=lambda e: (-e["rrf"], e["_id"]))

    # -- per-index core (one profile) ------------------------------------------
    def _search_one(self, profile: str, q: str, mode: str = "auto", filters: dict | None = None,
                    facets: bool = False, defer_semantic_fallback: bool = False,
                    fallback_only: bool = False):
        """Run the full routing pipeline against ONE profile index.

        Returns (fused_hits, route, degraded, timings, facet_data, is_exact).
        """
        index_name = PROFILES[profile]
        filters = dict(filters or {})
        t_start = time.time()
        timings: dict = {}
        original_q = q
        q = normalized_text(q)
        constraints = []
        if mode in ("auto", "semantic"):
            # Constraints become filters on every branch (incl. pure-semantic kNN pre-filter);
            # the cleaned remaining text is what gets embedded/searched.
            q, constraints = extract_constraints(q)
            if mode == "semantic":
                constraints.extend(required_amenities(q))
            if constraints:
                filters["_query_constraints"] = constraints
        if profile == "maharashtra" and mode == "auto":
            # Generic type/status intent words -> filters on this index's vocabulary.
            toks = set(words(q))
            type_hits = [v for tok, v in (
                ("residential", "Residential / Group Housing"), ("commercial", "Commercial"),
                ("plotted", "Plotted"), ("mixed", "Mixed"),
            ) if tok in toks]
            if ("other" in toks or "others" in toks) and "Others" not in type_hits:
                type_hits.append("Others")
            if type_hits and "project_type" not in filters:
                filters["project_type"] = type_hits
            status_aliases = {
                "completed": "Completed", "active": "Active", "lapsed": "Lapsed", "revoked": "Revoked",
                "deregistered": "De-Registered", "de-registered": "De-Registered",
                "de registered": "De-Registered", "abeyance": "Under Abeyance As Per Order",
            }
            status_pattern = "|".join(re.escape(alias) for alias in status_aliases)
            negative = re.compile(rf"\b(?:not|except|excluding|without)\s+({status_pattern})(?!\w)", re.I)
            excluded = list(dict.fromkeys(status_aliases[m[1].lower()] for m in negative.finditer(q)))
            if excluded:
                constraints.append({"bool": {"must_not": [{"terms": {"project_status": excluded}}]}})
                filters["_query_constraints"] = constraints
                q = negative.sub(" ", q).strip()
            status_hits = list(dict.fromkeys(
                status_aliases[m[0].lower()] for m in re.finditer(rf"\b(?:{status_pattern})(?!\w)", q, re.I)
            ))
            if status_hits and "project_status" not in filters:
                filters["project_status"] = status_hits
            if constraints and not (set(words(q)) - FILLER):
                q = ""
        matches = concepts(q)
        is_property = property_intent(q, matches)
        short_number = bool(BARE_NUMBER.fullmatch(normalized_identifier(q)))
        if len(q) < 3 and not (constraints or (mode == "auto" and short_number)):
            return [], "quality_gate:too_short", False, {}, None, False
        degraded = False
        route = None
        lex_hits, knn_hits, exact_hits = [], [], []
        exact_info = detect_exact(q)
        typed_id = explicit_identifier(q)
        spelling = correct_property_spelling(q) if mode == "auto" and not (exact_info or typed_id) else q
        if is_property and spelling != q:
            q = spelling
            matches = concepts(q)
        fuzzy_place = place_suffix(q) if mode == "auto" and is_property else None

        def run_lexical(*, include_facets: bool = False):
            t0 = time.time()
            r = self._lexical(q, filters, facets=include_facets, fuzzy_place=fuzzy_place, index=index_name)
            timings["bm25_ms"] = timings.get("bm25_ms", 0) + round((time.time() - t0) * 1000)
            return r

        def run_semantic():
            """Returns (hits, ok). ok=False marks degraded (guide §7)."""
            nonlocal degraded
            t0 = time.time()
            try:
                vec = self.embedder.embed(semantic_query(q, matches) if mode == "auto" else q)
                timings["embed_ms"] = round((time.time() - t0) * 1000)
                t1 = time.time()
                r = self._knn(vec, filters, index=index_name)
                timings["knn_ms"] = round((time.time() - t1) * 1000)
                return r["hits"]["hits"], True
            except Exception:
                degraded = True
                return [], False

        facet_data = None
        if mode == "keyword":
            route = "keyword"
            r = run_lexical(include_facets=facets)
            lex_hits = r["hits"]["hits"]
            facet_data = r.get("aggregations")
        elif mode == "hybrid":
            route = "hybrid"
            lex_hits = run_lexical()["hits"]["hits"]
            knn_hits, _ = run_semantic()
        elif mode == "semantic":
            # Pure semantic: kNN only. Lexical runs solely as an explicit fallback
            # when there is nothing to embed (constraints consumed the query) or
            # the filtered kNN window comes back empty — never fused/preferred.
            route = "semantic"
            if q and not fallback_only:
                knn_hits, _ = run_semantic()
            if not knn_hits and not defer_semantic_fallback:
                route = "semantic+lexical_fallback"
                lex_hits = run_lexical()["hits"]["hits"]
        else:  # auto — adaptive hybrid
            if constraints and not q:
                route = "auto:structured_filters"
                r = run_lexical(include_facets=facets)
                lex_hits = r["hits"]["hits"]
                facet_data = r.get("aggregations")
            elif typed_id:
                fields, value, location = typed_id
                route = "exact:structured_identifier"
                t0 = time.time()
                exact_hits = self._lookup([exact_term(field, value) for field in fields],
                                          filters, location, index=index_name)["hits"]["hits"]
                timings["exact_ms"] = round((time.time() - t0) * 1000)
            elif exact_info:
                field, value, kind = exact_info
                route = f"exact:{kind}"
                t0 = time.time()
                exact_hits = self._exact(field, value, kind, filters, index=index_name)["hits"]["hits"]
                timings["exact_ms"] = round((time.time() - t0) * 1000)
                if not exact_hits and kind == "partial_id":
                    route = "auto:lexical_fallback_after_exact_miss"
                    lex_hits = run_lexical()["hits"]["hits"]
            elif is_property:
                route = "auto:hybrid_nl"
                lex_hits = run_lexical()["hits"]["hits"]
                knn_hits, _ = run_semantic()
            else:
                r = run_lexical(include_facets=facets)
                lex_hits = r["hits"]["hits"]
                facet_data = r.get("aggregations")
                route = "auto:lexical"
                if spelling != q and not any(
                    evidence(q, hit.get("_source", {}), matches)[0] for hit in lex_hits[:5]
                ):
                    q = spelling
                    matches = concepts(q)
                    is_property = True
                    fuzzy_place = place_suffix(q)
                    route = "auto:hybrid_nl"
                    lex_hits = run_lexical()["hits"]["hits"]
                    facet_data = None
                    knn_hits, _ = run_semantic()
                elif not any(evidence(q, hit.get("_source", {}), matches, fuzzy=True)[0] for hit in lex_hits[:5]):
                    extra, ok = run_semantic()
                    if ok and extra:
                        route = "auto:lexical+semantic_fallback"
                        knn_hits = extra

        if exact_hits:
            fused = [{"_id": h["_id"], "_source": h.get("_source", {}), "bm25_rank": None,
                      "knn_rank": None, "knn_score": None, "rrf": None} for h in exact_hits]
        elif knn_hits:
            fused = self._fuse(lex_hits, knn_hits, AUTO_RRF_CONSTANT if mode == "auto" else RRF_CONSTANT)
        else:
            fused = [{"_id": h["_id"], "_source": h.get("_source", {}), "bm25_rank": i + 1,
                      "knn_rank": None, "knn_score": None, "rrf": None} for i, h in enumerate(lex_hits)]

        # Queries that are all filler after constraint extraction (e.g. "all projects"
        # left over from "all projects except pune") carry their meaning in the filters;
        # token evidence has nothing to check, so the gate must not empty them.
        query_tokens = words(q) if mode == "auto" and q and fused and not exact_hits else []
        meaningful = set(query_tokens) - FILLER
        if meaningful:
            accepted = []
            negated = bool(NEGATION.intersection(query_tokens))
            places_by_hit = [set(place_words(hit["_source"])) for hit in fused]
            place_vocab = set().union(*places_by_hit)
            # A coincidental location token must not suppress exact names or addresses.
            # Implicit place words are useful only in property-intent searches.
            place_tokens = {token for token in meaningful & place_vocab - NEGATION
                            if is_property and token.isalpha() and len(token) >= 3}
            explicit_place = re.search(r"(?:in|at)\s+([a-z]{4,})[.,!?]?$", q, re.I) if is_property else None
            if explicit_place and fuzzy_place:
                place_tokens.add(fuzzy_place)
            for token, locative in zip(query_tokens, query_tokens[1:]):
                if locative in {"मध्ये", "मधील", "में"} and token.isascii() and token.isalpha():
                    place_tokens.add(token)
            if fuzzy_place in place_vocab:
                fuzzy_place = None
            elif fuzzy_place and any(_within_edits(fuzzy_place, word, 1) for word in place_vocab):
                place_tokens.add(fuzzy_place)
            missing_allowance = max(1, int(0.34 * len(meaningful)))
            nonlatin_dominant = sum(ord(char) > 127 for char in original_q) > len(original_q) / 2
            score_bar = 0.85 if nonlatin_dominant else SEMANTIC_EVIDENCE_SCORE
            for hit, places in zip(fused, places_by_hit):
                has_lexical = hit["bm25_rank"] is not None
                place_ok = all(t in places or (
                    t == fuzzy_place and has_lexical and any(_within_edits(t, word, 1) for word in places)
                ) for t in place_tokens)
                if not place_ok:
                    continue
                strong, specific, missing = evidence(
                    q, hit["_source"], matches, fuzzy=has_lexical and not is_property,
                    fuzzy_place=fuzzy_place if has_lexical else None,
                    query_tokens=query_tokens, candidate_places=places,
                )
                corroborated = (not negated and (hit["knn_score"] or 0) >= score_bar and (
                    nonlatin_dominant or (specific > 0 and missing <= missing_allowance)
                ))
                if strong or corroborated:
                    accepted.append(hit)
            if not accepted:
                route += "+quality_gate:empty"
            fused = accepted

        return fused, route, degraded, timings, facet_data, bool(exact_hits)

    # -- public entry: single-profile or cross-index (both) search -------------
    def search(self, q: str, mode: str = "auto", filters: dict | None = None,
               size: int = 10, offset: int = 0, facets: bool = False,
               index_scope: str | None = None) -> dict:
        t_start = time.time()
        index_scope = index_scope or DEFAULT_SCOPE
        if index_scope != "both" and index_scope not in PROFILES:
            raise ValueError("Unknown index scope")
        scopes = list(PROFILES) if index_scope == "both" else [index_scope]
        exact = detect_exact(q) if index_scope == "both" and mode == "auto" else None
        if exact and exact[2] in {"rera_registration", "rera_certificate"}:
            scopes = ["maharashtra"]
        if len(scopes) == 1:
            fused, route, degraded, timings, facet_data, _exact = self._search_one(
                scopes[0], q, mode=mode, filters=filters, facets=facets)
            facet_data = self._merge_facets([facet_data])
            for h in fused:
                h["source_index"] = scopes[0]
            merged = fused
        else:
            def search_profile(profile: str, *, fallback_only: bool = False):
                return (profile,) + self._search_one(
                    profile, q, mode=mode, filters=filters, facets=facets,
                    defer_semantic_fallback=mode == "semantic" and not fallback_only,
                    fallback_only=fallback_only,
                )

            with ThreadPoolExecutor(max_workers=2) as executor:
                parts = list(executor.map(search_profile, scopes))
                if mode == "semantic" and not any(part[1] for part in parts):
                    initial = parts
                    fallback = list(executor.map(lambda profile: search_profile(profile, fallback_only=True), scopes))
                    parts = [(new[0], new[1], new[2], old[3] or new[3], {**old[4], **new[4]}, new[5], new[6])
                             for old, new in zip(initial, fallback)]
            route = "both(" + ",".join(p[2] or "?" for p in parts) + ")"
            degraded = any(p[3] for p in parts)
            timings = {f"{p[0]}.{k}": v for p in parts for k, v in p[4].items()}
            facet_data = self._merge_facets([p[5] for p in parts])
            for p in parts:
                for h in p[1]:
                    h["source_index"] = p[0]
            exact_parts = [p for p in parts if p[6] and p[1]]
            if exact_parts:
                merged = [h for p in exact_parts for h in p[1]]
            else:
                constant = AUTO_RRF_CONSTANT if mode == "auto" else RRF_CONSTANT
                by_key: dict[tuple, dict] = {}
                for p in parts:
                    for rank, h in enumerate(p[1], start=1):
                        e = by_key.setdefault((p[0], h["_id"]), {**h, "cross_rrf": 0.0})
                        e["cross_rrf"] += 1.0 / (constant + rank)
                merged = sorted(by_key.values(),
                                key=lambda e: (-e["cross_rrf"], e["source_index"], e["_id"]))
                for h in merged:
                    h["rrf"] = h["cross_rrf"]

        page = merged[offset:offset + size]
        page = [{**hit, "_source": redact_document(hit["_source"])}
                if hit["source_index"] == "maharashtra" else hit for hit in page]
        result = {
            "query": q,
            "mode_requested": mode,
            "index_scope": index_scope,
            "effective_route": route,
            "degraded": degraded,
            "partial": False,
            "took_ms": round((time.time() - t_start) * 1000),
            "timings": timings,
            "total_in_window": len(merged),
            "offset": offset,
            "size": size,
            "hits": page,
        }
        if facets and facet_data:
            result["facets"] = facet_data
        return result

    @staticmethod
    def _merge_facets(facet_datas: list) -> dict | None:
        merged: dict[str, dict[str, int]] = {}
        for fd in facet_datas:
            if not fd:
                continue
            for name, agg in fd.items():
                bucket_map = merged.setdefault(name, {})
                for b in agg.get("buckets", []):
                    bucket_map[b["key"]] = bucket_map.get(b["key"], 0) + b["doc_count"]
        if not merged:
            return None
        return {
            name: [{"key": k, "count": c} for k, c in sorted(counts.items(), key=lambda kv: -kv[1])[:10]]
            for name, counts in merged.items()
        }

    # -- refresh_interval control (testing-prototype load management) -------
    def _refresh_of(self, index_name: str) -> dict:
        body = self.client.indices.get_settings(index=index_name)
        value = body[index_name]["settings"]["index"].get("refresh_interval", "1s")
        return {"index": index_name, "refresh_interval": value, "enabled": value not in ("-1", "-1s")}

    def get_refresh_interval(self) -> dict:
        indexes = {name: self._refresh_of(idx) for name, idx in PROFILES.items()}
        primary = indexes[DEFAULT_SCOPE]
        return {"index": primary["index"], "refresh_interval": primary["refresh_interval"],
                "enabled": all(v["enabled"] for v in indexes.values()), "indexes": indexes}

    def set_refresh_interval(self, enabled: bool) -> dict:
        for idx in PROFILES.values():
            self.client.indices.put_settings(
                index=idx, settings={"refresh_interval": "1s" if enabled else "-1"})
        return self.get_refresh_interval()

    def health(self) -> dict:
        ok = False
        counts: dict[str, int | None] = {}
        for name, idx in PROFILES.items():
            try:
                counts[name] = self.client.count(index=idx)["count"]
                ok = True
            except Exception:
                counts[name] = None
        primary = counts[DEFAULT_SCOPE]
        return {"elasticsearch": ok, "index": PROFILES[DEFAULT_SCOPE], "doc_count": primary,
                "indexes": {n: {"index": i, "doc_count": counts.get(n)} for n, i in PROFILES.items()},
                "embedder_loaded": self.embedder.loaded, "model": "intfloat/multilingual-e5-base (onnx int8, cpu)"}
