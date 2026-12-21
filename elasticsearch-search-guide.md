# Elasticsearch: adaptive search and overload protection

A domain-independent implementation guide for large collections, multiple indices and distributed clusters. The goal is to return relevant results within a latency budget while keeping work bounded during traffic spikes, slow inference and node failures.

**Default design:** Auto mode with deterministic routing, lexical retrieval first for uncertain queries, and parallel hybrid retrieval when meaning matters. Put admission control before expensive work. A router reduces average cost; capacity limits protect the server when every request takes the expensive path.

## 1. Choose the retrieval strategy

| Strategy | When it helps | Main limitation |
|---|---|---|
| Exact or phrase | Explicit identifiers, literal values or quoted text | A phrase matches analyzed positions, not necessarily a whole field |
| Lexical (BM25) | Distinctive terms and low-latency retrieval | Can miss different wording |
| Semantic only | Meaning-based similarity | May miss exact terms or return weak neighbors |
| Manual toggle | Expert control and diagnostics | Requires the user to know when meaning matters |
| Always hybrid | Both retrieval signals routinely improve relevance | Pays for both branches even when one adds little |
| Lexical then semantic fallback | Lexical results usually suffice | Sequential work increases tail latency |
| Adaptive hybrid | Mixed workloads | Routing errors can suppress useful semantic results |

Expose **Auto** by default, **Keyword** to disable inference, and optionally **Hybrid** to request both branches. Explicit constraints always apply. Manual modes never bypass quotas. If forced hybrid cannot run, disclose degradation or return an explicit unavailable response according to the API contract. Keep autocomplete lexical and separate from submitted searches.

## 2. Establish the baseline before changing retrieval

Record the Elasticsearch version, license, deployment type, node roles, heap, available filesystem cache, storage latency, vector representation, segment counts, shard placement, peak concurrency and indexing rate. Count indexed vectors, not just source records: splitting content may multiply the working set.

Trace the full request: gateway queue, authorization, routing, cache, inference queue, embedding generation, network, Elasticsearch retrieval, fetch, fusion, serialization and client latency. Elasticsearch `took` alone does not capture the entire path. Compare cold and warm runs at representative concurrency, with ingestion enabled. Inspect the slowest shards, not just averages.

Define measurable release gates: end-to-end p95 and p99, sustainable throughput, maximum rejection and degradation rates, ranking quality by query class, freshness and recovery time after overload. Set these from product needs and measured capacity, not document count.

## 3. Request lifecycle

```text
Validate size and syntax -> authenticate -> authorize scope -> rate limit
  -> establish absolute deadline -> normalize -> authorized cache lookup
  -> route -> acquire bounded execution permits -> retrieve -> fuse if needed
  -> enforce response limits -> cache eligible results -> release permits
```

| Route | Decision | Execution |
|---|---|---|
| Exact | Known typed field or explicit exact syntax | Term query on a compatible field; no silent broadening |
| Phrase | Explicit phrase syntax | Match phrase with controlled slop; preserve constraints |
| Keyword | User requested lexical only | BM25 without inference |
| Hybrid | High confidence that meaning and wording both matter | Run lexical and semantic branches concurrently when admitted |
| Lexical first | Uncertain intent | Inspect results; add semantic branch only if useful and affordable |

Use deterministic rules first. Parse supported operators and typed constraints before analyzing free text. Preserve significant punctuation, case and language where relevant. Do not infer intent solely from query length. Avoid a remote LLM call on the critical path. Train a small classifier only after collecting representative labels and confirming a net benefit.

### Quality gate

Use exact-field matches, analyzed term coverage, phrase evidence, concentration of relevant hits and historical reformulation signals. Zero lexical hits can justify fallback for free text, but not for strict exact requests. Few hits can be correct under narrow filters. Never relax mandatory constraints to fill a page. Do not treat a global BM25 score or a nearest-neighbor rank as a probability of relevance.

Calibrate by query class and language. Sample a small, separately budgeted fraction of lexical-only traffic against hybrid retrieval to detect missed results. Disable shadow work first under load. Clicks are position-biased; validate against human judgments.

### Execution pseudocode

```text
search(request, deadline):
    context = validate_and_authorize(request)
    enforce_rate_and_cost_limits(context)
    key = scoped_cache_key(context)
    if fresh_complete_hit(key): return cached_response(key)
    with bounded_request_slot(deadline):
        route = choose_route(context)
        if route is strict or keyword:
            result = lexical(context, route, deadline)
        else if route is hybrid:
            result = parallel_retrieve_with_independent_limits(context, deadline)
        else:
            result = lexical(context, ranked_window, deadline)
            if weak(result) and enough_time_left(deadline) and semantic_permit_available():
                extra = try_semantic_with_deadline(context, deadline)
                if extra.complete: result = fuse(result, extra)
                else: mark_degraded(result)
        verify_status_and_scope(result)
        cache_only_if_complete_and_eligible(key, result)
        return bounded_response(result)
```

This is design pseudocode, not executable API syntax. Every branch must acquire its own resource permits atomically, release them on failure or cancellation, and propagate the remaining deadline. Reuse the lexical window for fallback instead of repeating the query. Avoid holding an Elasticsearch connection while waiting for an embedding.

## 4. Query optimization and hard limits

Build an allowlisted query builder rather than forwarding unrestricted client DSL. Apply the same authorization, mandatory filters and index scope to both branches, any reranker, cached results and subsequent fetches.

| Area | Implementation |
|---|---|
| Mapping | Use `keyword` for exact values, `text` for analyzed retrieval and typed fields for ranges. Use multi-fields only when needed. Control dynamic mappings and field growth. |
| Filter context | Put non-scoring conditions in `bool.filter` or `must_not`. Use kNN pre-filters for mandatory constraints. Top-level `post_filter` is not a substitute for access control. |
| Lexical relevance | Search an explicit field list. Tune boosts, analyzers, synonyms and `minimum_should_match`. With a filter or must clause, optional `should` clauses may match nothing unless a minimum is set. |
| Expansion | Bound query bytes, tokens, clauses, term lists, fuzzy expansions, prefix lengths, synonym combinations and regex complexity. Reject leading wildcards and unrestricted query strings on interactive endpoints. |
| Expensive computation | Avoid broad scripts, runtime calculations, nested joins and per-hit explanations. Precompute stable values at ingestion. Keep profiling off normal traffic. |
| Fetch | Bound `size`, response bytes, highlighted fields and fragments. Exclude vector arrays and unused content. Prefer doc values for suitable scalar fields; source filtering may still parse the full source. |
| Hit counts | Use `track_total_hits: false` or a bounded threshold when exact counts are unnecessary. Preserve the distinction between unknown, lower-bound and exact totals. |
| Sorting | Use mapped sortable fields with doc values, not text fielddata. Use a stable tie-breaker. Benchmark index sorting only for recurring compatible sort patterns; it adds write cost. |
| Aggregations | Bound bucket counts, nesting, cardinality precision and date ranges. Use composite pagination for exhaustive bucket traversal. Separate heavy analytics from interactive retrieval. |
| Pagination | Cap shallow `from + size`. Use `search_after` with a short-lived PIT for supported stable sorts; close PITs promptly. For fused rankings without compatible cursors, cache a bounded ranked ID window and expire it. |
| Autocomplete | Debounce, require a minimum useful prefix, cancel stale requests and use completion or indexed prefix fields. Limit suggestions. Avoid semantic requests per keystroke. |
| Batch requests | Cap operations and total bytes per batch, including `_msearch`. Limit concurrent subsearches and per-node shard requests. A single HTTP request can hide substantial work. |

Do not raise result-window, clause, bucket or shard limits simply to accept expensive requests. Consider `search.allow_expensive_queries` only after testing compatibility with every required query type. `terminate_after` can change ranking and completeness; it is not a general latency control.

## 5. Semantic retrieval and ranking

### Embedding pipeline

- Generate document embeddings asynchronously on insertion or meaningful content changes. Deduplicate by normalized content hash plus model and preprocessing version. Skip unchanged records.
- Match query and document encoders, instructions, dimensions, normalization and similarity metric. Reject invalid vectors. Version incompatible vector spaces separately and migrate behind an alias.
- Limit input tokens, chunks per record, overlap and total indexed vectors. Evaluate chunk recall and collapse duplicate parent records before final ranking when appropriate.
- Keep models warm. Isolate online inference from ingestion and backfills. Use bounded micro-batches only when queue delay fits the deadline. Limit model workers, CPU threads, accelerator memory and outbound connections.
- Benchmark smaller models against judged relevance. Do not truncate vectors arbitrarily. For sparse semantic retrieval, tune token expansion and pruning rather than applying dense HNSW settings.

### Dense retrieval

Use indexed approximate kNN for broad searches. Avoid unrestricted vector `script_score` scans. Exact scoring can be appropriate for a tightly filtered candidate set or offline recall evaluation. Rescoring lexical candidates alone cannot recover documents missing from that set.

| Control | Trade-off and tuning method |
|---|---|
| `size` | Return only the visible page plus any explicitly needed lookahead. |
| `k` | Retrieve enough neighbors for fusion and deduplication, not the entire collection. |
| `num_candidates` | Per-shard ANN candidate budget. Increase gradually until recall gains flatten. This is not a bound on graph comparisons. |
| Similarity threshold | Calibrate with labeled data and the configured metric. Distinguish raw similarity from transformed `_score`. |
| HNSW construction | Higher graph connectivity or construction effort may improve recall at the cost of memory, indexing and merges. Change only after testing rebuild costs. |
| Quantization | Compare supported representations against full precision. Measure memory, disk, recall and rescoring cost. Original vectors may remain on disk. |
| Pre-filter selectivity | Benchmark broad, moderate and restrictive filters. Restrictive filters can increase graph traversal or cause an exact scan over eligible records. |

For an initial experiment with 10 displayed hits, compare `k` of 20 and 50 with `num_candidates` of 100 and 200, holding other settings constant. These are test values, not production limits. Verify valid combinations for your API version.

Raw float32 bytes = vector count × dimensions × 4. Budget separately for graphs, segments, retained originals, metadata, replicas, merge headroom and the operating system. Keep the hot vector index and graph working set in filesystem cache where practical. Adding JVM heap at the expense of that cache can worsen latency.

### Fusion and reranking

Start with reciprocal rank fusion (RRF): `score(d) = sum(1 / (rank_constant + rank_i(d)))` over lists containing the document, with ranks starting at one. Use a stable identity across indices, deduplicate and break ties deterministically. Do not sum uncalibrated lexical and vector scores.

Use native RRF when supported and licensed, or bounded application-side fusion for fallback reuse. Start with a small rank window, ensure it covers the requested page, and test changes in window size and rank constant. Weighted score fusion requires calibration. Add a cross-encoder only to a small top window when measured relevance gains justify latency. Skip optional reranking under pressure.

## 6. Multiple indices, shards and nodes

1. **Minimize fan-out safely.** Resolve trusted aliases or explicit scopes instead of wildcard searches. Skip an index only when its exclusion is reliable. Ensure field types, analyzers and vector spaces are compatible across selected indices.
2. **Route consistently.** Custom routing can reduce shard work when the same key is used at write and read time. Test skew and hot keys. Routing is not authorization. Avoid accidental partial results when the key is missing.
3. **Size shards empirically.** Too many small shards increase coordination and segment overhead; very large shards complicate recovery and tail latency. Benchmark representative shard sizes, node loss and relocation before changing primary counts.
4. **Bound distributed work.** Approximate aggregate candidate budget as targeted shard groups × candidates per shard per vector branch. Multiply by concurrent requests for a pressure estimate, not a CPU or memory prediction. Tune `max_concurrent_shard_requests` and, where supported, `batched_reduce_size` for broad searches.
5. **Use replicas deliberately.** Replicas improve availability and may improve throughput when distributed across spare capacity. They do not normally make one search query every copy. Account for storage, indexing and cache costs. Preserve adaptive replica selection unless measurements justify a change.
6. **Avoid hot nodes.** Monitor shard distribution, routing skew, search queues, coordinating-node heap and network traffic. Separate inference, ingestion or analytics when contention is measurable. Keep hot searchable data on an appropriate storage tier.
7. **Plan for failure.** Spread copies across failure domains. Test whether remaining nodes can sustain critical traffic after losing a node. Leave room for shard recovery and relocation. Avoid placing client search traffic on dedicated master nodes.

## 7. Prevent overload and cascading failures

### Admission control

Use layered limits at the gateway, application, inference service and Elasticsearch client. Enforce per-principal and global budgets. Account for all application replicas: a local concurrency limit multiplied by worker and instance count may exceed cluster capacity. Use a shared limiter or allocate explicit per-instance shares.

| Resource | Bound | When full |
|---|---|---|
| Incoming traffic | Token bucket with sustained rate and burst ceiling | Return 429 with appropriate retry guidance |
| In-flight requests | Global and per-tenant slots with bounded wait | Reject early rather than accumulating work |
| Semantic requests | Separate weighted permits for inference and vector search | Use authorized lexical results in Auto or report unavailability |
| Expensive queries | Cost based on fan-out, candidate count, expansions and aggregations | Reject or require narrower scope |
| Connections | Reusable bounded pools, acquisition deadline, keep-alive | Fail quickly; avoid opening unlimited connections |
| Queues | Maximum depth, age and bytes | Drop expired work before execution |
| Background work | Separate low-priority permits for indexing, exports and backfills | Pause or throttle before interactive traffic suffers |

Estimate average in-flight work with `arrival rate × mean service time in seconds` for each stage. This is a planning estimate, not a safe concurrency limit. Increase load in steps until latency or queues rise sharply; choose limits below that point and repeat with reduced node capacity. Reserve headroom for bursts. Test a workload containing only expensive requests.

### Deadlines, cancellation and retries

- Establish one absolute request deadline. Allocate remaining time across queueing, inference, retrieval, fusion and response delivery. Never grant a full new timeout to each fallback or retry.
- Set connection, pool acquisition, inference, Elasticsearch search and client transport timeouts. Keep inner deadlines shorter than the caller deadline. Elasticsearch search timeout alone is not a hard end-to-end guarantee.
- Propagate disconnects and cancellation to downstream tasks where supported. Verify actual work stops; abandoning a caller does not necessarily cancel cluster work. Keep resource accounting accurate until work ends.
- Inspect `timed_out`, `_shards.failed` and branch status even on HTTP success. For strict completeness use `allow_partial_search_results=false` where supported and validate the response. Never silently present incomplete results as complete or cache them as normal hits.
- Retry only safe transient operations within the deadline and a shared retry budget. Prefer no immediate interactive retry under saturation. Honor `Retry-After`, apply exponential backoff with jitter and avoid retries at multiple layers. Never retry invalid requests unchanged.

### Circuit breakers and load shedding

Use an application circuit breaker around each fragile dependency. Open on sustained errors or latency, allow a small number of recovery probes, and restore traffic gradually. Elasticsearch memory circuit breakers are a separate safeguard; they do not track every allocation or guarantee against out-of-memory failures. Investigate trips rather than increasing limits blindly.

| State | Signals | Action |
|---|---|---|
| Normal | Stable queues and latency | Full adaptive retrieval |
| Elevated | Queue delay rising or inference nearing saturation | Stop shadow traffic, optional reranking and background work; apply tested smaller windows |
| Severe | Sustained rejections, timeouts or memory pressure | Disable optional semantic calls, serve eligible cached or lexical results, restrict expensive endpoints |
| Critical | Core retrieval cannot meet deadlines or cluster is unstable | Shed excess traffic with 429 or 503; reserve capacity for health and recovery |
| Recovery | Sustained healthy metrics and successful probes | Restore functionality in stages; avoid simultaneous retries and cache warming |

Set separate entry and recovery thresholds with sustained time windows to avoid oscillation. Never remove authorization, mandatory filters or integrity checks to preserve availability. Return machine-readable `effective_mode`, `degraded`, `partial` and `reason` fields when appropriate.

## 8. Caching without stale or unauthorized results

| Layer | Key and policy |
|---|---|
| Query embeddings | Normalized text, model revision, encoder role, language and preprocessing version; isolate sensitive scopes and enforce retention policy. |
| Routing | Query features and rule version; cache only if cheaper than recomputing. |
| Search results | Effective access scope and permission revision, tenant, index generation, normalized query, filters, ranking/model version, requested mode, sort, page and locale. |
| Elasticsearch query cache | Eligible recurring filter clauses are cached automatically; avoid assuming every filter is cached. |
| Elasticsearch shard request cache | Particularly useful for repeated eligible aggregation requests; ordinary hit pages are not cached by default in the same way. |

Bound each cache by bytes and entries. Choose TTL from freshness requirements, add expiry jitter and use single-flight request coalescing for identical misses. Limit waiting callers. Invalidate on permission changes, deletions, model migrations and relevant data updates. Avoid retaining raw sensitive queries unnecessarily. Cache negative results only briefly and only on complete responses. Never let cache failure unleash unrestricted backend traffic. Serve stale results only where explicitly permitted and still authorized.

## 9. Indexing, storage and JVM stability

- Tune bulk size by bytes and concurrency. Inspect per-item errors, retry only transient failed items with backoff, and quarantine permanent failures. Use idempotent writes where possible.
- Increase refresh intervals when freshness permits. Avoid `refresh=true` per write. Buffer and throttle ingestion, especially during vector graph construction, recovery and merges.
- Monitor segment growth, deleted documents and merge backlog. Do not routinely force-merge active indices. Schedule force merges only for suitable read-only indices with verified disk and I/O headroom.
- Use lifecycle policies, rollover and retention where data semantics permit. Avoid creating unnecessary indices. Reindex in bounded batches with checkpoints, validate counts and relevance, then switch aliases atomically with a rollback plan.
- Start with supported automatic heap sizing. Account for container memory limits, native memory, direct buffers, model processes and filesystem cache. Avoid swap pressure and monitor long garbage collections, CPU throttling, file descriptors and process restarts.
- Monitor disk watermarks and free space for merges, recovery and migrations. Resolve disk pressure rather than disabling allocation safeguards. Verify snapshots and practice restore; replicas are not backups.
- Keep Elasticsearch private, require authentication and TLS, use least-privilege credentials and restrict administrative, scripting and unrestricted query endpoints. Never accept arbitrary index targets from clients.

## 10. Monitoring and incident response

Track end-to-end p50/p95/p99 separately for each route, tenant class and cache status. Record request rate, active work, queue age, rejected requests, cancellation, timeout, fallback, degraded response and cache-hit rates. Monitor inference throughput, batch delay, model errors, CPU, heap after GC, breaker trips, filesystem cache pressure, disk latency, network, segment counts and shard skew.

Useful read-only diagnostics, subject to permissions and version:

```http
GET /_cluster/health
GET /_cluster/pending_tasks
GET /_nodes/stats/jvm,process,os,fs,thread_pool,breaker,indices
GET /_cat/thread_pool?v&h=node_name,name,active,queue,rejected,completed
GET /_cat/shards?v
GET /_tasks?actions=*search&detailed=true
```

Use CAT endpoints for human inspection and structured APIs for automation. Scope diagnostics on large clusters. Rejections and breaker trips are cumulative counters; alert on rates and changes. Use sampled slow logs with sensitive content redacted. Profile representative queries outside peak traffic; profiling adds overhead and misses some end-to-end costs.

| Symptom | First checks | Immediate mitigation |
|---|---|---|
| High end-to-end latency but low Elasticsearch `took` | Inference queue, connection pool, network, serialization | Bypass optional inference; reduce payload and queue wait |
| High search rejections | Hot shards, fan-out, worker saturation, retry amplification | Reduce admitted concurrency and disable costly optional work |
| Heap or breaker spikes | Aggregations, deep pages, large fetches, coordination | Reject excessive requests and reduce windows |
| Slow kNN with high disk reads | Cold cache, vector working set, segments, concurrent merges | Throttle indexing and reduce tested candidate budgets |
| Disk pressure or unassigned shards | Watermarks, node health, allocation explanations, recovery | Pause backfills and add capacity or apply approved retention |
| One tenant dominates | Cost distribution and routing skew | Enforce fair quotas and isolate costly traffic |
| Quality falls after optimization | Route decisions, ANN recall, filter consistency, model revision | Roll back the affected setting or routing rule |

## 11. Validation and rollout

Build a representative judged dataset covering strict syntax, short ambiguous text, natural language, rare terms, different languages, selective filters and no-match cases. Keep a held-out set. Compare lexical only, semantic only, always hybrid, fallback and adaptive routing under identical scope and hardware.

- **Relevance:** measure NDCG@10, MRR, recall at the chosen window, exact-match correctness and false fallback decisions. Compare ANN neighbors to exact search on a manageable representative sample. ANN recall and human relevance are different metrics.
- **Performance:** measure throughput at the latency objective, p95/p99, resource cost per request and time spent waiting. Include failed and rejected requests in reporting rather than measuring successes alone.
- **Resilience:** test cold starts, cache outages, traffic bursts, sustained traffic, slow inference, node loss, skewed routing, concurrent indexing, large filters, cancellations and repeated retries in an isolated environment. Verify bounded queues and recovery without manual restarts.
- **Security:** test cross-tenant isolation through every branch, permission revocation during cache lifetime, maliciously expensive requests and incomplete results. Require zero unauthorized disclosures.

### Deployment sequence

1. Add tracing, workload baselines, hard query limits, rate limits, deadlines and emergency switches before adding retrieval complexity.
2. Optimize the existing lexical and vector paths independently. Confirm whether inference, disk reads, shard fan-out or fetch dominates.
3. Introduce bounded hybrid fusion and compare it with lexical retrieval. Add adaptive routing behind a feature flag.
4. Canary a small traffic share. Compare each query class with the baseline and expand only while latency, relevance, rejection rates and memory remain within agreed limits.
5. Keep independent switches for routing, semantic retrieval, reranking, shadow requests and background indexing. Roll back on quality regressions, sustained queue growth, elevated failures or authorization errors. Maintain a known-good index and configuration until validation is complete.

### Production sign-off worksheet

| Decision | Record before launch |
|---|---|
| Platform | Version, license, deployment, node roles, hardware and failure domains |
| Workload | Peak arrivals, burst duration, semantic share, indexed vectors, ingestion rate |
| Targets | p95/p99, throughput, relevance floor by class, freshness and failure budget |
| Admission | Global and per-tenant limits, stage permits, queue depth, maximum wait, retries |
| Query limits | Bytes, clauses, fields, filter values, page/window size, buckets and response bytes |
| Retrieval | Model revision, similarity, vector format, `k`, candidates, fusion and fallback rules |
| Recovery | Degradation thresholds, probe policy, rollback owner, snapshot restore test |

**Limits of this guide:** No cluster configuration or workload measurements were supplied. The numerical experiments are starting points, not safe defaults or guarantees. Feature support, syntax and licensing vary by Elasticsearch version and deployment. No configuration can guarantee zero crashes or perfect relevance. Verify changes against the installed version and measured failure scenarios.

## Official documentation for implementation

- [kNN query and pre-filtering](https://www.elastic.co/docs/reference/query-languages/query-dsl/query-dsl-knn-query)
- [Approximate kNN performance](https://www.elastic.co/docs/deploy-manage/production-guidance/optimize-performance/approximate-knn-search)
- [Reciprocal rank fusion](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/reciprocal-rank-fusion)
- [Search performance](https://www.elastic.co/docs/deploy-manage/production-guidance/optimize-performance/search-speed)
- [Pagination](https://www.elastic.co/docs/reference/elasticsearch/rest-apis/paginate-search-results)
- [Circuit breaker settings](https://www.elastic.co/docs/reference/elasticsearch/configuration-reference/circuit-breaker-settings)
- [Elasticsearch Rally benchmarking](https://esrally.readthedocs.io/)
