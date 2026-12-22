# RV Transactions enriched search benchmark

**Enriched Auto is the strongest candidate from this pilot.** It hit 23 of 28 property queries, up from 17 in the previous pilot. The updated search stack hit 22 of 28 using the prior vectors, so most of the observed gain was already present before switching vectors. On the updated stack, the enriched vectors added one Marathi hit and one hit for details past the old description cutoff.

Tested 10,000 documents with 94 scored cases on Elasticsearch 8.19.23.
The returned Kaggle bundle contained 10,000 enriched E5 Base vectors.
It recorded 39.7 seconds of embedding time on a Tesla T4.
The local FP32 query encoder matched the notebook probes at cosine similarity of at least 0.99999964.

## Relevance

Entries show the number of queries with a labeled result in the top 10 and mean nDCG@10.
The no-match row shows the number of empty responses.
The previous pilot column comes from the saved benchmark.
Both new Auto variants use the same new routing, lexical fields, and acceptance rules on the same records.
Their only difference is the vector field.
All 94 cases in each arm produced stable relevance measurements across the three timed passes.

| Query class | Previous Auto, cleaned | Updated Keyword | Updated Auto, cleaned | Updated Auto, enriched |
|---|---:|---:|---:|---:|
| Exact ID/serial | 16/16 · 1.000 | 8/16 · 0.248 | 16/16 · 1.000 | 16/16 · 1.000 |
| Person name | 12/12 · 0.903 | 12/12 · 1.000 | 12/12 · 1.000 | 12/12 · 1.000 |
| Survey number | 7/12 · 0.346 | 12/12 · 0.784 | 12/12 · 0.982 | 12/12 · 0.982 |
| Property English | 5/7 · 0.302 | 6/7 · 0.334 | 6/7 · 0.643 | 6/7 · 0.662 |
| Property Marathi | 4/7 · 0.221 | 3/7 · 0.239 | 5/7 · 0.352 | 6/7 · 0.390 |
| Property Hindi | 4/7 · 0.168 | 4/7 · 0.251 | 6/7 · 0.363 | 6/7 · 0.371 |
| Property with filters | 4/7 · 0.315 | 6/7 · 0.393 | 5/7 · 0.561 | 5/7 · 0.573 |
| All property queries | 17/28 · 0.251 | 19/28 · 0.304 | 22/28 · 0.480 | 23/28 · 0.499 |
| Long-description details | 5/10 · 0.307 | 9/10 · 0.585 | 9/10 · 0.778 | 9/10 · 0.762 |
| Long-description tail only | 4/10 · 0.199 | 5/10 · 0.146 | 7/10 · 0.295 | 8/10 · 0.309 |
| No match | 5/6 empty | 4/6 empty | 6/6 empty | 6/6 empty |

Enriched Auto gained nine property hits and lost three relative to the historical run. The three losses were the English and filtered versions of farmland with a water source, and the Hindi version of farmland near a road. Four property queries still returned an empty page through the quality gate. These are good candidates for human relevance review and acceptance-rule tuning.

## Warm search latency

The timed passes used cached query embeddings and issued requests serially in shuffled order.
The tail-only re-scoring queries are excluded from overall latency.
The prior run is a reference from a different time.

| Search mode | All p50 | All p95 | Property p50 | Property p95 |
|---|---:|---:|---:|---:|
| Previous Auto, cleaned | 107.4 ms | 163.3 ms | 136.0 ms | 172.4 ms |
| Keyword | 22.6 ms | 60.5 ms | 22.2 ms | 28.0 ms |
| Auto cleaned | 83.2 ms | 131.3 ms | 94.4 ms | 136.1 ms |
| Auto enriched | 83.7 ms | 126.0 ms | 93.7 ms | 133.7 ms |

## Method and limits

- The sample and relevance labels were held fixed. The property cases cover seven intents with language and filter variants. Labels come from field equality or description patterns.
- Filtering, routing, lexical ranking and document fields all changed since the historical pilot. Their individual effects cannot be separated using the historical comparison. The two Auto variants in this run isolate the effect of the vector change under the new stack.
- Long-description tail-only cases repeat the earlier detail queries and score only records whose first labeled phrase begins at or beyond character 400.
- The timed passes used the local FP32 query encoder for consistency with the previous pilot. Current serving defaults to int8 when that model is available.

## Cluster cleanup

Created and deleted the approved temporary index `rv_vector_benchmark_da5ca026603545ab85242c203e757338`.
Elasticsearch confirmed that the exact name no longer existed after deletion.
All index operations targeted that exact name.
