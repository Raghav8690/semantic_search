# RV Transactions vector pilot

Tested 10,000 records and 62 search cases on Elasticsearch 8.19.23. The Kaggle Tesla T4 generated 20,000 vectors in 50.8 seconds, excluding setup and export.

Keep the combined vector as the Auto default for now. It retrieved a labeled result for 15 of 28 property queries, compared with 14 for the property-focused vector. The property-focused variant scored slightly higher on ranking quality and performed best on the filtered property cases. Its property-query p95 was 2.8 ms higher in this run. The small judged set gives limited evidence for changing the default.

## Search accuracy

Each result shows queries with at least one labeled hit in the first 10, followed by mean nDCG@10. For no-match controls, returning an empty page counts as success.

| Query class | Keyword | Auto with combined vector | Auto with property vector |
|---|---:|---:|---:|
| Exact ID/serial | 5/16 · 0.102 | 16/16 · 1.000 | 16/16 · 1.000 |
| Person name | 12/12 · 0.942 | 11/12 · 0.858 | 12/12 · 0.917 |
| Property English | 4/7 · 0.167 | 5/7 · 0.318 | 4/7 · 0.234 |
| Property Marathi | 2/7 · 0.083 | 3/7 · 0.073 | 3/7 · 0.127 |
| Property Hindi | 2/7 · 0.087 | 3/7 · 0.145 | 2/7 · 0.135 |
| Property with filters | 5/7 · 0.361 | 4/7 · 0.385 | 5/7 · 0.457 |
| No match | 4/6 empty | 5/6 empty | 5/6 empty |
| **All property queries** | 13/28 · 0.174 | 15/28 · 0.230 | 14/28 · 0.238 |

## Search latency

One warm-up pass and 3 timed passes. Requests were issued serially in shuffled order. End-to-end time here is measured at the Python search service and includes network time and application ranking. Embeddings were cached for the timed passes. Property-query timings use only the property classes.

| Search mode | All p50 | All p95 | Property p50 | Property p95 |
|---|---:|---:|---:|---:|
| Keyword | 92.2 ms | 136.9 ms | 101.6 ms | 144.4 ms |
| Auto combined | 109.9 ms | 157.6 ms | 133.6 ms | 166.9 ms |
| Auto property | 111.2 ms | 157.9 ms | 132.1 ms | 169.7 ms |

Auto combined ran kNN on 28/28 property queries. The Auto quality gate emptied 3/28 property responses.

Auto property ran kNN on 28/28 property queries. The Auto quality gate emptied 4/28 property responses.

Uncached local FP32 query embedding measured 26.8 ms p50 and 30.7 ms p95 with the model already loaded.

## Method and limits

- The sample used every 20th record from the local export. Both Auto arms used the same records, lexical fields, router, filters, rank fusion, candidate budgets, and index settings. The property text expands property shorthand and retains descriptions, area, transaction type, and location. It omits party names from that vector.
- The same multilingual E5 model generated both passage vectors. Local FP32 ONNX query embeddings matched the three Kaggle probes at cosine similarity above 0.999999. The notebook did not capture a model commit, so exact revision provenance is unavailable.
- Property labels come from category and description patterns. English, Marathi, and Hindi queries share underlying intents. The labels can miss valid hits and are not an independent human relevance assessment.
- Both vectors were stored in one temporary shard to keep the A/B comparison paired. The latency measurements describe sequential pilot traffic with a warm cache and do not establish production capacity.

## Cluster cleanup

Created and deleted the approved test index `rv_vector_benchmark_9f443ff72f0d469fbc4ef92f7c219a8d`. Elasticsearch confirmed that the exact name no longer existed after deletion. All index reads and writes targeted that name.
