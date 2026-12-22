# RV Transactions cleaned combined text pilot

Tested 10,000 records on Elasticsearch 8.19.23. The run scored 94 cases, including repeat requests for the diagnostic tail-only labels. The Kaggle Tesla T4 generated 20,000 vectors in 69.9 seconds, excluding setup and export.

Carry the cleaned combined vector forward as the next Auto candidate. It raised property-query top-10 hit rate from 15/28 to 17/28, with one additional hit each in Marathi and Hindi. Exact ID and serial results stayed at 16/16 and warm p95 was essentially flat. Filtered property queries held the same hit count and fell from 0.385 to 0.315 nDCG@10.

The cleaned vector recovered four of ten cases with relevant details beyond the old cutoff, up from two with the original vector. Across all ten long-description queries, Keyword found a relevant document in nine cases and both Auto versions did so in five. This points to a ranking tradeoff for literal terms and supports more judging before a production change.

## Search accuracy

Each result shows queries with at least one labeled hit in the first 10, followed by mean nDCG@10. For no-match controls, returning an empty page counts as success.

All 282 case-and-mode comparisons had stable top-10 relevance metrics across the three timed passes.

| Query class | Keyword | Auto with combined vector | Auto with cleaned combined vector |
|---|---:|---:|---:|
| Exact ID/serial | 5/16 · 0.102 | 16/16 · 1.000 | 16/16 · 1.000 |
| Person name | 12/12 · 0.942 | 11/12 · 0.858 | 12/12 · 0.903 |
| Property English | 4/7 · 0.167 | 5/7 · 0.318 | 5/7 · 0.302 |
| Property Marathi | 2/7 · 0.083 | 3/7 · 0.073 | 4/7 · 0.221 |
| Property Hindi | 2/7 · 0.087 | 3/7 · 0.145 | 4/7 · 0.168 |
| Property with filters | 5/7 · 0.361 | 4/7 · 0.385 | 4/7 · 0.315 |
| Survey number | 7/12 · 0.346 | 7/12 · 0.346 | 7/12 · 0.346 |
| Long-description details | 9/10 · 0.381 | 5/10 · 0.270 | 5/10 · 0.307 |
| Long-description tail only | 5/10 · 0.126 | 2/10 · 0.058 | 4/10 · 0.199 |
| No match | 4/6 empty | 5/6 empty | 5/6 empty |
| **All property queries** | 13/28 · 0.174 | 15/28 · 0.230 | 17/28 · 0.251 |

## Search latency

One warm-up pass and 3 timed passes. Requests were issued serially in shuffled order. End-to-end time here is measured at the Python search service and includes network time and application ranking. Embeddings were cached for the timed passes. The tail-only repeat is excluded from aggregate latency. Property-query timings use the four property classes carried over from the earlier pilot.

| Search mode | All p50 | All p95 | Property p50 | Property p95 |
|---|---:|---:|---:|---:|
| Keyword | 93.3 ms | 137.9 ms | 113.1 ms | 146.7 ms |
| Auto combined | 102.3 ms | 163.6 ms | 131.9 ms | 176.5 ms |
| Auto cleaned | 107.4 ms | 163.3 ms | 136.0 ms | 172.4 ms |

Auto combined ran kNN on 28/28 property queries. The Auto quality gate emptied 3/28 property responses.

Auto cleaned ran kNN on 28/28 property queries. The Auto quality gate emptied 4/28 property responses.

Uncached local FP32 query embedding measured 26.5 ms p50 and 29.8 ms p95 with the model already loaded.

## Method and limits

- The sample used every 20th record from the local export. Both Auto arms used the same records, lexical fields, router, filters, rank fusion, candidate budgets, and index settings. Only the passage text differed. The cleaned text keeps the named fields, expands property shorthand and common units, and makes more of the description available within E5’s 512-token budget.
- The same multilingual E5 model generated both passage vectors. Local FP32 ONNX query embeddings matched the three Kaggle probes at cosine similarity of at least 0.99999964. The notebook did not capture a model commit, so exact revision provenance is unavailable.
- Property labels come from category and description patterns. English, Marathi, and Hindi queries share underlying intents. The labels can miss valid hits and are not an independent human relevance assessment.
- Survey labels are exact field equality. The long-description cases use patterns in the complete descriptions. The tail-only row repeats those queries and counts only records whose first pattern match starts at or beyond character 400. It measures recovery of that subset. The general long-description row credits earlier matches, too.
- Both vectors were stored in one temporary shard to keep the A/B comparison paired. The latency measurements describe sequential pilot traffic with a warm cache and do not establish production capacity.

## Cluster cleanup

Created and deleted the approved test index `rv_vector_benchmark_d63b1a66606f4eda93740c4315a48b44`. Elasticsearch confirmed that the exact name no longer existed after deletion. All index reads and writes targeted that name.
