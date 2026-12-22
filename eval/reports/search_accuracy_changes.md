# Search accuracy changes and what the benchmark showed

The updated Auto stack with enriched vectors found a labeled top-10 result for **23 of 28 property queries**, up from **17 of 28** in the previous pilot. The updated stack already reached **22 of 28** using the previous cleaned vectors. That comparison attributes most of the observed gain to the combined changes in routing, candidate ranking, result acceptance, and searchable fields. The benchmark held those changes together. The comparison between both Auto variants in the new index isolates the effect of the new vectors under the updated stack. [Enriched benchmark](enriched_search_report.md) · [Original diagnosis](search_accuracy_diagnosis.md)

| Measurement | Previous Auto with cleaned vectors | Updated Auto with cleaned vectors | Updated Auto with enriched vectors |
|---|---:|---:|---:|
| Property queries with a top-10 hit | 17/28 | 22/28 | 23/28 |
| Property nDCG@10 | 0.251 | 0.480 | 0.499 |
| Survey queries with a top-10 hit | 7/12 | 12/12 | 12/12 |
| Long-description queries with a top-10 hit | 5/10 | 9/10 | 9/10 |
| Queries recovering a detail past character 400 | 4/10 | 7/10 | 8/10 |
| Exact ID and serial queries ranked first | 16/16 | 16/16 | 16/16 |
| Correctly empty no-match queries | 5/6 | 6/6 | 6/6 |

## What changed in the search stack

| Change | Why it mattered | Evidence |
|---|---|---|
| Result acceptance | Auto used to clear the whole page when none of its top five hits cleared a 50% Latin word-overlap check. It now evaluates each candidate using specific query terms, reviewed aliases, and semantic scores corroborated by text. Generic words such as “property” no longer block a result that contains the requested attribute. | Parking, borewell, and warehouse queries recovered relevant top-10 results. The new stack returned empty pages for all six nonsense controls. The separate effect of the acceptance rule was unmeasured. |
| Survey and unit lookup | Auto recognizes explicit labels such as survey, Gat, CTS, Hissa, plot, and flat number. It compares ambiguous bare numbers across plausible fields, accepts short identifiers with context, and retains leading zeros and punctuation. The pilot index stores multiple survey values in dedicated fields and supports place information in lookups. | Survey hits rose from 7/12 to 12/12. Every survey case used a structured or numeric exact route. The 16 exact ID and serial cases stayed at rank one. |
| Multilingual query expansion and routing | Token and phrase checks replaced substring hints that sent some names to hybrid search. Reviewed English, Marathi, and Hindi aliases add real-estate expressions such as “2 BHK” to retrieval while preserving the original query. | All 12 name cases took the lexical route and ranked a relevant record first. The updated stack recovered all four previously missed two-bedroom cases. The benchmark did not isolate expansion from the new lexical fields or acceptance rules. |
| Lexical ranking and filters | Exact and phrase boosts help names and buildings. Fuzzy matching is scoped to name, building and place fields. Property retrieval searches native and English descriptions. Explicit market value, registration year, and area constraints apply to both lexical and vector retrieval alongside user filters. | With the prior vectors, filtered property searches rose from 4/7 to 5/7 and nDCG@10 rose from 0.315 to 0.561. The structured numeric constraints were covered by local tests. |
| Fusion | Auto’s reciprocal rank fusion constant moved from 60 to 10. This gives stronger preference to candidates near the head of either list. | The change shipped with the other ranking updates. Its standalone effect remains unmeasured. |

[Search service](../../backend/search_service.py) · [Query intent and acceptance logic](../../backend/query_intent.py) · [Regression tests](../../tests/test_search_accuracy.py)

## What changed in documents and vectors

- The name parser recognizes delimiters such as `Name:` and `Name:-`. The enriched index stores native-script and Latin party aliases, property descriptions in both languages, and alternate place names. It retains available geographic IDs and treats values such as `NOT_FOUND` as missing.
- The mapping keeps exact fields for identifiers and filters alongside analyzed fields for phrase retrieval. It indexes available survey, Gat, CTS, Hissa, plot, flat, shop, and room identifiers separately. It adds bedroom counts where the description clearly supports a single value.
- The enriched passage adds reliable location and identifier context, keeps party names and the property description, and strips known generic labels. The Kaggle notebook places structured fields before the narrative and packs the text to the same E5 token budget. Multilingual E5 Base remains the encoder.
- On the updated stack, enriched vectors added one Marathi property hit and one hit for a detail whose first match appeared after character 400. Overall property nDCG@10 increased from **0.480 to 0.499**.

[Document builder](../../pipeline/search_document.py) · [Name parser](../../pipeline/preprocess.py) · [Index mapping](../../pipeline/index_pilot.py) · [Kaggle notebook](../notebooks/kaggle_enriched.ipynb)

## Keep this context for the next evaluation

Use updated Auto with enriched vectors as the next candidate. Preserve the old cleaned vectors for paired comparisons. Four property queries still returned empty through the acceptance rule, and three historical property hits regressed. The relevance labels cover seven underlying property intents and come from field values and text patterns. Review mislabeled or missed queries with human judgments before treating this pilot as a production result.

The benchmark used 10,000 documents, 94 scored cases, cached FP32 query embeddings, and three timed passes. The previous latency run took place at a different time, so its latency change cannot be assigned to a specific code change. Elasticsearch confirmed deletion of the approved temporary index after the test. [Full methodology, results, and cleanup record](enriched_search_report.md)
