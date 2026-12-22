# Why RV Transactions misses relevant results

**Fix Auto’s empty-result decision and survey lookup first.** Keep the cleaned combined E5 vector as the baseline for these experiments. The strongest evidence comes from queries where the existing retrieval methods already found relevant records and Auto returned an empty page.

This analysis uses the local export and mapping snapshot, the pilot mapping in `pipeline/index_pilot.py`, the saved 10,000-document benchmark, and the returned Kaggle vectors. It involved no live index access. The two temporary pilot indexes had already been deleted. The deployed mapping and any changes since the snapshot remain unverified.

## 1. Where results disappear

I reconstructed the benchmark’s shuffled query order from its seed and joined the saved Keyword and cleaned Auto results. I also computed exact dot products between normalized FP32 E5 query vectors and every cleaned passage vector, applying the same district restrictions. This offline reference bypasses HNSW, rank fusion, and the empty-result rule.

| Query set | Keyword top-10 hits | Cleaned Auto top-10 hits | Exact vector top-10 hits | Exact vector top-50 hits |
|---|---:|---:|---:|---:|
| Original property cases | 13/28 | 17/28 | 20/28 | 23/28 |
| Long-description details | 9/10 | 5/10 | 8/10 | 8/10 |

The 28 property cases represent seven intents repeated in English, Marathi, Hindi, and filtered English. The ten extra detail queries were scored again using only late mentions in the previous report. Those duplicate requests are excluded here.

### The overlap test discards good answers

Auto clears the entire list if the best Latin token coverage among the first five hits is at most 50%. It gives the same weight to generic words such as “property” and specific terms such as “parking”. It never consults semantic scores. A local replay with a matching parking description produced `auto:hybrid_nl+quality_gate:empty`. In the actual saved benchmark, this rule emptied four property searches and three detail searches.

| Query | First labeled Keyword rank | First labeled exact vector rank | Cleaned Auto |
|---|---:|---:|---|
| Property with parking | 1 | 1 | Empty |
| Property with a borewell | 3 | 1 | Empty |
| Property with space for storage in a warehouse | 3 | 1 | Empty |
| Flat with a private outdoor space or terrace in Pune | 2 | 3 | Empty |
| Flat with two bedrooms in Nagpur | Miss in top 10 | 5 | Empty |

Only 16 of the 485 labeled parking records and zero of the 43 warehouse records independently cleared this coverage threshold. Conversely, predominantly Devanagari queries automatically pass it, including the failed no-match control.

**Offline fallback experiment.** For gated searches only, substituting the saved Keyword results raised property hits from 17 to 18 of 28 and detail hits from 5 to 8 of 10. Correct empty responses fell from 5 to 3 of 6. This is a replay of stored outputs, not a live benchmark of a new router.

**Change to test.** Preserve a candidate supported by a specific phrase, a verified attribute, or a high-confidence semantic match. Discount filler words when testing overlap. Calibrate acceptance using real positives and nonsense queries in all three languages. Include the remaining unmatched terms so “zzzzqq plot sale asdfgh” cannot pass just on “plot sale”. Keep user filters in every branch.

### Separate candidate retrieval from ranking

Of the 11 property misses, six had a labeled record in the offline vector top 50. Three of those were already in the top 10. The other five had no labeled exact vector result in the first 50. A reranker can only help when candidates are available.

Equal-weight reciprocal rank fusion with constant 60 favors overlap very strongly at a 50-record window. A record at rank 50 in both lists scores 2/110, greater than 1/61 for a record ranked first in one list alone. This can bury literal matches. The elevator query had a Keyword hit at rank 7, exact vector rank 196 and a nonempty Auto miss. The saved results lack the pre-fusion hit lists, so the individual contributions of approximate retrieval and fusion are unresolved.

Capture the first relevant rank for BM25, approximate kNN, their union, post-fusion and post-gate in the next test. Compare lexical phrase boosts for explicit attributes, equal RRF, and intent-specific weights. Measure recall of HNSW against exact neighbors separately from relevance before changing its parameters.

## 2. Routing and mapping

The source snapshot and pilot both define a 768-dimensional cosine vector using int8 HNSW with M=16 and ef_construction=100. The pilot’s exact keyword fields for IDs and its analyzed property description are sensible defaults. The largest gaps are in which fields survive ingestion and how the query uses them.

| Priority | Observed behavior | Change to evaluate |
|---|---|---|
| Survey lookup | Auto hit 7/12. Four of five misses fell through after an exact identifier miss. All 12 survey values exist literally in the pilot field. | Recognize explicit survey, Gat, Hissa, CTS and plot terms. Use exact matching on type-specific keyword fields, with village or taluka where available. Handle ambiguous bare numbers by checking plausible fields together. |
| Short numbers | Auto rejects one-character queries. There were 1,450 records with a single-digit survey number. An eight-digit input such as `12345678` routes as a partial ID before the document-number branch. | Permit short values with an explicit type or location. Prefer exact numeric fields before ID prefix expansion. Preserve separators and leading zeros. |
| Names | Four of 12 name cases took the natural-language route. Substring hints such as “in” and “rs” occur inside names. Across 29,109 parsed name entries, 5,280 had a substring hint without a whole-word hint. | Use token boundaries and explicit phrases. Boost normalized exact name arrays and phrase matches before fuzzy fallback. Keep native-script and Latin aliases. Avoid routing every Devanagari name as a property description. |
| Places | Village, taluka and district are keyword-only in the pilot and queried alongside analyzed text. The same fuzzy best-field query covers identifiers, names, descriptions and addresses. | Keep keyword fields for filters and add searchable text subfields and known aliases. Resolve reliable place IDs and use separate query clauses for place, property and party. Exclude party addresses from property-location matches unless explicitly requested. |
| Structured intent | Auto recognizes terms such as “under” and “lakh” as natural language, but only explicit UI/API filters constrain numbers. Flat number is mapped and absent from the default lexical query. | Parse unambiguous unit, year, size, and value requests into typed clauses. Distinguish market value from consideration. Use boosts for uncertain categories and inferred attributes. |

The 12 survey labels are defined by field equality. Direct lookup has complete coverage by construction in this sample. That does not prove that a bare number uniquely identifies the intended record.

See [Elasticsearch multi-fields](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/multi-fields.html), [keyword normalization](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/normalizer.html) and [best-fields scoring](https://www.elastic.co/guide/en/elasticsearch/reference/8.19/query-dsl-multi-match-query.html).

## 3. Information lost during preprocessing

These counts come from the same 10,000 source rows at stride 20. They measure data availability, not verified accuracy of the extracted fields.

| Signal | What the sample shows | Recommended use |
|---|---|---|
| Survey identifiers | 2,198 records contain multiple distinct values in `survey.all_survey_nos`. The pilot selects one primary number or fallback. Gat appears on 4,012 records, plot on 3,213, Hissa on 2,523 and CTS on 1,680. | Preserve all identifiers in typed keyword arrays. Include readable labeled identifiers selectively in the passage. |
| Party names | 1,060 buyer and 1,147 seller records have Latin input but no parsed name. The parser requires `:-`. Among failed inputs, 1,899 contain the delimiter `Name: ` ignoring case. | Accept optional hyphens and stop at age/address labels. A local parser trial produced candidate names for 855 buyer and 1,014 seller failures. Review samples first. 59 recovered entries were long or contained possible metadata markers. |
| Native language | 9,167 original property narratives and 8,923 village values contain Devanagari. The pilot takes the English description and prioritizes the English village name. | Preserve original property text and original place aliases as separate searchable fields. Use curated local synonyms and transliterations. Keep the original query alongside expansions. |
| Location coverage | 2,171 records lack district text despite a district ID. 3,077 lack taluka text despite a taluka ID. Another 170 contain `NOT_FOUND` as taluka. | Treat placeholders as missing. Backfill from a verified geography table with parent IDs and confidence. Repeated IDs can have several observed spellings. |
| Unit and building | 2,582 populated nested flat numbers, 3,018 wing values and 205 shop numbers. A zero floor appears in 6,550 records. | Search typed unit numbers and building names together. Add confirmed wing, floor and commercial-use descriptions when informative. Check the meaning of zero floor before labeling it “ground floor”. |
| Area, value and bedrooms | 9,416 nonzero area values include 439 below 50 square feet. Only five records have extracted BHK metadata. | Verify the unit and whether the area describes a plot, carpet or built-up area. Extract explicit bedroom counts from descriptions. Keep unknown values missing. |
| Long descriptions | 2,781 original descriptions exceed the old 400-character cap. Only eight cleaned inputs exceeded E5’s token budget. | Use the cleaned builder consistently and preserve full text for BM25. The regular indexing script still uses the original capped text. Chunking has low priority here. |

Preserve raw source values separately from normalized search fields. Keep alternate names and spellings when conversion is ambiguous. For the embedding, prefer verified property type, amenities, building, place, party names, and narrative. Keep PAN and unrelated personal-address details out of the passage.

## 4. Multilingual wording and model choice

All four two-bedroom cases missed in Auto. The English, Marathi and Hindi forms had first relevant exact vector ranks of 133, 401 and 828. The equivalent short query “2 BHK flat” reached rank 8 on the same FP32 encoder. A manual irrigation rewrite mentioning a well moved first hits from ranks 19 and 11 to rank 1. This is a diagnostic using known examples. A general expansion must preserve distinctions such as irrigation versus a specific water source.

Add a small reviewed multilingual dictionary for bedroom counts, parking, lift/elevator, well/borewell, terrace, and agricultural terms. Handle negation and avoid converting a generic “house” to “row house” without supporting evidence. Keep the user’s words and use expansions as alternative clauses.

| Model | Evidence and intended use |
|---|---|
| Existing multilingual E5 Base, FP32 and int8 | On the same cleaned Kaggle vectors, exact search with FP32 queries hit 20/28 property cases and int8 queries hit 22/28. Both hit 8/10 detail cases. A single local run of 38 uncached query encodes measured median 34.4 ms FP32 and 10.8 ms int8. The pilot’s timed Auto runs used cached FP32 queries. These separate checks do not measure end-to-end int8 Auto accuracy. |
| [Multilingual E5 Small](https://huggingface.co/intfloat/multilingual-e5-small) | First alternative to benchmark for CPU speed and memory. Its 384 dimensions halve raw vector width. Re-embed documents and queries with the same model, then compare Marathi and Hindi quality and CPU p95. |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | Quality challenger with 1,024-dimensional dense vectors, sparse retrieval and an 8,192-token window. Test dense retrieval first. The long window alone has little value for this sample. |

The two alternative models have not been benchmarked on these records. The existing int8 ONNX query encoder and Elasticsearch int8 vector indexing are separate optimizations.

## 5. How to judge the next change

1. Freeze a held-out set with human relevance labels before tuning. The current tests derive answers from text patterns. “Road” can denote an address without establishing road access. A generic Hindi or Marathi house query is judged against row houses only. The name tests sample successful parses and cannot detect missing names.
2. Test the gate and exact routing on the same vectors first. Track false empties, false positives on nonsense, exact-match rank, top-10 hits, nDCG@10 and p95 by query class. Preserve the existing 16/16 exact ID and serial results.
3. Test the field and parser fixes separately from query expansion. Add ambiguous numeric examples, native-script places, mixed-script names, units, and cases with several survey numbers. Compare a new model only after establishing the improved baseline.

Local references include [the benchmark](cleaned_combined_report.md), [search routing](../../backend/search_service.py), [the pilot mapping](../../pipeline/index_pilot.py), [source preprocessing](../../pipeline/preprocess.py) and [cleaned combined text](../prepare_vector_pilot.py).
