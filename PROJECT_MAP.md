# RV Transactions project map

The application has two paths. The indexing path prepares transaction records and writes a searchable copy to Elasticsearch. The search path reads that copy, chooses a retrieval strategy for each query, and sends ranked results back to the browser.

## 1. Repository layout

```text
semantic_search/
├── backend/                 FastAPI endpoints, query routing and ranking
├── frontend/                React search UI and live benchmark runner
│   └── src/                 Screens, styles and API client
├── pipeline/                Record preparation, embedding and indexing
├── eval/                    Evaluation and Kaggle tooling
│   ├── notebooks/           GPU embedding notebooks
│   ├── suites/              Saved query sets
│   ├── reports/             Reviews, results and decisions
│   └── artifacts/           Local vector bundles and run logs
│       ├── embeddings/
│       └── runs/
├── tests/                   Offline regression tests
├── exports/                 Local source data, Kaggle inputs and run scratch files
├── models/                  Local E5 tokenizer and model weights
├── export.py                Elasticsearch client and source export CLI
├── Makefile                 Setup, startup, indexing and evaluation commands
├── requirements.txt         Python dependencies
├── README.md                Setup and usage
└── elasticsearch-search-guide.md
```

### Root files

| File | What it does |
|---|---|
| [README.md](README.md) | Setup, indexing, local startup, evaluation commands and live test instructions. |
| [Makefile](Makefile) | Starts the UI and backend on matching ports, selects the full-data benchmark index by default, and provides export, preparation, indexing and evaluation commands. |
| [PROJECT_MAP.md](PROJECT_MAP.md) | This directory map and data flow reference. |
| [export.py](export.py) | Reads connection settings and builds the Elasticsearch client shared by export, indexing and search. The export CLI writes source records and a mapping snapshot. |
| [requirements.txt](requirements.txt) | Pins Python packages for Elasticsearch, FastAPI, ONNX Runtime and tokenization. |
| [.env.example](.env.example) | Template for the Elasticsearch endpoint, credentials and export index settings. |
| [.gitignore](.gitignore) | Keeps credentials, data exports, embeddings, run logs, dependencies and builds out of Git. |
| [elasticsearch-search-guide.md](elasticsearch-search-guide.md) | Design notes on routing, ranking, load limits, monitoring and rollout. |

### Backend and pipeline

| File | What it does |
|---|---|
| [backend/__init__.py](backend/__init__.py) | Package marker for backend imports. |
| [backend/main.py](backend/main.py) | Exposes `GET /api/health` and `GET /api/search` and `POST /api/search`. Validates request options, sets up CORS and handles transient search failures. |
| [backend/query_intent.py](backend/query_intent.py) | Recognizes typed property identifiers, extracts explicit constraints and maps English, Marathi and Hindi expressions to property concepts. Checks the text evidence behind candidate hits. |
| [backend/search_service.py](backend/search_service.py) | Chooses the retrieval path, builds Elasticsearch requests, embeds semantic queries, fuses ranks, checks Auto results, and returns the requested page and timings. |
| [pipeline/__init__.py](pipeline/__init__.py) | Package marker for pipeline imports. |
| [pipeline/preprocess.py](pipeline/preprocess.py) | Parses buyer and seller names, retains useful source values, cleans formatting and builds the original combined text used in earlier pilots. |
| [pipeline/search_document.py](pipeline/search_document.py) | Builds the current enriched record and passage. Keeps native descriptions, aliases, location IDs and typed property identifiers, and standardizes digit and separator formats. Serializes each Kaggle input row consistently. |
| [pipeline/embedder.py](pipeline/embedder.py) | Runs multilingual E5 Base via ONNX. Tokenizes and truncates to 512 tokens, applies E5 query or passage prefixes, pools the token vectors and normalizes each 768-dimensional embedding. |
| [pipeline/index_pilot.py](pipeline/index_pilot.py) | Defines the search-index schema. Reads the local export, embeds passages on CPU or validates a returned Kaggle bundle, bulk loads the named index, refreshes it and reports the count. |

### Frontend and tests

| File | What it does |
|---|---|
| [frontend/index.html](frontend/index.html) | Browser entry point with the element where React mounts. |
| [frontend/package.json](frontend/package.json) | JavaScript dependencies and Vite development, build and preview commands. |
| [frontend/package-lock.json](frontend/package-lock.json) | Locks the installed JavaScript dependency versions. |
| [frontend/tsconfig.json](frontend/tsconfig.json) | TypeScript and JSX settings, including JSON imports for the live test suite. |
| [frontend/vite.config.ts](frontend/vite.config.ts) | Configures React and Tailwind, proxies local `/api` calls to the backend selected by Make, and allows the frontend to import the evaluation suite. |
| [frontend/src/main.tsx](frontend/src/main.tsx) | Mounts `App` into the browser and loads the stylesheet. |
| [frontend/src/index.css](frontend/src/index.css) | Loads Tailwind and sets the app’s base styling. |
| [frontend/src/App.tsx](frontend/src/App.tsx) | Holds normal search, filters, search modes, result pages, transaction cards and the detail drawer. Switches between Search and Live test views. |
| [frontend/src/LiveSearchTest.tsx](frontend/src/LiveSearchTest.tsx) | Types and submits the 66 saved cases in Auto mode, one at a time. Uses the standard result cards, offers Pause and Stop, and downloads IDs and timings. Start is enabled for the approved full-data benchmark index and expected count. |
| [frontend/src/api.ts](frontend/src/api.ts) | Defines request and response types. Calls the search and health endpoints and reports HTTP errors. |
| [tests/test_search_accuracy.py](tests/test_search_accuracy.py) | Uses local fixtures and mocked Elasticsearch responses to check field preparation, bundle validation, routing, filters, result acceptance and request limits. |

### Evaluation files

| File | What it does |
|---|---|
| [eval/prepare_vector_pilot.py](eval/prepare_vector_pilot.py) | Recreates the earlier property-only and cleaned combined text comparisons from a strided sample. |
| [eval/prepare_enriched_pilot.py](eval/prepare_enriched_pilot.py) | Writes row numbers and enriched passages from a sample or the full export. Prints the input SHA-256 used to bind the vectors to those passages. |
| [eval/make_queries.py](eval/make_queries.py) | Generates a small set of queries and expected IDs from the selected index. |
| [eval/evaluate.py](eval/evaluate.py) | Runs the small suite in Keyword, Hybrid and Auto, checks expected IDs in the first ten, and prints grouped results and Auto latency. |
| [eval/suites/queries.json](eval/suites/queries.json) | Small programmatic suite with expected document IDs. |
| [eval/suites/full_browser_queries.json](eval/suites/full_browser_queries.json) | The 66 browser cases, their categories, filters, and relevance checks. |
| [eval/notebooks/kaggle_vector_pilot.ipynb](eval/notebooks/kaggle_vector_pilot.ipynb) | GPU embedding for the original combined text and property-only comparison. |
| [eval/notebooks/kaggle_cleaned_combined.ipynb](eval/notebooks/kaggle_cleaned_combined.ipynb) | GPU embedding for the original and cleaned combined passage variants. |
| [eval/notebooks/kaggle_enriched.ipynb](eval/notebooks/kaggle_enriched.ipynb) | Creates one enriched E5 vector per pilot row. |
| [eval/notebooks/kaggle_enriched_full.ipynb](eval/notebooks/kaggle_enriched_full.ipynb) | Processes the full 200,034-row Kaggle input in blocks and exports vectors in row order. |
| [eval/reports/vector_pilot_report.md](eval/reports/vector_pilot_report.md) | Original comparison of combined vectors, property-only vectors and keyword search. |
| [eval/reports/cleaned_combined_report.md](eval/reports/cleaned_combined_report.md) | Compares the two combined passage versions and checks details past the old description cutoff. |
| [eval/reports/search_accuracy_diagnosis.md](eval/reports/search_accuracy_diagnosis.md) | Traces misses through mapping, preprocessing, retrieval, ranking and the old Auto gate. |
| [eval/reports/enriched_search_report.md](eval/reports/enriched_search_report.md) | Measures the enriched search stack and the effect of switching vectors within that stack. |
| [eval/reports/search_accuracy_changes.md](eval/reports/search_accuracy_changes.md) | Records the implemented changes and which differences the benchmark could isolate. |
| [eval/reports/full_browser_review.md](eval/reports/full_browser_review.md) | Scores the completed full-data browser run and explains the misses and uncertain cases. |

### Local data, models and generated folders

| Path | What it contains |
|---|---|
| `exports/rv_transactions.jsonl` | The 200,034 source transactions, in export order, with Elasticsearch IDs and source fields. |
| `exports/rv_transactions.mapping.json` | Saved source-index field mapping, settings and document count. |
| `exports/vector_pilot_input.jsonl` | Kaggle input for original combined and property-only passages. |
| `exports/vector_cleaned_combined_input.jsonl` | Kaggle input for original and cleaned combined passages. |
| `exports/vector_enriched_input.jsonl` | Enriched 10,000-row sample input. |
| `exports/vector_enriched_full_input.jsonl` | Enriched input covering the full export. |
| `eval/artifacts/embeddings/vector_pilot_embeddings.npz` | Original combined and property-only vectors. |
| `eval/artifacts/embeddings/vector_cleaned_combined_embeddings.npz` | Original and cleaned combined vectors. |
| `eval/artifacts/embeddings/vector_enriched_embeddings.npz` | Enriched pilot vectors. |
| `eval/artifacts/embeddings/vector_enriched_full_embeddings.npz` | Enriched full-export vectors, row IDs and model provenance metadata. |
| `eval/artifacts/runs/rv-full-browser-run.json` | Downloaded browser log with the queries, routes, returned IDs and timings. |
| `models/e5-base/onnx/model_int8.onnx` | Quantized model preferred by the local CPU embedder when present. |
| `models/e5-base/onnx/model.onnx` | Full-precision model and the default fallback if the int8 file is absent. |
| `models/e5-base/tokenizer.json` | Tokenizer loaded by the ONNX embedder. |
| `models/e5-base/config.json`, `tokenizer_config.json`, `special_tokens_map.json`, `sentencepiece.bpe.model`, `1_Pooling/config.json` | Supporting Hugging Face model, tokenizer and pooling metadata. |
| `models/e5-base/.cache/` | Hugging Face download metadata and lock files. |
| `frontend/node_modules/`, `frontend/dist/`, `*.tsbuildinfo` | Installed frontend dependencies, built site and TypeScript build cache. |
| `.env`, `.venv/`, `__pycache__/` | Local connection settings, Python environment and compiled module caches. |
| `.git/`, `.agents/`, `.codex/`, `.aws/` | Git metadata and local tool or environment configuration. |

The workspace also has an ignored historical benchmark directory under `exports/.vector-benchmark.uMjD36bW/`. Its `benchmark.py`, `cleaned_benchmark.py` and `enriched_benchmark.py` drove the three comparison runs. `judgments.py` and `cleaned_judgments.py` constructed their cases. `summarize*.py`, `check_cleaned_results.py` and `inspect_enriched.py` processed results. `preflight.py` handled connection checks, `prepare.py` staged pilot data, and `ingest_full.py` streamed the full bundle into the approved index. `browser_app.py` served the local browser build in `ui/`. The directory also holds subset documents, intermediate vectors, results, cleanup records and the full-ingest receipt. The maintained app and tests live in the tracked directories above.

## 2. How transaction data reaches Elasticsearch

```mermaid
flowchart LR
    A["Source Elasticsearch index"] --> B["export.py"]
    B --> C["Local JSONL and mapping snapshot"]
    C --> D["preprocess.py parses source fields"]
    D --> E["search_document.py builds enriched document and search_text"]
    E --> F["embedder.py encodes passages locally"]
    E --> G["prepare_enriched_pilot.py writes numbered passages"]
    G --> H["Kaggle notebook encodes passages on GPU"]
    H --> I["NPZ bundle with vectors, row IDs and input hash"]
    I --> J["index_pilot.py validates the bundle against the export"]
    F --> K["Bulk index document fields and combined_vector"]
    J --> K
    K --> L["Named semantic Elasticsearch index"]
```

1. **Export.** The exporter streams source hits into JSONL using a point-in-time search and `search_after`. It saves the source mapping separately.
2. **Normalize.** The pipeline parses party names and builds searchable descriptions, place aliases, building and unit fields, typed survey numbers and numeric fields such as bedrooms and market value. It also builds `search_text` for embedding.
3. **Embed.** CPU indexing uses E5 via ONNX. Kaggle notebooks use the same model family and passage prefix and write normalized float32 vectors. The indexer checks input hash, row order, dtype, dimensions and norms for returned enriched bundles.
4. **Index.** Elasticsearch stores exact keywords for identifiers, analyzed text for BM25, structured filter fields and a cosine `dense_vector` using int8 HNSW. The backend targets the exact index set through `SEMANTIC_INDEX`.

## 3. How a user query is routed

```mermaid
flowchart TD
    A["User submits text, mode and filters"] --> B["api.ts sends POST /api/search"]
    B --> C["main.py validates and calls SearchService.search"]
    C --> D["Normalize text and prepare filters"]
    D --> M{"Selected search mode"}
    M -->|Keyword| L["BM25"]
    M -->|Hybrid| H["BM25 then vector kNN"]
    M -->|Auto| N["Extract constraints and detect identifiers and concepts"]
    N --> F{"Constraints with no text left?"}
    F -->|Yes| S["Filter-only lookup"]
    F -->|No| I{"Typed or recognized identifier?"}
    I -->|Yes| X["Exact terms or ID prefix"]
    I -->|No| P{"Property terms or known multilingual aliases?"}
    P -->|Yes| H
    P -->|No| T["BM25 first"]
    T --> E{"Strong evidence in the top five?"}
    E -->|Yes| R["Keep BM25 order"]
    E -->|No| V["Try vector search too"]
    X -->|Partial ID miss| L
    X -->|Exact hit or other exact miss| Y["Return exact page or empty"]
    H --> Z["Combine branch ranks with RRF"]
    V --> Z
    L --> Q["Retain ranked results"]
    S --> Q
    R --> Q
    Z --> Q
    Q --> A1["Apply candidate evidence check for Auto text queries"]
    A1 --> O["Slice page and return route, timings and hits"]
    Y --> O
    O --> U["React renders result cards and transaction details"]
```

The short-query guard runs after Auto extracts constraints. A one-character number can proceed in Auto when filters provide context. Auto then evaluates these rules in order.

| Order | What the code detects | What happens |
|---|---|---|
| 1 | Explicit market value comparisons, registration year, or a supported square-foot area comparison. | Adds those constraints to the API filters. If they consume the entire query, uses a filter-only lookup. A number such as “50 lakh” without a field label stays in the query text. |
| 2 | Typed identifiers such as `Gat 728 in Yawal`, `Survey 194`, `CTS 118` or `flat 305`. | Queries the identifier fields selected by the label. A location suffix adds a place condition. |
| 3 | A full 24-character hex ID, PAN format, a serial such as `4230/2025`, a bare number, or a partial hex ID. | Runs an exact or prefix lookup. Bare numbers can match several identifier fields. Full ID, serial, PAN or number misses stay empty. A missed partial ID may fall back to BM25. |
| 4 | Property words or dictionary phrases such as “apartment”, “parking”, `शेतजमीन` or `दो बेडरूम का फ्लैट`. | Runs BM25 and then vector kNN in the current implementation. The embedding query keeps the original wording and appends any recognized concept labels it lacks. |
| 5 | Other text, including many names, buildings and places. | Runs BM25 first. If none of the first five hits provides strong evidence, it tries vectors too. |

### What happens inside retrieval and ranking

1. **Lexical retrieval.** BM25 searches weighted fields such as descriptions, names and buildings. Exact name/place boosts and fuzzy name matching help short lookup queries. Dictionaries add known multilingual phrase matches. Facet aggregation runs only when explicitly requested in a supported lexical route.
2. **Vector retrieval.** The query embedder lazily loads the model and caches up to 512 query vectors in memory. Elasticsearch considers 150 candidates per shard and returns up to 50 kNN hits. The lexical branch also has a 50-hit window. Both branches apply the supplied filters.
3. **Fusion.** When vector results exist, reciprocal rank fusion adds `1 / (constant + rank)` per branch for each document ID. Auto uses constant 10 and manual Hybrid uses 60. When only lexical results exist, their order is retained.
4. **Acceptance.** Auto text queries check candidates against query terms, aliases and relevant source fields. A semantic score of at least 0.90 can corroborate a candidate with some specific text evidence and at most one unmatched meaningful term. Exact hits and filter-only requests bypass this text gate. A query whose text hits are all rejected returns an empty page.
5. **Response.** FastAPI returns the requested page, candidate-window count, effective route, timings, and a degraded flag. Each Elasticsearch search has a 3-second query timeout. A failed semantic branch can leave lexical results available. Incomplete lexical results produce an error.

The approved full-data run used `rv_vector_benchmark_dcad23b9c90c40769211934cf6314a20`. The 66 browser checks included successful exact lookups and some semantic misses. See the [full-data review](eval/reports/full_browser_review.md) for the recorded results.
