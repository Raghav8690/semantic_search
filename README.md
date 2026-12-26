# RV Transactions — Semantic Search (learning project)

Adaptive hybrid search over the `rv_transactions` Elasticsearch index:
 BM25 ∥ dense-vector kNN (`intfloat/multilingual-e5-base`, 768 dims, ONNX int8 on CPU),
 app-side RRF fusion, exact-ID routing, plus a React UI.

## Architecture

See the [project map](PROJECT_MAP.md) for the file inventory, indexing flow, and Auto routing decisions.

- `export.py` — export source index to `exports/rv_transactions.jsonl` (+ mapping)
- `pipeline/preprocess.py` and `pipeline/search_document.py` clean party names and prepare
  enriched passages and searchable fields for descriptions, places and property identifiers
- `pipeline/embedder.py` — ONNX e5 embedder (mean pooling, L2-normalized, length-sorted batches)
- `pipeline/index_pilot.py` builds a semantic index from a strided sample and accepts a Kaggle vector bundle
- `backend/` — FastAPI adaptive router (Auto = exact → lexical-first → semantic fallback /
  hybrid for property queries), RRF fusion, filters on both branches
- `frontend/` — Vite + React + TypeScript + Tailwind UI
- `eval/` holds the evaluation commands, with `suites/` for queries, `notebooks/` for Kaggle, and `reports/` for reviews.
  Save local embedding bundles under `eval/artifacts/embeddings/` and run logs under `eval/artifacts/runs/`.

## Run

Run `make setup` and then `make dev` to start the UI and backend against the full-data benchmark index,
`rv_vector_benchmark_dcad23b9c90c40769211934cf6314a20`. The other serving index is
`mahrastra_rera_index_semantic_testing`. `SEMANTIC_INDEX` selects the API default from those two names.
The browser scope selector can also search both.
The Vite proxy follows `BACKEND_PORT`. Use `make health` to see the running backend's actual index and document count.
Set `ELASTICSEARCH_INDEX` in `.env` for source exports and pass `INDEX=<destination>` explicitly to `make index`.
See `make help` for the preparation, export, and evaluation commands.

```bash
# 1. config: set ELASTICSEARCH_HOST in .env
# 2. Python env
uv venv .venv --python 3.14 --seed
uv pip install --python .venv/bin/python -r requirements.txt

# 3. Prepare the 10k-record Kaggle input
.venv/bin/python -m eval.prepare_enriched_pilot

# Run eval/notebooks/kaggle_enriched.ipynb with the JSONL as a private dataset to generate the bundle.
# Create a new index using the returned bundle.
.venv/bin/python -m pipeline.index_pilot --index rv_transactions_semantic_v2 --embeddings eval/artifacts/embeddings/vector_enriched_embeddings.npz

# 4. Backend (port 8000, defaults to the full-data benchmark index)
.venv/bin/python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000

# 5. Frontend (port 5173)
cd frontend && npm install && npm run dev

# 6. Evaluation (open http://localhost:5173 )
.venv/bin/python -m eval.make_queries   # build judged set from pilot docs
.venv/bin/python -m eval.evaluate       # keyword vs hybrid vs auto Recall@10
```

## Live testing

Open **Live test** in the search UI to run the 66-query browser suite. It uses Auto mode, types the queries at a readable pace, and displays the results with the standard transaction cards. The runner enables Start only when the backend reports the approved 200,034-record test index. Its downloadable log records returned IDs and timings for relevance review.

## Notes
- Benchmark (i5-8350U, 8 threads): int8 ONNX ≈ 3.9–5.8 docs/s, fp32 faster nowhere;
  int8-vs-fp32 embedding cosine ≈ 0.96. Full 200k would take ~10–14 hrs on this CPU —
  run the 10k pilot evaluation first, then decide (GPU/server/quantization).
- The indexing workflow writes to the explicitly named destination index.
- Vectors are excluded from search responses (`_source` excludes `combined_vector`).
