"""ONNX embedder for intfloat/multilingual-e5-base (768 dims, CPU).

Uses the fp32 ONNX export + tokenizers directly (no torch dependency, which
keeps RAM low and works on Python 3.14). Mean-pooling + L2 normalization
matches the sentence-transformers configuration of the model.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

MODEL_DIR = Path(os.getenv("E5_MODEL_DIR", "models/e5-base"))
# Benchmarked on this host (i5-8350U): int8-quantized ONNX ~3.9 docs/s vs fp32 ~2-3 docs/s,
# cosine(int8, fp32) ~0.96. Prefer int8 when present; override with E5_ONNX_MODEL.
_env_model = os.getenv("E5_ONNX_MODEL")
ONNX_PATH = Path(_env_model) if _env_model else (
    MODEL_DIR / "onnx" / "model_int8.onnx" if (MODEL_DIR / "onnx" / "model_int8.onnx").exists()
    else MODEL_DIR / "onnx" / "model.onnx"
)
DIMS = 768
MAX_LEN = 512


class E5Embedder:
    def __init__(self, model_path: Path | None = None, threads: int = 4):
        self.tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_LEN)
        self.pad_id = self.tokenizer.token_to_id("<pad>") or 1

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(model_path or ONNX_PATH), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def encode(self, texts: list[str], prefix: str = "") -> np.ndarray:
        """Embed texts (with e5 prefix, e.g. 'passage: ' / 'query: '). Returns (n, 768) float32, L2-normalized."""
        if prefix:
            texts = [prefix + t for t in texts]
        encs = self.tokenizer.encode_batch(texts)
        seqs = [e.ids for e in encs]
        maxlen = max(len(s) for s in seqs)
        input_ids = np.full((len(seqs), maxlen), self.pad_id, dtype=np.int64)
        attention = np.zeros((len(seqs), maxlen), dtype=np.int64)
        for i, s in enumerate(seqs):
            input_ids[i, :len(s)] = s
            attention[i, :len(s)] = 1
        feeds = {"input_ids": input_ids, "attention_mask": attention}
        # XLM-R based model: no token_type_ids input expected, but send if present.
        if "token_type_ids" in {i.name for i in self.session.get_inputs()}:
            type_ids = np.zeros_like(input_ids)
            for i, encoded in enumerate(encs):
                type_ids[i, :len(encoded.type_ids)] = encoded.type_ids
            feeds["token_type_ids"] = type_ids

        hidden = self.session.run(None, feeds)[0]  # (batch, seq, 768)
        mask = attention[:, :, None].astype(np.float32)
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(min=1)
        norms = np.linalg.norm(pooled, axis=1, keepdims=True).clip(min=1e-9)
        return (pooled / norms).astype(np.float32)

    def encode_passages(self, texts: list[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.zeros((0, DIMS), dtype=np.float32)
        # Length-sorted batching: similar-length texts share a batch -> less padding waste.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        sorted_texts = [texts[i] for i in order]
        encoded = self.encode(sorted_texts, prefix="passage: ") if len(sorted_texts) <= batch_size else np.vstack(
            [self.encode(sorted_texts[i:i + batch_size], prefix="passage: ")
             for i in range(0, len(sorted_texts), batch_size)])
        out = np.zeros_like(encoded)
        for pos, idx in enumerate(order):
            out[idx] = encoded[pos]
        return out

    def encode_query(self, text: str) -> list[float]:
        return self.encode([text], prefix="query: ")[0].tolist()
