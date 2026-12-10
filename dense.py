"""Encode text with the pinned MiniLM ONNX model and rank pages."""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


MODEL_DIR = Path(__file__).resolve().parent / "models" / "minilm"
MAX_TOKENS = 256
BATCH_SIZE = 16


def encode_windows(session, windows) -> np.ndarray:
    batches = []
    for offset in range(0, len(windows), BATCH_SIZE):
        batch = windows[offset:offset + BATCH_SIZE]
        width = max(len(window.ids) for window in batch)
        inputs = {
            name: np.zeros((len(batch), width), dtype=np.int64)
            for name in ("input_ids", "attention_mask", "token_type_ids")
        }
        for i, window in enumerate(batch):
            size = len(window.ids)
            inputs["input_ids"][i, :size] = window.ids
            inputs["attention_mask"][i, :size] = window.attention_mask
            inputs["token_type_ids"][i, :size] = window.type_ids
        hidden = session.run(["last_hidden_state"], inputs)[0]
        mask = inputs["attention_mask"][..., None].astype(hidden.dtype)
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        batches.append(pooled / np.linalg.norm(pooled, axis=1, keepdims=True))
    return np.concatenate(batches)


def build_dense_scorer(documents):
    tokenizer = Tokenizer.from_file(str(MODEL_DIR / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=MAX_TOKENS, stride=0)
    tokenizer.no_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(MODEL_DIR / "model.onnx"),
        sess_options=options,
        providers=["CPUExecutionProvider"],
    )

    windows = []
    offsets = []
    for document in documents:
        encoded = tokenizer.encode(document["text"])
        offsets.append(len(windows))
        windows.extend([encoded, *encoded.overflowing])
    index = encode_windows(session, windows)

    def score_query(question: str) -> list[float]:
        # Benchmark questions fit in one window.
        query = encode_windows(session, [tokenizer.encode(question)])[0]
        scores = index @ query
        return np.maximum.reduceat(scores, offsets).tolist()

    return score_query
