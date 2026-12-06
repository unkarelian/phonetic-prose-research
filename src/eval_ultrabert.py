#!/usr/bin/env python3
"""Colab UltraBERT-150M + Computational Phonetics evaluator harness.

Uses the exact unmodified preprocessing (normalize, clean, guard, proper_nouns,
chunks, scene_passages, scene_flag) from fiction-prose-style/scripts/detector.py.
Loads UltraBERT-150M with trust_remote_code=False in exact fp32 on GPU.
"""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, "/content/tools")
if not hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure = lambda **kw: None
import detector
import phonetics
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_DIR = Path("/content/model-fiction-scene")
_CACHED: Dict[str, Any] = {}


def load_ultrabert():
    if "model" in _CACHED:
        return _CACHED["model"], _CACHED["tok"], _CACHED["meta"], _CACHED["dev"]
    meta = json.loads((MODEL_DIR / "detector.json").read_text())
    detector.CHUNKER = meta.get("chunker", "v1")
    detector.PREPROCESS = meta.get("preprocess")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL_DIR, trust_remote_code=False)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_DIR, trust_remote_code=False, torch_dtype=torch.float32
    ).eval().to(dev)
    _CACHED.update({"model": model, "tok": tok, "meta": meta, "dev": dev})
    return model, tok, meta, dev


def score_record(rec: Dict[str, Any], include_chunks: bool = False) -> Dict[str, Any]:
    model, tok, meta, dev = load_ultrabert()
    raw = rec["text"]

    detector.WARNINGS.clear()
    prepared_full = detector.body_text(raw)
    warnings = list(detector.WARNINGS)

    cs = detector.chunks(prepared_full)
    if not cs:
        cs = [prepared_full]
    ntok = [len(x) for x in tok(cs)["input_ids"]]
    ps = detector.passages(cs, ntok, meta["max_len"] - 32)
    res = detector.score_texts(model, tok, ps, meta["max_len"], dev)

    # Whole-scene score: mean across passages if >max_len, usually 1 passage
    scores = [float(s) for s, _ in res]
    tokens = [int(n) for _, n in res]
    flags = [float(detector.scene_flag(meta, n)) for n in tokens]
    scene_lo = sum(scores) / len(scores)
    total_tokens = sum(tokens)
    # Conservative flag: any passage over its length-adjusted 1%-FPR flag line
    over_flag = any(s > fl for s, fl in zip(scores, flags))

    out: Dict[str, Any] = {
        "id": rec["id"],
        "group": rec.get("group", ""),
        "condition": rec.get("condition", ""),
        "ultrabert_log_odds": scene_lo,
        "passage_scores": scores,
        "passage_tokens": tokens,
        "passage_flags": flags,
        "total_tokens": total_tokens,
        "over_1pct_flag": over_flag,
        "over_zero": scene_lo > 0.0,
        "guard_warnings": warnings,
        "phonetics": phonetics.analyze_text(raw),
    }

    if include_chunks:
        c_res = detector.score_texts(model, tok, cs, meta["max_len"], dev)
        out["chunk_scores"] = [
            {
                "idx": i,
                "log_odds": float(s),
                "tokens": int(n),
                "preview": c[:160].replace("\n", " "),
            }
            for i, (c, (s, n)) in enumerate(zip(cs, c_res))
        ]
    return out


def eval_batch(in_json: str, out_json: str, include_chunks: bool = False):
    records = json.loads(Path(in_json).read_text(encoding="utf-8"))
    results = [score_record(r, include_chunks=include_chunks) for r in records]
    # Assert zero NaNs
    for r in results:
        assert math.isfinite(r["ultrabert_log_odds"]), f"Non-finite score for {r['id']}"
    Path(out_json).write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"EVAL_DONE: {len(results)} records -> {out_json}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("in_json")
    ap.add_argument("out_json")
    ap.add_argument("--chunks", action="store_true")
    a = ap.parse_args()
    eval_batch(a.in_json, a.out_json, include_chunks=a.chunks)
