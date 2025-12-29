#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aggregate generation-quality stats (length / repetition / copy ratio) from scored results.json files.


Outputs:
- summary_metrics.csv  (per layer x multiplier aggregated stats)
- summary_metrics.json (same content as JSON)

Usage:
python aggregate_layer_metrics.py \
  --root /path/to/v1_experiment_20251215 \
  --tokenizer_meta_llama_or_path meta-llama/Meta-Llama-3-8B-Instruct \
  --ngram_copy 4 \
  --ngram_rep 3
"""

import argparse
import json
import math
import os
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict, Iterable, List, Optional, Tuple

# Optional dependency: transformers (for tokenizer-based length)
try:
    from transformers import AutoTokenizer  # type: ignore
except Exception:
    AutoTokenizer = None


# -------------------------
# Text normalization helpers
# -------------------------

_WORD_RE = re.compile(r"\w+", re.UNICODE)

def normalize_for_ngrams(text: str) -> List[str]:
    """
    Normalize to tokens for n-gram based repetition/copy.
    - lowercased
    - keep only word characters (letters/digits/underscore) as tokens
    This is robust to punctuation differences.
    """
    return _WORD_RE.findall(text.lower())


def safe_mean(xs: List[float]) -> float:
    return float(mean(xs)) if xs else float("nan")


def safe_std(xs: List[float]) -> float:
    # population std for stable reporting; switch to stdev if you prefer sample std
    return float(pstdev(xs)) if len(xs) >= 2 else 0.0


def ngram_repetition_ratio(tokens: List[str], n: int) -> float:
    """
    repetition = 1 - (#unique ngrams / #total ngrams)
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if len(tokens) < n:
        return 0.0
    ngrams = [tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
    total = len(ngrams)
    uniq = len(set(ngrams))
    return 1.0 - (uniq / total) if total > 0 else 0.0


def ngram_copy_ratio(sum_tokens: List[str], src_tokens: List[str], n: int) -> float:
    """
    copy_ratio = (#summary ngrams that appear in source ngrams) / (#summary ngrams)
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if len(sum_tokens) < n or len(src_tokens) < n:
        return 0.0
    sum_ngrams = [tuple(sum_tokens[i:i+n]) for i in range(len(sum_tokens) - n + 1)]
    src_ngrams = set(tuple(src_tokens[i:i+n]) for i in range(len(src_tokens) - n + 1))
    if not sum_ngrams:
        return 0.0
    copied = sum(1 for ng in sum_ngrams if ng in src_ngrams)
    return copied / len(sum_ngrams)


def extract_article_from_context(context: str) -> str:
    """
    Your 'context' is often:
      "\"<ARTICLE>\" \n\n Summarize the above article in one sentence:"
    We try:
      1) extract between the first and last double quote if present
      2) fallback: strip the instruction suffix
    """
    # Try quote-based extraction
    # Split on double quotes: ["", "<ARTICLE>", "\n\nSummarize...", ...]
    parts = context.split('"')
    if len(parts) >= 3:
        # Heuristic: article is the longest quoted span
        quoted = [p for i, p in enumerate(parts) if i % 2 == 1 and p.strip()]
        if quoted:
            return max(quoted, key=len).strip()

    # Fallback: remove instruction tail
    suffix = "Summarize the above article in one sentence:"
    if suffix in context:
        head = context.split(suffix, 1)[0]
        return head.strip().strip('"').strip()

    return context.strip().strip('"').strip()


# -------------------------
# Token length (tokenizer)
# -------------------------

class LengthEstimator:
    """
    Length in tokens using a HF tokenizer if provided, else fallback to whitespace length.
    """
    def __init__(self, tokenizer_name_or_path: Optional[str] = None):
        self.tokenizer_name_or_path = tokenizer_name_or_path
        # self.tokenizer = None
        # if tokenizer_name_or_path:
        #     if AutoTokenizer is None:
        #         raise RuntimeError(
        #             "transformers is not available, cannot load tokenizer. "
        #             "Install transformers or omit --tokenizer_meta_llama_or_path."
        #         )
        #     self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name_or_path, use_fast=True)
        self.tokenizer = AutoTokenizer.from_pretrained("/data/huhan/.cache/modelscope/hub/models/LLM-Research/Meta-Llama-3-8B-Instruct")
    def token_len(self, text: str) -> int:
        if self.tokenizer is None:
            # Fallback: word-ish length (not true tokens). Still useful as a proxy.
            return len(text.split())
        return len(self.tokenizer.encode(text, add_special_tokens=False))


# -------------------------
# Aggregation structures
# -------------------------

@dataclass
class AggregateRow:
    version_dir: str
    layer: int
    multiplier: float
    n_samples: int

    # model metrics (from scored file)
    score_mean: float
    score_std: float
    score_sp_mean: float
    score_sp_std: float

    # our added diagnostics
    summary_len_tok_mean: float
    summary_len_tok_std: float
    rep_ngram_mean: float
    rep_ngram_std: float
    copy_ngram_mean: float
    copy_ngram_std: float


def parse_layer_dirname(name: str) -> Optional[int]:
    # expecting results_layer_26
    m = re.search(r"layer[_=](\d+)", name)
    return int(m.group(1)) if m else None


def parse_multiplier_dirname(name: str) -> Optional[float]:
    # expecting multiplier_0.5 or multiplier_-1.5
    m = re.search(r"multiplier[_=](-?\d+(?:\.\d+)?)", name)
    return float(m.group(1)) if m else None


def iter_result_files(root: Path) -> Iterable[Tuple[int, float, Path]]:
    """
    Yield (layer, multiplier, results_json_path)
    """
    for layer_dir in sorted(root.iterdir()):
        if not layer_dir.is_dir():
            continue
        layer = parse_layer_dirname(layer_dir.name)
        if layer is None:
            continue

        for mult_dir in sorted(layer_dir.iterdir()):
            if not mult_dir.is_dir():
                continue
            multiplier = parse_multiplier_dirname(mult_dir.name)
            if multiplier is None:
                continue

            results_path = mult_dir / "results.json"
            if results_path.exists():
                yield (layer, multiplier, results_path)


def load_json_list(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"{path} is not a JSON list")
    return data


def aggregate_one(results: List[Dict], length_estimator: LengthEstimator, n_rep: int, n_copy: int) -> Dict[str, float]:
    scores = []
    scores_sp = []
    lens = []
    reps = []
    copies = []

    for ex in results:
        context = ex.get("context", "")
        claim = ex.get("claim", "")
        if not isinstance(context, str) or not isinstance(claim, str):
            continue

        # scores
        s = ex.get("score", None)
        sp = ex.get("score_sp", None)
        if isinstance(s, (int, float)) and not (isinstance(s, float) and math.isnan(s)):
            scores.append(float(s))
        if isinstance(sp, (int, float)) and not (isinstance(sp, float) and math.isnan(sp)):
            scores_sp.append(float(sp))

        # diagnostics
        lens.append(float(length_estimator.token_len(claim)))

        sum_tokens = normalize_for_ngrams(claim)
        reps.append(float(ngram_repetition_ratio(sum_tokens, n_rep)))

        article = extract_article_from_context(context)
        src_tokens = normalize_for_ngrams(article)
        copies.append(float(ngram_copy_ratio(sum_tokens, src_tokens, n_copy)))

    return {
        "n_samples": len(results),

        "score_mean": safe_mean(scores),
        "score_std": safe_std(scores),
        "score_sp_mean": safe_mean(scores_sp),
        "score_sp_std": safe_std(scores_sp),

        "summary_len_tok_mean": safe_mean(lens),
        "summary_len_tok_std": safe_std(lens),

        "rep_ngram_mean": safe_mean(reps),
        "rep_ngram_std": safe_std(reps),

        "copy_ngram_mean": safe_mean(copies),
        "copy_ngram_std": safe_std(copies),
    }


def write_csv(rows: List[AggregateRow], out_path: Path) -> None:
    import csv
    fields = list(asdict(rows[0]).keys()) if rows else []
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, required=True, help="Version directory, e.g. v1_experiment_20251215/")
    ap.add_argument(
        "--tokenizer_meta_llama_or_path",
        type=str,
        default=None,
        help="HF tokenizer name/path (recommended). If omitted, length uses whitespace count.",
    )
    ap.add_argument("--ngram_rep", type=int, default=3, help="n for repetition (default 3)")
    ap.add_argument("--ngram_copy", type=int, default=4, help="n for copy ratio (default 4)")
    ap.add_argument("--out_csv", type=str, default="summary_metrics.csv")
    ap.add_argument("--out_json", type=str, default="summary_metrics.json")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(root)

    length_estimator = LengthEstimator(args.tokenizer_meta_llama_or_path)

    rows: List[AggregateRow] = []
    version_dir_name = root.name

    for layer, multiplier, results_path in iter_result_files(root):
        results = load_json_list(results_path)
        agg = aggregate_one(results, length_estimator, args.ngram_rep, args.ngram_copy)
        rows.append(
            AggregateRow(
                version_dir=version_dir_name,
                layer=layer,
                multiplier=multiplier,
                n_samples=int(agg["n_samples"]),
                score_mean=float(agg["score_mean"]),
                score_std=float(agg["score_std"]),
                score_sp_mean=float(agg["score_sp_mean"]),
                score_sp_std=float(agg["score_sp_std"]),
                summary_len_tok_mean=float(agg["summary_len_tok_mean"]),
                summary_len_tok_std=float(agg["summary_len_tok_std"]),
                rep_ngram_mean=float(agg["rep_ngram_mean"]),
                rep_ngram_std=float(agg["rep_ngram_std"]),
                copy_ngram_mean=float(agg["copy_ngram_mean"]),
                copy_ngram_std=float(agg["copy_ngram_std"]),
            )
        )

    # Sort nicely: layer asc, multiplier asc
    rows.sort(key=lambda r: (r.layer, r.multiplier))

    # Write outputs
    out_csv = Path(args.out_csv).expanduser().resolve()
    out_json = Path(args.out_json).expanduser().resolve()

    if rows:
        write_csv(rows, out_csv)
        with out_json.open("w", encoding="utf-8") as f:
            json.dump([asdict(r) for r in rows], f, indent=2, ensure_ascii=False)
        print(f"Wrote: {out_csv}")
        print(f"Wrote: {out_json}")
    else:
        print("No results.json files found under root. Check directory names and structure.")


if __name__ == "__main__":
    main()
