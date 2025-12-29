#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
from pathlib import Path
from typing import Dict, Any, List, Optional

import pandas as pd
import matplotlib.pyplot as plt


def safe_float(x: Any) -> Optional[float]:
    if x is None:
        return None
    try:
        return float(x)
    except Exception:
        return None


def safe_int(x: Any) -> Optional[int]:
    if x is None:
        return None
    try:
        return int(float(x))
    except Exception:
        return None


def parse_layer_from_path(p: Path) -> Optional[int]:
    # e.g. .../results_layer_26/...
    m = re.search(r"results_layer_(\d+)", str(p))
    return int(m.group(1)) if m else None


def parse_multiplier_from_path(p: Path) -> Optional[float]:
    # e.g. .../multiplier_-1.0/...
    m = re.search(r"multiplier_(-?\d+(?:\.\d+)?)", str(p))
    return float(m.group(1)) if m else None


def load_metrics(metrics_path: Path) -> Optional[Dict[str, Any]]:
    try:
        with metrics_path.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        return obj
    except Exception as e:
        print(f"[WARN] Failed to read {metrics_path}: {e}")
        return None


def collect_metrics(version_dir: Path) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []

    for metrics_path in version_dir.rglob("metrics.json"):
        obj = load_metrics(metrics_path)
        if obj is None:
            continue

        # layer/multiplier 可能在 json 里是字符串，也可能不全；路径里一定有
        layer = safe_int(obj.get("layer"))
        multiplier = safe_float(obj.get("multiplier"))

        if layer is None:
            layer = parse_layer_from_path(metrics_path)
        if multiplier is None:
            multiplier = parse_multiplier_from_path(metrics_path)

        if layer is None or multiplier is None:
            print(f"[WARN] Skip (cannot parse layer/multiplier): {metrics_path}")
            continue

        rows.append(
            {
                "version": obj.get("version", version_dir.name),
                "layer": layer,
                "multiplier": multiplier,
                "average_score": safe_float(obj.get("average_score")),
                "average_score_sp": safe_float(obj.get("average_score_sp")),
                "count": safe_int(obj.get("count")),
                "source_file": obj.get("source_file"),
                "metrics_path": str(metrics_path),
            }
        )

    if not rows:
        raise RuntimeError(f"No metrics.json found under: {version_dir}")

    df = pd.DataFrame(rows)
    # 去重：同一 layer+multiplier 只保留最新一条（以路径排序为准）
    df = df.sort_values(["layer", "multiplier", "metrics_path"]).drop_duplicates(
        subset=["layer", "multiplier"], keep="last"
    )
    return df


def pivot_metric(df: pd.DataFrame, metric_col: str) -> pd.DataFrame:
    if metric_col not in df.columns:
        raise ValueError(f"metric_col '{metric_col}' not in df columns: {list(df.columns)}")

    mat = df.pivot(index="layer", columns="multiplier", values=metric_col)
    mat = mat.sort_index(axis=0)  # layer
    mat = mat.sort_index(axis=1)  # multiplier
    return mat


def plot_heatmap(
    mat: pd.DataFrame,
    title: str,
    cbar_label: str,
    out_path: Path,
    cmap: str = "viridis",
    vmin: Optional[float] = None,
    vmax: Optional[float] = None,
    annotate: bool = False,
):
    fig, ax = plt.subplots(figsize=(14, 6))

    im = ax.imshow(
        mat.values,
        aspect="auto",
        interpolation="nearest",
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
    )

    # ticks
    ax.set_yticks(range(len(mat.index)))
    ax.set_yticklabels(mat.index.tolist())
    ax.set_xticks(range(len(mat.columns)))
    ax.set_xticklabels([str(x) for x in mat.columns.tolist()], rotation=45, ha="right")

    ax.set_xlabel("Multiplier")
    ax.set_ylabel("Layer")
    ax.set_title(title)

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label(cbar_label)

    if annotate:
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat.values[i, j]
                if pd.isna(val):
                    continue
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7, color="white")

    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    print(f"[OK] Saved: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--version_dir",
        type=str,
        default="v1_experiment_20251215",
        help="Path to version directory (e.g. v1_experiment_20251215)",
    )
    parser.add_argument(
        "--metric",
        type=str,
        default="average_score_sp",
        choices=["average_score", "average_score_sp"],
        help="Which metric to plot in the main heatmap",
    )
    parser.add_argument(
        "--out_dir",
        type=str,
        default=".",
        help="Output directory for png/csv",
    )
    parser.add_argument(
        "--annotate",
        action="store_true",
        help="Annotate each cell with numeric value (may be crowded)",
    )
    args = parser.parse_args()

    version_dir = Path(args.version_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df = collect_metrics(version_dir)
    df.to_csv(out_dir / "all_metrics.csv", index=False)
    print(f"[OK] Saved: {out_dir / 'all_metrics.csv'}")

    # 1) raw heatmap
    mat = pivot_metric(df, args.metric)
    plot_heatmap(
        mat=mat,
        title=f"Heatmap: {args.metric} (Layer × Multiplier) | {version_dir.name}",
        cbar_label=args.metric,
        out_path=out_dir / f"heatmap_{args.metric}.png",
        cmap="viridis",
        annotate=args.annotate,
    )

    # 2) delta heatmap vs baseline m=0
    if 0.0 in mat.columns:
        baseline = mat[0.0]
        delta = mat.sub(baseline, axis=0)

        # 用以 0 为中心的红蓝色图更直观
        vmax = float(pd.Series(delta.values.ravel()).dropna().abs().max()) if delta.size else None
        plot_heatmap(
            mat=delta,
            title=f"Δ Heatmap vs m=0: {args.metric} | {version_dir.name}",
            cbar_label=f"Δ {args.metric} (vs m=0)",
            out_path=out_dir / f"heatmap_delta_{args.metric}.png",
            cmap="coolwarm",
            vmin=-vmax if vmax is not None else None,
            vmax=vmax,
            annotate=args.annotate,
        )
    else:
        print("[WARN] No column multiplier=0.0 found, skip delta heatmap.")


if __name__ == "__main__":
    main()
