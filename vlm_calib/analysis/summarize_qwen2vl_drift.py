#!/usr/bin/env python3
"""Validate, summarize, and visualize the 18-group Qwen2-VL matrix."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple


METHODS = ("atv", "tamp")
CALIBRATIONS = ("mmbench", "mmmu", "okvqa")
ANALYSIS_SOURCES = ("mmbench", "mmmu", "okvqa")
TOKEN_GROUPS = ("visual", "prompt", "answer")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    return parser.parse_args()


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    if not rows:
        raise RuntimeError(f"Refusing to write empty CSV: {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def group_path(root: Path, method: str, calibration: str, source: str) -> Path:
    return root / method / f"calibration_{calibration}" / f"analysis_{source}"


def validate_group(
    root: Path, method: str, calibration: str, source: str
) -> Tuple[Dict[str, Any], List[Dict[str, str]]]:
    path = group_path(root, method, calibration, source)
    required = (
        "summary.json",
        "selected_samples.json",
        "per_layer_similarity_to_dense.csv",
        "per_layer_similarity_rel_l2.png",
        "per_layer_similarity_cosine.png",
    )
    for filename in required:
        candidate = path / filename
        if not candidate.is_file() or candidate.stat().st_size == 0:
            raise FileNotFoundError(candidate)

    summary = read_json(path / "summary.json")
    samples = read_json(path / "selected_samples.json")
    rows = read_csv(path / "per_layer_similarity_to_dense.csv")
    if summary["num_samples"] != 32 or len(samples) != 32:
        raise RuntimeError(f"{path}: expected 32 samples.")
    if summary["num_language_layers"] != 28 or len(rows) != 168:
        raise RuntimeError(f"{path}: expected 28 layers and 168 CSV rows.")
    if set(row["model"] for row in rows) != {"joint", "separate"}:
        raise RuntimeError(f"{path}: bad model labels.")
    if set(row["token_group"] for row in rows) != set(TOKEN_GROUPS):
        raise RuntimeError(f"{path}: bad token groups.")
    for model in ("joint", "separate"):
        for token_group in TOKEN_GROUPS:
            selected = [
                row
                for row in rows
                if row["model"] == model and row["token_group"] == token_group
            ]
            if sorted(int(row["block"]) for row in selected) != list(range(28)):
                raise RuntimeError(
                    f"{path}: incomplete layers for {model}/{token_group}."
                )
    for row in rows:
        for key, value in row.items():
            if key.endswith("_mean") or key.endswith("_median"):
                if not math.isfinite(float(value)):
                    raise RuntimeError(f"{path}: non-finite {key}={value}.")
    return summary, rows


def summarize_group(
    method: str,
    calibration: str,
    source: str,
    summary: Mapping[str, Any],
    rows: Sequence[Mapping[str, str]],
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "method": method,
        "calibration": calibration,
        "analysis_source": source,
        "num_samples": summary["num_samples"],
        "num_layers": summary["num_language_layers"],
        "joint_model": summary["models"]["joint"],
        "separate_model": summary["models"]["separate"],
    }
    total_joint_wins = 0
    total_separate_wins = 0
    for token_group in TOKEN_GROUPS:
        by_model: Dict[str, Dict[int, float]] = {}
        for model in ("joint", "separate"):
            selected = [
                row
                for row in rows
                if row["model"] == model and row["token_group"] == token_group
            ]
            by_model[model] = {
                int(row["block"]): float(row["rel_l2_mean"]) for row in selected
            }
            result[f"{model}_{token_group}_rel_l2"] = mean(
                list(by_model[model].values())
            )
        joint_wins = sum(
            by_model["joint"][layer] < by_model["separate"][layer]
            for layer in range(28)
        )
        separate_wins = sum(
            by_model["separate"][layer] < by_model["joint"][layer]
            for layer in range(28)
        )
        result[f"{token_group}_joint_wins"] = joint_wins
        result[f"{token_group}_separate_wins"] = separate_wins
        result[f"{token_group}_delta_separate_minus_joint"] = (
            result[f"separate_{token_group}_rel_l2"]
            - result[f"joint_{token_group}_rel_l2"]
        )
        total_joint_wins += joint_wins
        total_separate_wins += separate_wins
    result["joint_total_layer_group_wins"] = total_joint_wins
    result["separate_total_layer_group_wins"] = total_separate_wins
    result["dominant_model"] = (
        "joint"
        if total_joint_wins > total_separate_wins
        else "separate"
        if total_separate_wins > total_joint_wins
        else "tie"
    )
    return result


def setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_overview(root: Path, summary_rows: Sequence[Mapping[str, Any]]) -> None:
    plt = setup_matplotlib()
    labels = [
        f"{row['method'].upper()}\nC:{row['calibration']}\nA:{row['analysis_source']}"
        for row in summary_rows
    ]
    x = list(range(len(summary_rows)))
    width = 0.38
    fig, axes = plt.subplots(3, 1, figsize=(22, 15), sharex=True)
    for axis, token_group in zip(axes, TOKEN_GROUPS):
        joint = [row[f"joint_{token_group}_rel_l2"] for row in summary_rows]
        separate = [row[f"separate_{token_group}_rel_l2"] for row in summary_rows]
        axis.bar(
            [value - width / 2 for value in x],
            joint,
            width,
            color="#E45756",
            label="joint",
        )
        axis.bar(
            [value + width / 2 for value in x],
            separate,
            width,
            color="#54A24B",
            label="separate/factorized",
        )
        axis.set_ylabel(f"{token_group}\nrelative L2")
        axis.grid(True, axis="y", alpha=0.25)
        axis.legend()
    axes[-1].set_xticks(x, labels, rotation=35, ha="right")
    fig.suptitle(
        "Qwen2-VL-7B activation drift to dense: ATV/TAMP 18-group matrix\n"
        "C = pruning calibration; A = activation-analysis source; lower is closer",
        fontsize=15,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(root / "matrix_mean_rel_l2_overview.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 7), squeeze=False)
    row_labels = [
        f"{method.upper()} / {calibration}"
        for method in METHODS
        for calibration in CALIBRATIONS
    ]
    for column, token_group in enumerate(TOKEN_GROUPS):
        matrix = []
        for method in METHODS:
            for calibration in CALIBRATIONS:
                row_values = []
                for source in ANALYSIS_SOURCES:
                    match = next(
                        row
                        for row in summary_rows
                        if row["method"] == method
                        and row["calibration"] == calibration
                        and row["analysis_source"] == source
                    )
                    row_values.append(
                        match[f"{token_group}_delta_separate_minus_joint"]
                    )
                matrix.append(row_values)
        image = axes[0][column].imshow(matrix, cmap="RdYlGn", aspect="auto")
        axes[0][column].set_title(
            f"{token_group}: separate − joint relative L2\n"
            "positive (green) = joint closer"
        )
        axes[0][column].set_xticks(
            range(3), [source.upper() for source in ANALYSIS_SOURCES]
        )
        axes[0][column].set_yticks(range(6), row_labels)
        for row_index, values in enumerate(matrix):
            for source_index, value in enumerate(values):
                axes[0][column].text(
                    source_index,
                    row_index,
                    f"{value:+.4f}",
                    ha="center",
                    va="center",
                    fontsize=9,
                )
        fig.colorbar(image, ax=axes[0][column], shrink=0.75)
    fig.suptitle("Joint advantage matrix across all 18 groups", fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(root / "matrix_joint_advantage_heatmap.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    root = Path(args.root).resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    summary_rows: List[Dict[str, Any]] = []
    all_layer_rows: List[Dict[str, Any]] = []
    for method in METHODS:
        for calibration in CALIBRATIONS:
            for source in ANALYSIS_SOURCES:
                summary, rows = validate_group(root, method, calibration, source)
                summary_rows.append(
                    summarize_group(
                        method, calibration, source, summary, rows
                    )
                )
                for row in rows:
                    all_layer_rows.append(
                        {
                            "method": method,
                            "calibration": calibration,
                            "analysis_source": source,
                            **row,
                        }
                    )

    write_csv(root / "matrix_summary.csv", summary_rows)
    write_csv(root / "all_per_layer_similarity.csv", all_layer_rows)
    with (root / "matrix_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary_rows, handle, ensure_ascii=False, indent=2)
    plot_overview(root, summary_rows)

    joint_dominant = sum(row["dominant_model"] == "joint" for row in summary_rows)
    separate_dominant = sum(
        row["dominant_model"] == "separate" for row in summary_rows
    )
    tie = len(summary_rows) - joint_dominant - separate_dominant
    readme = f"""# Qwen2-VL-7B ATV/TAMP activation-similarity matrix

This package contains 18 pairwise groups:

- methods: ATV, TAMP;
- pruning calibration sources: MMBench, MMMU, OKVQA;
- activation-analysis sources: MMBench, MMMU, OKVQA;
- each group compares its corresponding multimodal joint checkpoint with its
  text/factorized separate checkpoint against the same dense Qwen2-VL-7B model.

Each group uses the first 32 deterministic samples from the corresponding
`calibration_sharegpt4v` analysis source. Qwen model forwards use BF16/SDPA;
relative-L2, cosine, and centered-cosine metrics use FP32. The sequence is split
into visual placeholders, non-visual prompt positions, and causal
teacher-forced answer positions.

Validated totals:

- groups: {len(summary_rows)};
- pruned model passes represented: {len(summary_rows) * 2};
- per-layer rows: {len(all_layer_rows)};
- joint-dominant groups by layer-group wins: {joint_dominant};
- separate-dominant groups by layer-group wins: {separate_dominant};
- ties: {tie}.

Top-level files:

- `matrix_summary.csv/json`: one row per group;
- `all_per_layer_similarity.csv`: all 3,024 layer/token-group rows;
- `matrix_mean_rel_l2_overview.png`: joint/separate mean curves summarized as bars;
- `matrix_joint_advantage_heatmap.png`: separate-minus-joint relative-L2 deltas;
- `atv/` and `tamp/`: complete per-group CSV, PNG, sample manifest, and summary;
- `logs/`: one full log per group.
"""
    (root / "README.md").write_text(readme, encoding="utf-8")

    manifest_rows: List[Dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and path.name != "SHA256SUMS":
            manifest_rows.append(
                {
                    "path": str(path.relative_to(root)),
                    "bytes": path.stat().st_size,
                    "sha256": sha256(path),
                }
            )
    write_csv(root / "file_manifest.csv", manifest_rows)
    with (root / "SHA256SUMS").open("w", encoding="utf-8") as handle:
        for row in manifest_rows:
            handle.write(f"{row['sha256']}  {row['path']}\n")

    print(
        json.dumps(
            {
                "groups": len(summary_rows),
                "pruned_model_passes": len(summary_rows) * 2,
                "per_layer_rows": len(all_layer_rows),
                "joint_dominant": joint_dominant,
                "separate_dominant": separate_dominant,
                "ties": tie,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
