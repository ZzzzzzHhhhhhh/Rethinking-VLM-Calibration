#!/usr/bin/env python3
"""Convert calibration JSON files to the format used by TAMP and ATV.

Both loaders in the checked TAMP/ATV repositories expect ShareGPT4V-style
records:

    {
      "id": "...",
      "image": "dataset/images/example.jpg",
      "conversations": [
        {"from": "human", "value": "<image>\nQuestion"},
        {"from": "gpt", "value": "Answer"}
      ]
    }

The generated task split uses end-exclusive ranges because both loaders select
samples with ``np.arange(task_start_id, task_end_id)``.

The recommended ``--output-dir`` mode writes one independent data file and one
task-split file per input dataset, for example:

    mmbench_calibration_sharegpt4v.json
    mmbench_task_split.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence


IMAGE_TOKEN_RE = re.compile(r"<image>\s*", flags=re.IGNORECASE)


class ConversionError(RuntimeError):
    """Raised when an input record cannot be converted safely."""


@dataclass
class TaskStats:
    task: str
    input_path: Path
    input_count: int = 0
    output_count: int = 0
    missing_count: int = 0
    invalid_count: int = 0
    missing_examples: list[str] = field(default_factory=list)
    invalid_examples: list[str] = field(default_factory=list)
    start: int = 0
    end: int = 0


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert image calibration JSON files to the common ShareGPT4V "
            "format consumed by this checkout of TAMP and ATV."
        )
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more source JSON files. Each input becomes one task range.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Recommended: write each input dataset to its own automatically "
            "named data/task-split pair in this directory."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Legacy combined-mode ShareGPT4V JSON output.",
    )
    parser.add_argument(
        "--task-split-output",
        type=Path,
        help="Legacy combined-mode task_split.json output.",
    )
    parser.add_argument(
        "--image-root",
        required=True,
        type=Path,
        help=(
            "Directory passed later as --image_folder. Output image paths are "
            "made relative to this directory whenever possible."
        ),
    )
    parser.add_argument(
        "--task-name",
        help=(
            "Override the inferred task name. Valid only when exactly one input "
            "file is supplied."
        ),
    )
    parser.add_argument(
        "--path-map",
        action="append",
        default=[],
        metavar="TASK=IMAGE_DIR",
        help=(
            "Override a task's image directory. Relative directories are "
            "resolved under --image-root. May be repeated."
        ),
    )
    parser.add_argument(
        "--missing",
        choices=("error", "skip", "keep"),
        default="error",
        help=(
            "How to handle missing image files. 'error' is the safe default; "
            "'skip' omits them; 'keep' writes unresolved paths."
        ),
    )
    parser.add_argument(
        "--invalid",
        choices=("error", "skip"),
        default="error",
        help="How to handle records with no usable prompt or answer.",
    )
    parser.add_argument(
        "--default-question",
        default="Describe this image.",
        help="Question used for caption-only inputs such as CC3M.",
    )
    parser.add_argument(
        "--answer-list-policy",
        choices=("majority", "first", "join"),
        default="majority",
        help="How to reduce list-valued answers such as OK-VQA annotations.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate and report without writing output files.",
    )
    return parser.parse_args(argv)


def load_json_list(path: Path) -> list[Any]:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            data = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        raise ConversionError(f"Cannot read JSON file {path}: {exc}") from exc

    if not isinstance(data, list):
        raise ConversionError(
            f"{path} must contain a top-level JSON list, got {type(data).__name__}."
        )
    return data


def infer_task_name(path: Path, rows: Sequence[Any], override: str | None) -> str:
    if override:
        task = override.strip()
    else:
        task = ""
        for row in rows:
            if isinstance(row, dict) and row.get("dataset"):
                task = str(row["dataset"]).strip()
                break
        if not task:
            task = path.stem.split("_", 1)[0].strip()

    if not task:
        raise ConversionError(f"Could not infer a task name for {path}.")
    return task


def parse_path_maps(values: Iterable[str], image_root: Path) -> dict[str, Path]:
    mappings: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ConversionError(
                f"Invalid --path-map {value!r}; expected TASK=IMAGE_DIR."
            )
        task, raw_dir = value.split("=", 1)
        task = task.strip()
        raw_dir = raw_dir.strip()
        if not task or not raw_dir:
            raise ConversionError(
                f"Invalid --path-map {value!r}; task and directory are required."
            )
        directory = Path(raw_dir).expanduser()
        if not directory.is_absolute():
            directory = image_root / directory
        mappings[task] = directory
    return mappings


def clean_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def choose_list_answer(values: Sequence[Any], policy: str) -> str:
    answers = [clean_text(value) for value in values]
    answers = [answer for answer in answers if answer]
    if not answers:
        return ""
    if policy == "first":
        return answers[0]
    if policy == "join":
        return " | ".join(answers)

    normalized = [answer.casefold() for answer in answers]
    counts = Counter(normalized)
    best_count = max(counts.values())
    for answer, key in zip(answers, normalized):
        if counts[key] == best_count:
            return answer
    raise AssertionError("unreachable")


def choose_prompt(row: dict[str, Any], default_question: str) -> str:
    for key in ("question", "text_input", "prompt", "instruction"):
        prompt = clean_text(row.get(key))
        if prompt:
            return IMAGE_TOKEN_RE.sub("", prompt).strip()

    if clean_text(row.get("caption")):
        return default_question.strip()
    return ""


def choose_answer(row: dict[str, Any], list_policy: str) -> str:
    answer = row.get("answer")
    if isinstance(answer, list):
        selected = choose_list_answer(answer, list_policy)
        if selected:
            return selected
    else:
        selected = clean_text(answer)
        if selected:
            return selected

    for key in ("response", "output", "caption"):
        selected = clean_text(row.get(key))
        if selected:
            return selected
    return ""


def normalized_raw_image(value: Any) -> str:
    raw = clean_text(value).replace("\\", "/")
    while raw.startswith("./"):
        raw = raw[2:]
    return raw


def unique_paths(paths: Iterable[Path]) -> list[Path]:
    result: list[Path] = []
    seen: set[str] = set()
    for path in paths:
        key = str(path)
        if key not in seen:
            seen.add(key)
            result.append(path)
    return result


def output_image_reference(path: Path, image_root: Path) -> str:
    try:
        relative = path.resolve(strict=False).relative_to(
            image_root.resolve(strict=False)
        )
        return relative.as_posix()
    except ValueError:
        return path.resolve(strict=False).as_posix()


def resolve_image(
    raw_value: Any,
    *,
    task: str,
    input_dir: Path,
    image_root: Path,
    path_maps: dict[str, Path],
) -> tuple[str, bool, list[Path]]:
    raw_text = normalized_raw_image(raw_value)
    if not raw_text:
        return "", False, []

    raw_path = Path(raw_text)
    if raw_path.is_absolute():
        candidates = [raw_path]
    else:
        candidates: list[Path] = []
        if task in path_maps:
            candidates.append(path_maps[task] / raw_path)

        raw_parts = raw_path.parts
        already_task_relative = bool(raw_parts) and raw_parts[0].casefold() == task.casefold()
        if already_task_relative:
            candidates.append(image_root / raw_path)

        candidates.extend(
            [
                image_root / task / raw_path,
                image_root / task / "images" / raw_path,
                image_root / raw_path,
                input_dir / task / raw_path,
                input_dir / task / "images" / raw_path,
                input_dir / raw_path,
            ]
        )
        candidates = unique_paths(candidates)

    for candidate in candidates:
        if candidate.is_file():
            return output_image_reference(candidate, image_root), True, candidates

    if raw_path.is_absolute():
        expected = raw_path
    elif task in path_maps:
        expected = path_maps[task] / raw_path
    elif raw_path.parts and raw_path.parts[0].casefold() == task.casefold():
        expected = image_root / raw_path
    elif len(raw_path.parts) > 1:
        expected = image_root / task / raw_path
    else:
        expected = image_root / task / "images" / raw_path

    return output_image_reference(expected, image_root), False, candidates


def record_identifier(row: dict[str, Any], task: str, index: int) -> Any:
    for key in ("id", "question_id"):
        if row.get(key) is not None:
            return row[key]
    return f"{task}_{index:06d}"


def invalid_record_message(path: Path, index: int, reason: str) -> str:
    return f"{path}[{index}]: {reason}"


def convert_task(
    *,
    input_path: Path,
    rows: Sequence[Any],
    task: str,
    image_root: Path,
    path_maps: dict[str, Path],
    args: argparse.Namespace,
    output_start: int,
) -> tuple[list[dict[str, Any]], TaskStats]:
    output: list[dict[str, Any]] = []
    stats = TaskStats(
        task=task,
        input_path=input_path,
        input_count=len(rows),
        start=output_start,
    )

    for index, raw_row in enumerate(rows):
        if not isinstance(raw_row, dict):
            message = invalid_record_message(
                input_path,
                index,
                "record is not an object; text-only corpora are not ATV-compatible",
            )
            stats.invalid_count += 1
            if len(stats.invalid_examples) < 5:
                stats.invalid_examples.append(message)
            continue

        if not clean_text(raw_row.get("image")):
            message = invalid_record_message(
                input_path,
                index,
                "missing image; the common TAMP/ATV format requires an image",
            )
            stats.invalid_count += 1
            if len(stats.invalid_examples) < 5:
                stats.invalid_examples.append(message)
            continue

        prompt = choose_prompt(raw_row, args.default_question)
        answer = choose_answer(raw_row, args.answer_list_policy)
        if not prompt or not answer:
            missing_fields = []
            if not prompt:
                missing_fields.append("prompt")
            if not answer:
                missing_fields.append("answer")
            message = invalid_record_message(
                input_path,
                index,
                f"no usable {'/'.join(missing_fields)}",
            )
            stats.invalid_count += 1
            if len(stats.invalid_examples) < 5:
                stats.invalid_examples.append(message)
            continue

        image_ref, exists, _ = resolve_image(
            raw_row["image"],
            task=task,
            input_dir=input_path.parent,
            image_root=image_root,
            path_maps=path_maps,
        )
        if not exists:
            stats.missing_count += 1
            if len(stats.missing_examples) < 5:
                stats.missing_examples.append(
                    f"{input_path}[{index}]: {image_ref}"
                )
            if args.missing in ("error", "skip"):
                continue

        output.append(
            {
                "id": record_identifier(raw_row, task, index),
                "image": image_ref,
                "conversations": [
                    {
                        "from": "human",
                        "value": f"<image>\n{prompt}",
                    },
                    {
                        "from": "gpt",
                        "value": answer,
                    },
                ],
            }
        )

    stats.output_count = len(output)
    stats.end = stats.start + stats.output_count
    return output, stats


def atomic_json_dump(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temp_path = Path(handle.name)
    temp_path.replace(path)


def safe_file_stem(task: str) -> str:
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", task).strip("._-")
    if not stem:
        raise ConversionError(
            f"Task name {task!r} cannot be converted into a safe file name."
        )
    return stem


def report(stats_list: Sequence[TaskStats]) -> None:
    for stats in stats_list:
        print(
            f"[{stats.task}] input={stats.input_count} "
            f"converted={stats.output_count} missing={stats.missing_count} "
            f"invalid={stats.invalid_count} range=[{stats.start},{stats.end})"
        )
        for example in stats.missing_examples:
            print(f"  missing: {example}")
        for example in stats.invalid_examples:
            print(f"  invalid: {example}")


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.task_name and len(args.inputs) != 1:
        raise ConversionError("--task-name can only be used with one input file.")

    separate_mode = args.output_dir is not None
    if separate_mode:
        if args.output is not None or args.task_split_output is not None:
            raise ConversionError(
                "--output-dir cannot be combined with --output or "
                "--task-split-output."
            )
        output_dir = args.output_dir.expanduser().resolve(strict=False)
    else:
        if args.output is None or args.task_split_output is None:
            raise ConversionError(
                "Use --output-dir for one output per dataset, or provide both "
                "--output and --task-split-output for legacy combined mode."
            )
        output_dir = None

    image_root = args.image_root.expanduser().resolve(strict=False)
    path_maps = parse_path_maps(args.path_map, image_root)

    all_output: list[dict[str, Any]] = []
    combined_task_split: dict[str, list[int]] = {}
    converted_tasks: dict[str, list[dict[str, Any]]] = {}
    stats_list: list[TaskStats] = []
    output_paths: dict[str, tuple[Path, Path]] = {}
    used_output_paths: set[Path] = set()

    for input_arg in args.inputs:
        input_path = input_arg.expanduser().resolve(strict=False)
        rows = load_json_list(input_path)
        task = infer_task_name(input_path, rows, args.task_name)
        if task in converted_tasks:
            raise ConversionError(
                f"Duplicate task name {task!r}; use one input per task or rename it."
            )

        output_start = 0 if separate_mode else len(all_output)
        converted, stats = convert_task(
            input_path=input_path,
            rows=rows,
            task=task,
            image_root=image_root,
            path_maps=path_maps,
            args=args,
            output_start=output_start,
        )
        converted_tasks[task] = converted
        stats_list.append(stats)

        if separate_mode:
            stem = safe_file_stem(task)
            data_path = output_dir / f"{stem}_calibration_sharegpt4v.json"
            split_path = output_dir / f"{stem}_task_split.json"
            if data_path in used_output_paths or split_path in used_output_paths:
                raise ConversionError(
                    f"Task {task!r} would overwrite another task's output."
                )
            used_output_paths.update((data_path, split_path))
            output_paths[task] = (data_path, split_path)
        else:
            all_output.extend(converted)
            if converted:
                combined_task_split[task] = [stats.start, stats.end]

    has_invalid_error = args.invalid == "error" and any(
        stats.invalid_count for stats in stats_list
    )
    has_missing_error = args.missing == "error" and any(
        stats.missing_count for stats in stats_list
    )

    report(stats_list)
    if has_invalid_error or has_missing_error:
        reasons = []
        if has_missing_error:
            reasons.append("missing images")
        if has_invalid_error:
            reasons.append("invalid records")
        raise ConversionError(
            "Conversion aborted because of "
            + " and ".join(reasons)
            + ". Use --missing skip/keep or --invalid skip only if intentional."
        )

    if not any(converted_tasks.values()):
        raise ConversionError("No records were converted.")

    if not args.dry_run:
        if separate_mode:
            for task, converted in converted_tasks.items():
                if not converted:
                    continue
                data_path, split_path = output_paths[task]
                atomic_json_dump(data_path, converted)
                atomic_json_dump(split_path, {task: [0, len(converted)]})
                print(f"[{task}] wrote data:       {data_path}")
                print(f"[{task}] wrote task split: {split_path}")
        else:
            atomic_json_dump(args.output, all_output)
            atomic_json_dump(args.task_split_output, combined_task_split)
            print(f"Wrote combined data:       {args.output}")
            print(f"Wrote combined task split: {args.task_split_output}")
        print(f"Use image folder: {image_root}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except ConversionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(2)
