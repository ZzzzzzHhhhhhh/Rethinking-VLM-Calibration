#!/usr/bin/env python3
import argparse
import json
import os
import tempfile
from collections import Counter
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build a local lmms-eval OK-VQA val2014 JSONL file."
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=Path(
            "data/okvqa/"
            "OpenEnded_mscoco_val2014_questions.json"
        ),
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path(
            "data/okvqa/"
            "mscoco_val2014_annotations.json"
        ),
    )
    parser.add_argument(
        "--image-dir",
        type=Path,
        default=Path("data/okvqa/val2014"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "data/okvqa/"
            "okvqa_val2014_local.jsonl"
        ),
    )
    return parser.parse_args()


def load_items(path, key):
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    items = value.get(key)
    if not isinstance(items, list):
        raise ValueError(f"{path}: missing list field {key!r}")
    return items


def majority_answer(answers):
    normalized = [str(answer).strip() for answer in answers if str(answer).strip()]
    if not normalized:
        return ""
    counts = Counter(answer.casefold() for answer in normalized)
    best = max(counts.values())
    return next(answer for answer in normalized if counts[answer.casefold()] == best)


def main():
    args = parse_args()
    questions = load_items(args.questions, "questions")
    annotations = load_items(args.annotations, "annotations")
    annotations_by_id = {
        int(annotation["question_id"]): annotation for annotation in annotations
    }

    if len(questions) != 5046 or len(annotations_by_id) != 5046:
        raise ValueError(
            "Expected 5,046 OK-VQA val2014 questions and annotations, got "
            f"{len(questions)} and {len(annotations_by_id)}"
        )

    rows = []
    missing_images = []
    for question in questions:
        question_id = int(question["question_id"])
        annotation = annotations_by_id.get(question_id)
        if annotation is None:
            raise ValueError(f"Missing annotation for question {question_id}")
        if int(annotation["image_id"]) != int(question["image_id"]):
            raise ValueError(f"Image ID mismatch for question {question_id}")

        image_id = int(question["image_id"])
        image_path = (
            args.image_dir / f"COCO_val2014_{image_id:012d}.jpg"
        ).resolve()
        if not image_path.is_file():
            missing_images.append(str(image_path))

        answers = [
            answer["answer"]
            for answer in annotation.get("answers", [])
            if isinstance(answer, dict) and answer.get("answer") is not None
        ]
        if len(answers) != 10:
            raise ValueError(
                f"Question {question_id} has {len(answers)} answers, expected 10"
            )

        rows.append(
            {
                "question_id": question_id,
                "image_id": image_id,
                "image": str(image_path),
                "question": str(question["question"]).strip(),
                "answers": answers,
                "answer": majority_answer(answers),
                "question_type": annotation.get("question_type", ""),
                "answer_type": annotation.get("answer_type", ""),
            }
        )

    if missing_images:
        preview = "\n".join(missing_images[:10])
        raise FileNotFoundError(
            f"{len(missing_images)} OK-VQA images are missing:\n{preview}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=args.output.parent,
        prefix=f".{args.output.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    os.replace(temp_path, args.output)
    print(f"Wrote {len(rows)} OK-VQA val2014 records to {args.output}")


if __name__ == "__main__":
    main()
