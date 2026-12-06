import json

import pandas as pd

from lmms_eval.tasks._task_utils.file_utils import generate_submission_file
from lmms_eval.tasks.mmbench.mmbench_evals import MMBench_Evaluator


evaluator = MMBench_Evaluator(sys_prompt="There are several options:")


def mmbench_doc_to_visual(doc):
    return [doc["image"].convert("RGB")]


def mmbench_doc_to_text(doc, lmms_eval_specific_kwargs=None):
    options_prompt, _ = evaluator.create_options_prompt(doc, ["A", "B", "C", "D", "E"])
    hint = doc.get("hint")
    if pd.notna(hint) and hint != "nan":
        prompt = f"{hint} {doc['question']} {options_prompt}"
    else:
        prompt = f"{doc['question']} {options_prompt}"
    if lmms_eval_specific_kwargs:
        prompt += f"\n{lmms_eval_specific_kwargs['post_prompt']}"
    return prompt


def _record(doc, prediction):
    result = {
        "index": doc["index"],
        "question": doc["question"],
        "answer": doc["answer"],
        "prediction": prediction.strip(),
        "hint": doc["hint"],
        "source": doc["source"],
        "split": doc["split"],
        "category": doc["category"],
        "L2-category": doc["L2-category"],
    }
    for choice in "ABCDE":
        result[choice] = doc.get(choice, "nan")
    return result


def mmbench_process_results(doc, results):
    record = _record(doc, results[0])
    return {
        "exact_match_score": record,
        "submission": record,
    }


def _infer_choice(row):
    choices = evaluator.build_choices(row)
    return evaluator.can_infer(str(row["prediction"]), choices)


def mmbench_aggregate_dev_results_exact(results, args):
    data = pd.DataFrame(results).sort_values("index")
    data["parsed_prediction"] = data.apply(_infer_choice, axis=1)
    main = data[data["index"] < 1_000_000].copy()

    hits = []
    for index in main["index"]:
        variants = data[data["index"] % 1_000_000 == index]
        hits.append(
            int(
                all(
                    parsed is not False and parsed == answer
                    for parsed, answer in zip(
                        variants["parsed_prediction"], variants["answer"]
                    )
                )
            )
        )
    main["hit"] = hits

    overall = float(main["hit"].mean())
    category = main.groupby("category")["hit"].mean().to_dict()
    l2_category = main.groupby("L2-category")["hit"].mean().to_dict()
    details = {
        "overall_acc": overall,
        "category_acc": category,
        "l2_category_acc": l2_category,
        "scoring": "local_exact_choice_no_api",
    }
    output_file = generate_submission_file(
        "mmbench_en_dev_local_results.json", args
    )
    with open(output_file, "w", encoding="utf-8") as handle:
        json.dump(details, handle, ensure_ascii=False, indent=2)
    return overall * 100


def mmbench_aggregate_dev_results_submission(results, args):
    output_file = generate_submission_file(
        "mmbench_en_dev_local_results.xlsx", args
    )
    pd.DataFrame(results).to_excel(output_file, index=False)
