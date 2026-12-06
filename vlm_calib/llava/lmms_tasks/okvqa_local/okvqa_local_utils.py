from PIL import Image

from lmms_eval.tasks.ok_vqa.utils import (
    ok_vqa_aggregate_submissions,
    ok_vqa_doc_to_text,
    ok_vqa_process_results,
)


def ok_vqa_local_doc_to_visual(doc):
    with Image.open(doc["image"]) as image:
        return [image.convert("RGB")]
