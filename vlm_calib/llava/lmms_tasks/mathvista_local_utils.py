"""Compatibility imports: full heldout MathVista, not the old MC subset."""
from full_eval_policy import partition_path
partition_path()
from mathvista_scoring import prompt as mathvista_doc_to_text
from mathvista_lmms import (visual as mathvista_doc_to_visual,
    process_results as mathvista_process_results,
    aggregate_results as mathvista_aggregate_results,
    aggregate_submission as mathvista_aggregate_submission)
