"""Mandatory new-run partition policy; never rewrites historical manifests."""
import hashlib
import os
from pathlib import Path

PARTITION_SHA = 'fafd42e1a420af2c81ccbc0af81ad532bf9cdb2cf8d39b4e74f8da91d1b161db'


def partition_path():
    explicit = os.environ.get('CALIBRATION_PARTITION_MANIFEST')
    if explicit:
        candidates = [Path(explicit)]
    else:
        candidates = []
        for parent in Path(__file__).resolve().parents:
            candidates += [parent/'mfs/calibration_partitions_20261202_v2/partitions.json',
                           parent/'dataset_partition_upgrade_20261202/data_v2/partitions.json']
    for path in candidates:
        if path.is_file():
            if hashlib.sha256(path.read_bytes()).hexdigest() != PARTITION_SHA:
                raise RuntimeError('FULL_EVAL: unexpected partition file SHA; audit a new protocol explicitly')
            os.environ['CALIBRATION_PARTITION_MANIFEST'] = str(path)
            return path
    raise RuntimeError('FULL_EVAL: fixed 20/80 partition manifest is required; set CALIBRATION_PARTITION_MANIFEST')


def parent_file(source):
    root = partition_path().parent
    path = root/'evaluation'/(source+'_parent.parquet')
    # partition_core verifies the sealed manifest. Check the actual loader input
    # bytes as well; never silently fall back to the old 540-row subset.
    import json
    manifest = json.loads((root/'partitions.json').read_text())
    expected = manifest['files']['evaluation/'+source+'_parent.parquet']
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8*1024*1024), b''):
            h.update(block)
    if h.hexdigest() != expected:
        raise RuntimeError('FULL_EVAL: source parquet hash differs: '+str(path))
    return path


def install_task_loader(task_class):
    """Route both current and compatibility task names to the complete parent."""
    original = task_class.download
    if getattr(original, '_fixed_full_eval', False):
        return
    def download(self, *args, **kwargs):
        task = str(self.config.task).lower()
        source = next((s for s in ('mmbench', 'mathvista') if s in task), None)
        if source:
            path = parent_file(source)
            split = self.config.test_split or self.config.validation_split
            self.config.dataset_path = 'parquet'
            self.config.dataset_name = None
            self.DATASET_PATH = 'parquet'
            self.DATASET_NAME = None
            self.config.process_docs = None
            if getattr(self.config, 'num_fewshot', 0) not in (None, 0):
                raise RuntimeError('FULL_EVAL: fixed heldout tasks must remain zero-shot')
            self.config.dataset_kwargs = {'data_files': {split: str(path)}}
            # download receives dataset kwargs as arguments in installed lmms.
            args = ()
            kwargs = {'dataset_kwargs': self.config.dataset_kwargs}
            if source == 'mathvista':
                from mathvista_scoring import prompt
                from mathvista_lmms import process_results, aggregate_results, aggregate_submission, visual
                self.config.doc_to_text = prompt
                self.config.doc_to_visual = visual
                self.config.process_results = process_results
                self.config.metric_list = [
                    {'metric': 'exact_match_score', 'aggregation': aggregate_results, 'higher_is_better': True},
                    {'metric': 'submission', 'aggregation': aggregate_submission, 'higher_is_better': True}]
                self._prepare_metric_and_aggregation()
        return original(self, *args, **kwargs)
    download._fixed_full_eval = True
    task_class.download = download


def filter_prepared(records, source, previous, directory):
    """Intersect a Qwen3 prepared union with the entire fixed 80% pool."""
    from partition_core import load, EvalPartition, keys
    from disjoint_eval import identity
    part = load(partition_path())['sources'].get(source)
    if part is None:
        return previous
    check = EvalPartition(part)
    identities = [identity(dict(r, **r['isolation_document']),source,[directory]) for r in records]
    check.check_complete_parent(identities)
    for ident in identities:
        check.check(ident)
    ban = {i for i,ident in enumerate(identities) if keys(ident) & check.pool}
    kept=[];excluded=list(previous['excluded'])
    for item in previous['retained']:
        if item['row_index'] in ban:
            excluded.append(dict(item,matched_calibration={'fixed_20pct_pool':True}))
        else:
            kept.append(item)
    if not kept:
        raise RuntimeError('FULL_EVAL: empty prepared holdout')
    return dict(previous,retained=kept,excluded=sorted(excluded,key=lambda r:r['row_index']),
        retained_count=len(kept),excluded_count=len(excluded),fixed_partition=check.receipt(),
        scored_base_groups=len({int(r['dataset_id'])%1000000 for r in kept}) if source=='mmbench' else None)
