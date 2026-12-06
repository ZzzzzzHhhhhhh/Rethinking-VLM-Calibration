"""Read-only inventory and grouping feasibility; outputs only identity evidence."""
import json
from pathlib import Path
import sys
import disjoint_eval as d
import partition_core as p


def read_sources(root):
    root = Path(root)
    import pyarrow.parquet as pq
    mmbench = root/'project/Tamp/MMBench_eval/en/dev-00000-of-00001.parquet'
    rows = pq.read_table(mmbench).to_pylist()
    yield 'mmbench', [mmbench], rows, [root/'mfs']
    math_root = root/'project/Tamp/MathVista_raw_full_backup_1000'
    files = sorted((math_root/'data').glob('testmini-*.parquet'))
    if not files:
        math_root = root/'project/Tamp/MathVista_raw'
        files = sorted((math_root/'data').glob('testmini-*.parquet'))
    d.require(files, 'full MathVista testmini parquet missing')
    rows = [row for f in files for row in pq.read_table(f).to_pylist()]
    d.require(len(rows) == 1000, 'MathVista must start from the full original 1000, not a historical filtered subset')
    yield 'mathvista', files, rows, [math_root, root/'mfs/mathvista']


def identities(rows, source, roots):
    result = []
    for row in rows:
        visuals = [row['decoded_image']] if row.get('decoded_image') is not None else None
        ident = d.identity(row, source, roots, visuals)
        d.require_qa_identity(ident)
        d.require(any(k.startswith('rgb:') for k in ident['keys']), 'missing actual image identity')
        result.append(ident)
    return result


if __name__ == '__main__':
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=False)
    summary = {}
    for source, files, rows, roots in read_sources(sys.argv[1]):
        part = p.split(identities(rows, source, roots), source)
        d.write_new(out/(source+'.json'), part)
        summary[source] = {k:part[k] for k in ('original_count','group_count','pool_group_count','eval_group_count','remaining_exact_overlap')}
        summary[source].update(pool_rows=len(part['pool_indices']), eval_rows=len(part['eval_indices']),
                               inputs=[{'path':str(f),'sha256':d.file_sha(f)} for f in files])
        try:
            draw = p.sample(part)
            summary[source]['calibration_128_ready'] = True
        except RuntimeError as exc:
            summary[source]['calibration_128_ready'] = False
            summary[source]['reason'] = str(exc)
        print(json.dumps({source:summary[source]}), flush=True)
    d.write_new(out/'summary.json', summary)
