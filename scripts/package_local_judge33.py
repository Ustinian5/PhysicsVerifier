"""Build the portable fixed33 scorer from the same functions used on the server."""
import inspect
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from rule_framework import verified_resume as vr
from scripts import (gpt_oss_harmony_transport as transport, local_judge33_gold as gold,
                     local_judge33_panel as panel, run_gpt_oss_selfcheck as codec,
                     run_local_judge33 as job, score_local_judge33 as score,
                     run_qwen30b_step_checks as check, serve_fixed_date_vllm as server,
                     run_judge33_entailment as extra, judge33_fallback as fallback)

ROOT = gold.ROOT
ARCHIVE = ROOT / "fixed33-local-judge.zip"
SECONDARY = ROOT.parent / extra.NAME
require = job.require


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(',', ':')) + '\n',
                    encoding='utf8')


def module(folder, filename, preamble, functions):
    code = ['"""Generated from the frozen PhysicsVerifier implementation."""',
            'from __future__ import annotations', preamble.strip(), '']
    for func in functions:
        code += [inspect.getsource(func), '']
    (folder / (filename+'.py')).write_text('\n'.join(code), encoding='utf8')


def extract(folder):
    """No project checkout, local paths, server credentials or network imports in the replay path."""
    pkg = folder / 'frozen'
    pkg.mkdir()
    (pkg / '__init__.py').touch()
    module(pkg, 'utils', 'import json, hashlib', [vr.digest, job.require])
    m = job.step_match.location
    module(pkg, 'location', 'import re', [m.occurrences, m.normalize, m.locate_all, m.source_span,
                                         m.overlap, m.assign, m.rates, m.unresolved_overlaps])
    m = job.step_match
    module(pkg, 'step_match', 'from . import location', [m.validate, m.reviewed, m.score_row, m.summarize])
    m = job.lines.original
    module(pkg, 'original', 'from . import step_match as MATCH\nfrom .utils import require',
           [m.selected_span, m.score_row])
    m = job.lines
    module(pkg, 'lines', f'import json\nfrom . import original\nVERSION={m.VERSION!r}\nINSTRUCTION={m.INSTRUCTION!r}',
           [m.messages, m.validate])
    m = extra.entail
    module(pkg, 'entail', f'import json, re\nfrom . import lines\nVERSION={m.VERSION!r}\nPROMPT={m.PROMPT!r}',
           [m.sentences, m.criteria, m.messages, m.check, m.validate])
    m = job.step_judge_release
    module(pkg, 'release', f'from collections import Counter\nfrom .utils import require\n'
           f'FAILURES={m.FAILURES!r}\nPOLICY={m.POLICY!r}', [job.backend.counts, m.assess])
    module(pkg, 'runbook', f'''from . import step_match, lines, release as step_judge_release, release as backend
from .utils import require, digest
ARMS = {job.ARMS!r}
METHODS = {job.METHODS!r}
SEED = {job.SEED}''', [job.messages, job.jobs, job.schedule, job.grade, job.fallback, fallback.combine])
    module(pkg, 'fallback', 'from . import analysis as scoring\nfrom .utils import digest\nfrom .runbook import combine',
           [fallback.paired])
    module(pkg, 'analysis', f'''import numpy as np
from collections import Counter
from . import runbook, utils as audit
UNCERTAIN_SCOPES = {score.UNCERTAIN_SCOPES!r}
from .utils import require''', [score.targets, score.outcome, score.panel_counts, score.interval,
                                 score.concordance, score.rel_scores, score.analyze,
                                 score.shared_roots, score.exploration])
    # The paired counts are integers. Avoid mixed float/int BLAS on Apple Accelerate.
    path = pkg / 'analysis.py'
    term = 'weight@np.bincount(papers,weights=diff,minlength=n)'
    require(path.read_text().count(term)==1, 'Unknown paired estimator')
    path.write_text(path.read_text().replace(term, term+'.astype(np.int64)'), encoding='utf8')
    module(pkg, 'codec', '''import json, re
from typing import Any
LAST_JSON_REPAIRS = []''', [codec.canonical, codec._repair_escaped_diagnostic_objects,
                            codec._repair_terminal_delimiters, codec.parse_json])
    module(pkg, 'inference', '''import json, hashlib, re
from . import utils as vr, codec as r
from .utils import require''', [check.validate_effective_input, transport.ModelContentError,
                                transport.is_final_format, transport.decode_response])
    shutil.copyfile(server.__file__, folder / 'serve_fixed_date_vllm.py')
    shutil.copyfile(Path(__file__).with_name('portable_judge33.py'), folder / 'reproduce.py')


def archive(folder, dest):
    with zipfile.ZipFile(dest, 'w', compression=zipfile.ZIP_DEFLATED) as f:
        for p in sorted(folder.rglob('*')):
            if p.is_file():
                key = p.relative_to(folder).as_posix()
                require('__pycache__' not in key, 'Transient files inside release')
                info = zipfile.ZipInfo(key, (2026, 12, 16, 0, 0, 0))
                info.external_attr = 0o100644 << 16
                f.writestr(info, p.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)


def export_inputs(folder, rows, pubs, cards, plan):
    runtime = vr.read(ROOT / 'runtime.json')
    require(runtime['model']==plan['model']['model'] and
            len([k for k in runtime['weights'] if k.endswith('.safetensors')]) == 15, 'Runtime mismatch')
    save(folder / 'runtime.json', runtime)
    save(folder / 'bench.json', dict(labels=rows, supplements=cards))
    save(folder / 'panel.json', pubs)
    save(folder / 'protocol.json', plan)
    save(folder / 'checker_inputs.json', [gold.base.ann.ref.public(row) for row in rows])
    extract(folder)


def build(destination, extend=None):
    rows, pubs, cards = panel.publish()
    plan = vr.read(ROOT / 'freeze.json')
    strong = panel.adjudications()
    summary = vr.read(ROOT / 'comparison/summary.json')
    require(extra.verify(SECONDARY)==(rows,pubs,cards), 'Different exploratory cohort')
    secondary = vr.read(SECONDARY / 'comparison/summary.json')
    cascade = vr.read(SECONDARY / 'fallback/summary.json')
    proofs = vr.read(SECONDARY / 'answers.json')
    require(secondary['freeze']==vr.sha(SECONDARY/'freeze.json') and secondary['answers']==vr.digest(proofs)
            and secondary['reference']==vr.digest(strong), 'Changed exploratory judgments')
    machine = vr.read(ROOT / 'values.json')
    require(summary['freeze'] == vr.sha(ROOT / 'freeze.json') and summary['references'] == vr.digest(strong)
            and summary['local'] == vr.digest(machine), 'Changed decisions')
    data = {name: {k: (v['raw_decision'] if 'raw_decision' in v else dict(failure=v['reason']))
                   for k, v in entries.items()} for name, entries in machine.items()}
    inputs = {}
    for _, _, h in plan['schedule']:
        rec = vr.read(ROOT / 'judgments' / h / 'result.json')
        inputs[h] = rec['effective_input']['sha256']
    for _, h in vr.read(SECONDARY/'freeze.json')['schedule']:
        rec = vr.read(SECONDARY / 'judgments' / h / 'result.json')
        inputs[h] = rec['effective_input']['sha256']
    gold_ref = vr.read(ROOT / 'gold.json')
    annotations = gold.base.compact(rows, vr.read(ROOT / 'full.json'))
    require(tuple(i for i, r in enumerate(annotations, 1) if r['annotation']['result']['uncertain_scopes'])
            == score.UNCERTAIN_SCOPES, 'Different uncertain scopes')
    require(rows == gold.base.restore([gold.base.ann.ref.public(x) for x in rows], annotations,
                                      gold_ref['labels'], gold_ref['annotations']), 'Cannot restore ground truth')
    with TemporaryDirectory(dir=ROOT) as temp:
        folder = Path(temp)
        export_inputs(folder, rows, pubs, cards, plan)
        save(folder / 'verdicts.json', dict(**data, **strong))
        save(folder / 'proofs.json', {k:v['rubric'] if 'rubric' in v else dict(failure=v['reason'])
                                      for k,v in proofs.items()})
        save(folder / 'exploration.json', secondary)
        save(folder / 'fallback.json', cascade)
        save(folder / 'exploratory_protocol.json', vr.read(SECONDARY/'freeze.json'))
        save(folder / 'prompt_digests.json', inputs)
        save(folder / 'summary.json', summary)
        shutil.copyfile(gold.EXP / 'README.md', folder / 'README.md')
        if extend:
            extend(folder)
        save(folder / 'manifest.json', {p.relative_to(folder).as_posix(): vr.sha(p)
                                        for p in sorted(folder.rglob('*')) if p.is_file()})
        subprocess.run([sys.executable, '-B', 'reproduce.py', 'replay', '--statistics'], check=True, cwd=folder)
        if extend:
            subprocess.run([sys.executable, '-B', 'claims.py', 'replay', '--statistics'], check=True, cwd=folder)
        archive(folder, destination)
    gold.base.immutable(gold.EXP / 'annotations.json',
                        dict(gold=gold_ref, annotations=annotations, supplements=cards), True)
    gold.base.immutable(gold.EXP / 'summary.json', summary, True)
    gold.base.immutable(gold.EXP / 'exploration.json', secondary, True)
    gold.base.immutable(gold.EXP / 'fallback.json', cascade, True)
    print(vr.sha(destination), destination)


def main():
    build(ARCHIVE)


if __name__ == '__main__':
    main()
