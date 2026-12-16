"""Extend the verified, offline 33-paper release with first replies for the isolation check."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING
import zipfile

from rule_framework.verified_resume import read, sha
from scripts import package_local_judge33 as parent, score_isolated33 as run

# replay and compare are source templates embedded by parent.module. The release
# supplies their imports so a reader never needs a project checkout or GPU.
if TYPE_CHECKING:
    import hashlib
    import numpy as np
    from scripts import portable_judge33 as original
    from rule_framework.verified_resume import digest
    from scripts.score_isolated33 import (base, score, require, first_reply, complete_delivery,
                                          reference_metrics, verify_intervals)


def replay():
    rows, panel, cards, plan = original.load()
    summary = original.data('isolated.json')
    receipts = original.data('isolated_receipts.json')
    replies = original.data('isolated_answers.json')
    freeze = original.data('isolated_freeze.json')
    schedule = freeze['schedule']
    prompts = original.data('prompt_digests.json')
    require(hashlib.sha256((original.ROOT/'isolated_freeze.json').read_bytes()).hexdigest()
            == summary['freeze'] and digest(receipts) == summary['receipts'], 'Lost provenance')
    require(plan['study'] == freeze['study'] == summary['study'] and
            plan['seed'] == freeze['seed'] == summary['seed'], 'Study changed')
    require(receipts.keys() == replies.keys() == schedule.keys() and len(replies) == 297, 'Missing replies')
    mapping = {item['key']: code for code, item in schedule.items()}
    ballots = original.data('verdicts.json')
    ratings = {name: original.unpack(rows, panel, ballots[name]) for name in ('judge1', 'judge2', 'base')}
    isolated = {}
    for key, arm, row, msg, folder in base.jobs(rows, panel, cards):
        if arm != 'base':
            continue
        code = mapping[key]
        job, answer, receipt = schedule[code], replies[code], receipts[code]
        require(job['messages'] == digest(msg) and job['folder'] == folder
                and job['tokens'] == prompts[folder], 'Different original input')
        require(answer['packet'] == job['packet'] == receipt['packet'] and answer['task'] == 'i'+code
                and digest(answer) == receipt['response'] and receipt['readings']
                and all(h == job['packet'] and t < answer['submitted'] for t, h in receipt['readings']),
                'Different first reply')
        isolated[key] = first_reply(row, answer['reply'])
    coverage = original.data('coverage.json')
    extra = original.data('redeliveries.json')
    complete = original.data('complete.json')
    require(hashlib.sha256((original.ROOT/'coverage.json').read_bytes()).hexdigest() == complete['audit']
            and digest(extra) == complete['redeliveries'] and complete['first'] == digest(isolated),
            'Different input audit')
    delivered = complete_delivery(rows, panel, freeze, isolated, coverage, extra)
    for name, report, values in [('original', summary, isolated), ('complete', complete, delivered)]:
        print(name)
        compare(rows, panel, plan, dict(ratings, isolated=values), report)
    print('Changed credited sets:', sum(score.targets(original_vote) != score.targets(delivered[key])
                                       for key, original_vote in isolated.items()))
    calibrated = original.data('calibrated_votes.json')
    require(set(calibrated) == set(delivered), 'Calibration cohort mismatch')
    ref = {k:dict(v, sid=panel['jobs'][k]['i']) for k,v in delivered.items()}
    unanimous = [k for k in ref if all(score.outcome(ref[k], ratings[j][k]).startswith('exact_')
                                       for j in ('judge1', 'judge2'))]
    for method, votes in [('base', ratings['base']), ('calibrated', calibrated)]:
        for keys in (sorted(ref), unanimous):
            counts = score.panel_counts(keys, votes, ref)
            print(method, counts['strict'], '/', counts['total'], dict(counts['outcomes']))


def compare(rows, panel, plan, ratings, summary):
    grades = {name: base.grade(rows, panel, values) for name, values in ratings.items()}
    require(digest(ratings) == summary['ratings'] and digest(grades) == summary['grades'], 'Scores changed')
    for name, grade in grades.items():
        require(grade['totals'] == summary['totals'][name] and grade['release'] == summary['release'][name],
                'Different totals')
    draws = np.random.default_rng(plan['seed']).integers(33, size=(plan['study']['bootstrap'], 33))
    weights = np.array([np.bincount(draw, minlength=33) for draw in draws])
    comparisons = {j: reference_metrics(rows, panel, plan, grades, ratings, weights, j, peer)
                   for j, peer in [('judge1', 'judge2'), ('judge2', 'judge1')]}
    verify_intervals(panel, plan, grades, ratings, comparisons)
    require(original.close(comparisons, summary['comparisons']), 'Paired comparisons changed')
    original.table(grades)
    for reader in ('judge1','judge2','isolated'):
        boot = {}
        for arm, items in grades[reader]['details'].items():
            num = np.array([2*d['hits'] for d in items])
            den = np.array([d['published']+d['gt'] for d in items])
            boot[arm] = num[draws].sum(axis=1)/den[draws].sum(axis=1)
        for a,b in plan['study']['contrasts']:
            print(reader, a+'-'+b, '95%', score.interval(boot[a]-boot[b]))
    for name, comparison in comparisons.items():
        print(name, comparison['scores']['isolated']['strict'], comparison['gates'])
        for pair, result in comparison['relative']['isolated']['contrasts'].items():
            print(f"{pair} {result['gain']:+.2%} vs {result['reference']:+.2%}")


def build():
    root = run.ROOT
    source = run.trial.SOURCE / 'fixed33-local-judge.zip'
    run.require(sha(source) == '12ea350bd003b0e1b47f670d5793c7ec20897b8d78a4101b1d797f5fb1d61cca',
                'Wrong base release')
    run.require(sha(run.__file__) == read(root/'summary.json')['scoring'], 'Scoring code changed')
    calibration = root.parent/'local_judge33_evidence_20261216_paths/calibration/ratings.json'
    run.require(sha(calibration) == '8a3dd70eaf455db10d5579d6714d0850dd914f2a4cbf0f3937a07448cae93de3',
                'Different saved calibration')
    release = root / 'fixed33-isolated.zip'
    with TemporaryDirectory(dir=root) as tmp:
        folder = Path(tmp)/'release'
        with zipfile.ZipFile(source) as original_package:
            original_package.extractall(folder)
        for src, dst in [('summary', 'isolated'), ('freeze', 'isolated_freeze'), ('receipts', 'isolated_receipts')]:
            shutil.copyfile(root/(src+'.json'), folder/(dst+'.json'))
        parent.save(folder/'isolated_answers.json', {f.stem: read(f) for f in sorted((root/'out').glob('*.json'))})
        shutil.copyfile(root/'complete.json', folder/'complete.json')
        shutil.copyfile(root/'delivery/coverage.json', folder/'coverage.json')
        parent.save(folder/'redeliveries.json', {k:read(root/'delivery'/(k+'.json'))
                                                for k in read(folder/'coverage.json')['parts']})
        parent.save(folder/'calibrated_votes.json', {
            k: dict(location_status=v['location_status'], effective_decision={field:v['effective_decision'][field]
                     for field in ('disposition','root_ids')})
            for k,v in read(calibration)['calibrated_paths'].items()})
        shutil.copyfile(Path('experiments/local_judge33/README.md'), folder/'README.md')
        parent.module(folder, 'isolated', '''import hashlib, json
import numpy as np
import reproduce as original
from frozen import runbook as base, analysis as score
from frozen.utils import digest, require''',
                      [run.first_reply, run.complete_delivery, run.reference_metrics, run.verify_intervals,
                       replay, compare])
        with (folder/'isolated.py').open('a', encoding='utf8') as script:
            script.write("\nif __name__ == '__main__':\n    replay()\n")
        parent.save(folder/'manifest.json', {f.relative_to(folder).as_posix(): sha(f)
                                           for f in sorted(folder.rglob('*'))
                                           if f.is_file() and f.name != 'manifest.json'})
        subprocess.run([sys.executable, '-B', 'isolated.py'], check=True, cwd=folder)
        bundle = Path(tmp) / release.name
        parent.archive(folder, bundle)
        if release.exists():
            run.require(sha(bundle) == sha(release), 'Existing package differs')
        else:
            bundle.rename(release)
    print(sha(release))


if __name__ == '__main__':
    build()
