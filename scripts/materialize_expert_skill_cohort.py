"""Rebuild the frozen single-pass checker inputs and separate judge references offline."""
import argparse
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts.run_final_answer_revision import immutable
from scripts.run_step_match_judge import benchmark


PROJECT = Path(__file__).resolve().parents[1]
REGISTER = PROJECT / 'experiments/skill_single_pass_20261205.json'


def materialize(results):
    plan = read(REGISTER)
    for name, expected in plan['source_files_sha256'].items():
        if sha(results / name) != expected:
            raise ValueError(f'Frozen source changed: {name}')

    bench, _ = benchmark(results / 'aligned_old99/evaluation')
    rows = {row['id']: row for row in bench}
    bank = read(results / 'english_blind_verifier/expert_skill_trial/banks.json')
    packets = {'pure': {}, 'skill': {}, 'judge': {}}
    for pair in plan['pairs']:
        sid = pair['target_id']
        row = rows[sid]
        target = {k: row[k] for k in ('question', 'context', 'prediction')}
        card, = bank[pair['skill_job']]['expert']['skills']
        if digest(card) != pair['skill_sha256'] or digest(target) != pair['target_sha256']:
            raise ValueError(f'Target or historical skill changed: {sid}')
        if sid in packets['pure'] or set(card) != {'title', 'text'}:
            raise ValueError(f'Duplicate target or unexpected skill fields: {sid}')
        packets['pure'][sid] = {'target_submission': target}
        packets['skill'][sid] = {'target_submission': target, 'reference_principle': card}
        packets['judge'][sid] = {'target_submission': target, 'active_reference_roots': row['roots'],
                                 'unresolved': row['unresolved']}

    if {arm: digest(data) for arm, data in packets.items()} != plan['packets_digest']:
        raise ValueError('Rebuilt packets differ from the frozen selection')
    out = results / 'english_blind_verifier' / REGISTER.stem
    for arm, data in packets.items():
        immutable(out / f'{arm}.json', data)
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', type=Path, default=PROJECT / 'results/qwen30b_step_verifier')
    print(materialize(parser.parse_args().results))
