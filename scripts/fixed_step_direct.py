"""Apply the archived 99-paper STEP_DIRECT first check to the nine extra papers on node13."""
import argparse
from pathlib import Path

from scripts import replicate_expert_skill as runner
from scripts import run_aligned_step_evaluation as step

read, sha, digest, write = runner.read, runner.sha, runner.digest, runner.write
require = runner.require
node, base = runner.node, runner.base
NAME = 'fixed_direct_20261206'
PLAN = '11830c658bd9f271bbebcb04a8ce29a8f04107216eef5d28d96bcc709806f82a'
BUNDLE = '11c3bfc6d8954520bcbd3cb0401528cb9a71246b3391e9e9a21b2da0be03dc84'
JUDGE = '2237e09282c6d2939fbc5c8d1c502df24ff0ca861b4b5beb22ecf6a60acb040a'


def prepare(root):
    out = root / NAME
    source = root / runner.study.AREA / 'fresh-operations/bundle.json'
    original = out / 'original_plan.json'
    contract = out / 'original_judge.json'
    require(sha(original) == PLAN and sha(source) == BUNDLE and sha(contract) == JUDGE,
            'Changed archived plan, annotations or judge')
    config = read(original)['configuration']
    require(config['pure_prompt'] == step.en.STEP_DIRECT and config['arms'] == ['pure']
            and config['model']['model'] == step.base.r.EXPECTED_MODEL
            and config['fixed_harmony_date'] == step.a.DATE
            and base.judge.contract() == read(contract), 'Protocol mismatch')
    rows = [p['row'] for p in read(source)['papers']]
    visible = [step.base.p.source_payload(r) for r in rows]
    require(len({r['id'] for r in rows}) == len(rows) == 9
            and sum(len(r['gt']) for r in rows) == 30, 'Different cohort')
    for row in visible:
        require(step.base.p.direct_messages(row) == step.en.direct_messages(row, config['pure_prompt']),
                'Unexpected direct input')
    endpoint = f'http://127.0.0.1:{node.PORT}/v1'
    cfg = {k: config[k] for k in ('prompt_profile', 'pure_prompt', 'limits', 'fixed_harmony_date',
                                  'online_reference_visible', 'step_match_judge', 'arms')}
    cfg.update(api_base=endpoint, original_plan=PLAN, original_judge=JUDGE, bundle=BUNDLE,
               inputs=digest(visible), runner=sha(Path(__file__)))
    plan = dict(configuration=cfg, configuration_sha256=digest(cfg))
    write(out/'inputs.json', visible)
    write(out/'freeze.json', plan)
    return out, rows, visible, plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['prepare', 'run', 'confirm', 'replay'])
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    node.check_host()
    out, rows, visible, plan = prepare(node.RUNS/'skill_transfer_inputs/english_blind_verifier')
    if args.action == 'prepare':
        print(plan['configuration_sha256'])
        return

    def measure(endpoint, tokenizer=None, client=None):
        require(endpoint == plan['configuration']['api_base'], 'Wrong service')
        records = {}
        with step.a.configured(out, tokenizer):
            for row in visible:
                require(not (out/'STOP').exists(), 'STOP')
                path = step.base.path_for(out, 'formal', 'pure', row)
                require(client is not None or path.is_file(), 'Incomplete offline check')
                result = step.check_published(out, row, 'formal', 'pure', None, plan, tokenizer, client)
                if tokenizer is not None:
                    step.verify_blind_delivery(out, 'formal', row, 'pure', None, tokenizer, result)
                failed = result['status'] != 'completed'
                records[row['id'], 'pure'] = dict(status=result['status'], sha256=sha(path),
                    failed=failed, diagnostics=[] if failed else result['diagnostics'])
        write(out/'published_checks.json', [dict(id=sid, arm=arm, **v) for (sid,arm),v in records.items()])
        coverage = dict(evaluated_questions=len(rows), evaluated_active_roots=sum(len(r['gt']) for r in rows))
        source = dict(arms=['pure'], freeze_sha256=sha(out/'freeze.json'),
                      checks_sha256=sha(out/'published_checks.json'))
        first = base.judge.evaluate(out/'scoring', (rows, records, coverage, source), out/'blind_judge',
                                    endpoint=endpoint, tokenizer=tokenizer, client=client)
        report = base.assess(first)
        write(out/'readout.json', report)
        return report

    runner.serve_batch(args, out, measure, True, node.check_host)


if __name__ == '__main__':
    main()
