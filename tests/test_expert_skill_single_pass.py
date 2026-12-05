import json

import httpx
import pytest

from rule_framework.verified_resume import read
from scripts import expert_skill_single_pass as pilot


def test_skill_bundle_is_the_only_visible_difference():
    config = read(pilot.DESIGN / 'protocol.json')
    prompt = (pilot.DESIGN / 'checker.txt').read_text().strip()
    target = dict(question='Q', context='C', prediction='原答 <|endoftext|>', roots=['hidden'])
    cards = [dict(title='First', text='A'), dict(title='Second', text='B')]
    pure, skill = [pilot.request_body(config, prompt, target, bundle) for bundle in ([], cards)]
    assert pure.keys() == skill.keys()
    assert {k: v for k, v in pure.items() if k != 'messages'} == {k: v for k, v in skill.items() if k != 'messages'}
    assert pure['messages'][0] == skill['messages'][0]
    for body, expected in ((pure, []), (skill, cards)):
        user = body['messages'][1]['content']
        assert '<|' not in user
        assert json.loads(user) == dict(target_submission={k: target[k] for k in ('question', 'context', 'prediction')},
                                        historical_skills=expected)


@pytest.mark.parametrize('fresh', [False, True])
def test_checks_blind_judging_and_replay_use_one_request_per_job(tmp_path, monkeypatch, fresh):
    rows, examples, _, _ = pilot.judge.controls()
    row, = rows
    sid = row['id']
    case = read(pilot.DESIGN / 'protocol.json')
    packets = {(sid, arm): pilot.request_body(case, 'Check the solution.', row, cards)
               for arm, cards in [('pure', []), ('skill', [dict(title='Method', text='Check the relation.')])]}
    out = tmp_path / 'pilot'
    pilot.transport.immutable(out / 'freeze.json', {'test': True, 'reference_digest': pilot.digest(rows)})
    monkeypatch.setattr(pilot, 'prepare', lambda _: (out, packets, {sid: ['E1']}))
    monkeypatch.setattr(pilot.cohort, 'benchmark', lambda _: (rows, {}))
    # Exercise the real transport, on-disk publications and scorer with a synthetic service.
    # Only detokenization of generated Harmony tokens is substituted.
    def decode(raw, **_):
        return dict(content=raw['choices'][0]['message']['content'])

    monkeypatch.setattr(pilot.transport.base.runtime.transport, 'decode_response', decode)

    class Tokenizer:
        def apply_chat_template(self, messages, **_):
            header = '<|start|>system<|message|>Test\nCurrent date: 2026-11-03\nReasoning: medium\n<|end|>'
            return header + ''.join('<|start|>' + m['role'] + '<|message|>' + m['content'] + '<|end|>' for m in messages)

        def encode(self, text, **_):
            return list(text.encode())

        def decode(self, ids, **_):
            return bytes(ids).decode(errors='replace')

    tokenizer, calls = Tokenizer(), []
    def reply(request):
        body = json.loads(request.content)
        user = json.loads(body['messages'][1]['content'])
        calls.append(user)
        if 'historical_skills' in user:
            message = examples[sid, 'pure']['diagnostics'][0]
            value = dict(diagnostics=[message] * (2 if user['historical_skills'] else 1))
        else:
            assert set(user) == {'problem', 'context', 'numbered_student_solution', 'published_diagnosis',
                                 'active_reference_roots'}
            value = dict(disposition='same_root', root_ids=['E1'], start_line=3, end_line=3, rationale='Same error.')
        ids = tokenizer.encode(tokenizer.apply_chat_template(body['messages']))
        raw = dict(model=body['model'], prompt_token_ids=ids,
                   choices=[dict(finish_reason='stop', message=dict(content=json.dumps(value)))],
                   usage=dict(prompt_tokens=len(ids), completion_tokens=1, total_tokens=len(ids) + 1))
        return httpx.Response(200, json=raw)

    with httpx.Client(transport=httpx.MockTransport(reply)) as client:
        options = dict(endpoint='http://127.0.0.1:18253/v1', tokenizer=tokenizer, client=client)
        if fresh:
            options['independent_rows'] = rows
            monkeypatch.setattr(pilot.cohort, 'benchmark', lambda _: pytest.fail('Old benchmark in new run'))
            with pytest.raises(ValueError, match='Independent benchmark'):
                pilot.measure(tmp_path, **dict(options, independent_rows=[dict(row, roots=[])]))
            assert not calls
        report = pilot.measure(tmp_path, **options)
        assert pilot.measure(tmp_path, **options) == report
    assert len(calls) == 3
    assert report['formal_metrics_released']
    assert report['scores']['skill']['hits'] == report['scores']['pure']['hits'] == 1
    assert report['scores']['skill']['locatable'] == 2 and report['scores']['pure']['locatable'] == 1
    assert report['paired_f1']['delta_f1_pp'] < 0
    assert report['designated_hits']['pure'] == report['designated_hits']['skill'] == [sid + '/E1']


def test_registered_followup_skips_failed_versions_and_stops_at_first_replication(tmp_path):
    from scripts.run_expert_skill_single_pass_node13 import next_stage

    measured = {}
    def complete(name, passed):
        measured[name] = passed
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        (root / 'readout.json').touch()

    assert next_stage(tmp_path, measured.__getitem__) == 'dev-claims'
    complete('dev-claims', True)
    assert next_stage(tmp_path, measured.__getitem__) == 'replica-claims'
    complete('replica-claims', True)
    assert next_stage(tmp_path, measured.__getitem__) is None
    complete('replica-claims', False)
    assert next_stage(tmp_path, measured.__getitem__) == 'dev-enriched'
    complete('dev-enriched', False)
    assert next_stage(tmp_path, measured.__getitem__) is None
    complete('dev-enriched', True)
    assert next_stage(tmp_path, measured.__getitem__) == 'replica-enriched'
    complete('replica-enriched', True)
    assert next_stage(tmp_path, measured.__getitem__) is None
    complete('dev-claims', False)
    (tmp_path / 'replica-claims' / 'readout.json').unlink()
    assert next_stage(tmp_path, measured.__getitem__) is None


def test_replay_across_two_versions_verifies_the_actual_response(tmp_path):
    import pytest

    original, updated = tmp_path/'original', tmp_path/'updated'
    body = {'test':'same input'}
    for stage in (original,updated):
        pilot.transport.immutable(stage/'requests/pure/paper.json',body)
        pilot.transport.immutable(stage/'readout.json',{})
    raw = original/'checks/pure/paper/result.json'
    pilot.transport.immutable(raw,{'test':'actual first response'})
    pilot.transport.immutable(updated/'reuse.json',dict(prior=original.name,
        prior_readout=pilot.sha(original/'readout.json'),
        checks=[dict(id='paper',arm='pure',sha256=pilot.sha(raw))]))
    assert pilot.original_check(updated,'paper','pure',body)==original
    raw.write_text('{}')
    with pytest.raises(ValueError,match='result differs'):
        pilot.original_check(updated,'paper','pure',body)


def test_causal_grouping_publishes_all_independent_roots_without_counting_their_effects():
    from scripts.expert_skill_transfer_study import cause_validator

    first = dict(message='Wrong conversion',evidence=dict(quote='converted'))
    second = dict(message='Invalid division after conversion',evidence=dict(quote='divided'))
    response = dict(causes=[dict(root=first,effects=['changed force','changed speed']),
                            dict(root=second,effects=[])])
    assert cause_validator({})(response) == [first,second]
