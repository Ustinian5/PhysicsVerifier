import json
from pathlib import Path
from unittest.mock import patch

import pytest

from rule_framework import construction_quality as quality
from scripts import run_construction_quality_pilot as pilot
from scripts import construction_quality_replay as replay
from scripts.construction_quality_report import freeze,read


def source():
    return dict(id='s', context='', question='Public question', prediction='First line\nsecond line',
                official_reference=dict(label=['Gold only'], context='Private background',
                    marking=[dict(desc='Private grading note', pt=1)], unit=['m']))


def test_first_session_cannot_receive_reference_or_accusation():
    data = pilot.construction_input(dict(source=source(), root=dict(message='Prior allegation', line_start=2, line_end=2)))
    public = pilot.reconstruction_input(data)
    assert public['student_answer_lines'] == [(1, 'First line'), (2, 'second line')]
    assert public['highlighted_lines'] == dict(line_start=2, line_end=2)
    text = json.dumps(public)
    for value in ('Gold only', 'Private background', 'Private grading note', 'Prior allegation'):
        assert value in json.dumps(data) and value not in text


def test_views_share_candidate_and_never_publish_unestablished_claim():
    result = dict(decision='established', source_check='Verified local relation.', check=dict(
        when='Explicit condition', test='Recompute an observable', accepts='Equivalent expression'))
    v = quality.candidate_views(source(), 'E1', 'existing domain', 'existing topic', result)
    assert v['skill']['text'] == v['tree_leaf']['text'] and v['skill']['text'] in v['rag']
    assert 'Private' not in v['rag'] and 'Gold only' not in v['rag']
    for decision in ('unsupported', 'unresolved'):
        with pytest.raises(ValueError):
            quality.validate(dict(result, decision=decision), 'build')
        assert quality.candidate_views(source(), 'E1', '', '', dict(result, decision=decision, check=None)) is None


def test_blind_packet_rejects_extra_gold(tmp_path: Path):
    path = tmp_path/'cohort.json'
    path.write_text('{"items":[]}')
    data = dict(problem='Problem', student_answer='Response', historical_material='', official_reference='Gold')
    config = dict(kind='blind', cohort_sha256=pilot.vr.sha(path), tasks=[dict(id='a'*64, input=data)])
    with patch.object(pilot, 'ROOT', tmp_path), pytest.raises((ValueError, RuntimeError), match='blind fields'):
        pilot.bodies(config)


def test_numeric_receipts_recompute_and_report_unsupported_operations():
    from rule_framework.construction_arithmetic import receipts
    out = receipts(['8.99e9 * 5.555e-8', 'sqrt(9) + 2**3', 'x + 1', '1/0', '2**(2**30)'])
    assert float(out[0]['value']) == pytest.approx(499.3945)
    assert out[1]['value'] == '11'
    assert all('unavailable' in r for r in out[2:])


@pytest.mark.parametrize('verdict,expected', [('confirmed', 'established'), ('rejected', 'unsupported')])
def test_pipeline_connects_only_120b_evidence_to_the_method(tmp_path, monkeypatch, verdict, expected):
    outputs = {'facts': dict(public_task='Find a number', student_claim='The answer gives four',
                             physical_check='Check the arithmetic', arithmetic=['2*3']),
               'verdict': dict(verdict=verdict, evidence='The product is six.'),
               'method': dict(methods=[dict(when='two factors', test='multiply', accepts='either order')])}
    sent = {}

    def saved(folder, job, client, service, tokenizer, kind, stop):
        key, body = job
        sent[kind] = json.loads(body['messages'][-1]['content'])
        pilot.quality.validate_stage(outputs[kind], kind)
        pilot.final.immutable(folder/'items'/key/'result.json', dict(state='ok', output=outputs[kind]))

    monkeypatch.setattr(pilot, 'one', saved)
    data = pilot.construction_input(dict(source=source(), root=dict(message='Prior allegation', line_start=1, line_end=2)))
    cfg = dict(max_tokens=100, facts_prompt='Inspect.', verdict_prompt='Compare.', method_prompt='Distill.')
    pilot.checked_source(tmp_path, 's', data, None, '', None, cfg, tmp_path/'STOP')
    result = pilot.vr.read(tmp_path/'items/s/result.json')
    assert result['output']['decision'] == expected
    assert 'construction_reference' not in sent['facts']
    assert sent['verdict']['numeric_evaluations'] == [dict(expression='2*3', value='6')]
    assert ('method' in sent) == (verdict == 'confirmed')
    if verdict == 'confirmed':
        assert 'construction_reference' not in sent['method']
        assert sent['method']['verified_finding'] == outputs['verdict']['evidence']


def test_blind_dedup_uses_actual_visible_material_and_prompt(tmp_path):
    class Tokens:
        def encode(self, text, add_special_tokens=False):
            return list(text)
    cfg = dict(prompt='Judge.', application_prompt='Apply.', application_ids=['c'], schema=quality.BLIND, max_tokens=10)
    data = dict(problem='Q', student_answer='Work', historical_material='')
    bodies, duplicates = pilot.blind_jobs(tmp_path, {'a':data, 'b':dict(data,historical_material='x'*8193), 'c':data},
                                          cfg, Tokens())
    assert set(bodies) == {'a','c'} and duplicates == {'b':'a'}
    assert pilot.vr.read(tmp_path/'items/b/delivery.json')['over_budget']


def test_equation_receipts_report_each_side_separately_and_decimals():
    from rule_framework.construction_arithmetic import receipts
    assert receipts(['2*3 = 9', '1/3 ≈ 0.333', '5*4'], equations=True) == [
        dict(expression='2*3 = 9', left_value='6', right_value='9'),
        dict(expression='1/3 ≈ 0.333', left_value='0.333333333333333', right_value='0.333'),
        dict(expression='5*4', value='20')]


def test_abstraction_hides_measured_constants_and_preserves_small_symbolic_coefficients():
    source_text = 'At T=86158.8 s, ω = 2π/T. Use 8.99×10⁹ and 5.555e-8. The source says 50, then 50 again.'
    text = quality.mask_case_values(source_text)
    assert '2π/T' in text
    assert all(value not in text for value in ['86158.8', '8.99', '5.555', '50'])
    assert text.count('[source value 4]') == 2


def test_projection_preserves_the_same_120b_predicate_in_both_flat_and_tree_forms():
    basis = dict(operation='test a relation', necessary_conditions='an observable pair', invariant='x=y',
                 valid_alternative='interchange the two sides')
    check = quality.check_from_basis(basis)
    assert check['test'].endswith('x=y') and 'submitted solution' in check['test']
    assert check['when'] == basis['necessary_conditions'] and check['accepts'] == basis['valid_alternative']


def test_same_error_requires_evidence_from_the_independent_derivation(tmp_path):
    freeze(tmp_path/'dev/items/s/result.json',dict(state='ok',output=dict(
        decision='established', source_check='The reference calls the answer wrong.')))
    freeze(tmp_path/'dev/facts/items/s/result.json',dict(state='ok',output=dict(
        physical_check='Differentiation recovers the stated density. The student is right.')))
    record = replay.agreement_tasks(tmp_path,['dev'])[0]['input']
    lines = record['public_derivation']
    assert lines==[[1,'Differentiation recovers the stated density.'],[2,'The student is right.']]
    assert not quality.confirmed_by_both(dict(decision='supports_student',evidence_lines=[2]),lines)
    for bad in ([],[3],[True]):
        with pytest.raises(ValueError):
            quality.confirmed_by_both(dict(decision='same_error',evidence_lines=bad),lines)


def test_empty_repair_cannot_pass_even_if_checker_guesses_correctly(tmp_path, monkeypatch):
    qa = tmp_path/'quality_qa'
    bind = {}
    for i,(mode,gold) in enumerate([('repaired_source_replay','violation'),('repaired_scope','not_applicable'),
                                    ('fresh_repaired','consistent'),('fresh_repaired','consistent'),
                                    ('fresh_repaired','violation'),('fresh_repaired','violation')]):
        key = str(i)
        bind[key] = dict(source='s',target='t'+key,mode=mode,expected=gold)
        freeze(tmp_path/'repair_validation/items'/key/'result.json',dict(state='ok',output=dict(decision=gold)))
    freeze(qa/'repair_binding.json',bind)
    freeze(tmp_path/'mini_libraries/repaired_development.json',{})
    freeze(tmp_path/'repair/spec.json',dict(tasks=[dict(id='s')]))
    monkeypatch.setattr(replay,'transfer_scores',lambda _: dict(items=[]))
    replay.acceptance(tmp_path)
    assert read(qa/'repair_results.json')['source']['s']==dict(passed=False,tested=6,exact=6)
    assert read(tmp_path/'mini_libraries/replay_passed.json')=={}
