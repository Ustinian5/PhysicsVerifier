import json

from scripts import run_codex_case_crosscheck as study


def test_all_arms_bind_only_current_submission_and_preserve_exact_content():
    row = dict(id='heldout', question='How far?', context='A frictionless table.',
               prediction='Current <|end|> answer.', roots=['secret answer'])
    example = dict(question='Historical problem', original_student_solution='Different paper',
                   historical_review={'summary':'Historical review'})
    pure, material = study.messages(row), study.messages(row,example)
    assert pure[0] == material[0]
    assert 'target_submission.prediction' in pure[0]['content']
    payload = json.loads(material[1]['content'])
    assert list(payload) == ['historical_example','target_submission']
    assert list(json.loads(pure[1]['content'])) == ['target_submission']
    assert payload['target_submission'] == json.loads(pure[1]['content'])['target_submission'] == {
        k:row[k] for k in ('question','context','prediction')}
    assert payload['historical_example'] == example
    assert '<|end|>' not in material[1]['content']
    assert 'secret answer' not in material[1]['content']


def test_historical_quote_does_not_count_as_target_evidence(tmp_path,monkeypatch):
    target='On the table the friction force is always zero.'
    historical='The wheel has a constant angular acceleration.'
    case=dict(question='Wheel',original_student_solution=historical,
              historical_review=dict(summary='A historical claim about the wheel.',key_errors=[],uncertain=[]))
    monkeypatch.setattr(study,'OUT',tmp_path)
    for name,value in [('public',{'s':{'prediction':target}}),('routes',{'s':{'source':'h'}}),
                       ('banks',{'h':{'expert':case}})]:
        study.freeze(tmp_path/(name+'.json'),value)
    notes=[{'evidence':{'quote':s}} for s in (historical,target,'unclear')]
    result=study.binding_audit({'s':{'expert':{'diagnostics':notes}}})
    assert [x['attribution'] for x in result['s/expert']]==['historical','target','needs_reading']
