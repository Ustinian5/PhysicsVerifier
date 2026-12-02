import json

from scripts import audit_gold_principle_trial as audit
from scripts import prepare_gold_principle_trial as source
from scripts import run_gold_principle_trial as check


def test_checker_only_sees_the_rule_and_frozen_target_fields():
    row = dict(id='hidden_id', question='Compare speeds.', context='Inertial frame.', prediction='They are equal.',
               official_label='private answer', roots=[{'root_id':'E1'}])
    rule = dict(conditions='The two frames are inertial.', check='Transform the velocities before comparing them.')
    pure = check.messages(row)
    expert = check.messages(row, rule)
    material = json.loads(expert[1]['content'])
    assert expert[0] == pure[0]
    assert material.pop('reference_principle') == rule
    assert material == json.loads(pure[1]['content']) == {
        'target_submission':dict(question=row['question'],context=row['context'],prediction=row['prediction'])}


def test_historical_excerpt_keeps_official_material_and_evidence_in_its_source():
    lines = [dict(line=i,text=str(i)) for i in range(1,9)]
    hist = dict(question='Historical question',marking=['official marking'],prediction_lines=lines)
    original = dict(historical_submission=hist, historical_audit={'key_errors':[dict(line_start=4,line_end=5)]})
    shortened = source.shorten_source(original)
    assert shortened['historical_submission'] == dict(hist,prediction_lines=lines[2:6])
    assert original['historical_submission']['prediction_lines'] == lines


def test_physics_review_packet_cannot_identify_arm_or_repeated_diagnoses():
    error = dict(message='Different sign required.',evidence=dict(quote='v = -u'),reference_ids=[])
    a = dict(diagnostics=[error],request='private_request_id')
    b = dict(diagnostics=[],request='private_request_id')
    row = dict(question='A ball rebounds.',context='',prediction='v = -u',roots=[])
    x = audit.masked_packet('paper',row,dict(pure=a,expert=b),{'label':'source'})
    y = audit.masked_packet('paper',row,dict(pure=b,expert=a),{'label':'source'})
    z = audit.masked_packet('paper',row,dict(pure=a,expert=a),{'label':'source'})
    assert x == y == z
    assert x[0]['candidates'] == [dict(index=0,message=error['message'],quote='v = -u')]
