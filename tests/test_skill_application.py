from rule_framework import skill_application as method
from rule_framework import paired_case_application as paired
from scripts.replay_skill_application_formats import recover


def test_joint_claim_is_returned_with_its_actual_line():
    lines = ['The equation is derived independently.', 'The mass is 1,000 kg for a volume of 2 m³.']
    result = method.evidence_index(lines, ['mass', 'volume'])
    assert result['lines_with_quantities'] == [dict(line=2, text=lines[1])]


def test_a_calculation_can_veto_a_numeric_accusation():
    test = dict(status='test', kind='numeric', student_quote='A mass of about 30 kg.', observed='30', expected='10*3.02', tolerance='0.5')
    judgment = dict(decision='contradiction', reason='The mass is different.')
    for observed in ('30', '30 kilograms'):
        modified = dict(test, observed=observed)
        assert method.publish(modified, method.comparison(modified), judgment) is None
    test['expected'] = '10*3.9'
    assert method.publish(test, method.comparison(test), judgment)['evidence']['quote'] == test['student_quote']


def test_equivalent_numeric_encoding_preserves_actual_evidence():
    value = dict(status='test', kind='numeric', start_line=1, end_line=1,
                 claim='It takes 5 s.', assumptions='Constant speed of 3 m/s over 18 m.',
                 independent_check=dict(observed=5, expected='18/3', tolerance=0.2))
    lines = ['It takes 5 s.']
    actual = recover(value, lines)
    assert actual['student_quote'] == lines[0] and 'basis' not in actual
    assert method.comparison(actual)['status'] == 'disagree'
    assert recover(dict(value, observed=6), lines) is None
    assert recover(dict(value, end_line=2), lines) is None


def test_local_claim_uses_physical_prose_and_later_withdrawal():
    lines = ['Assume the coil speed is 2 m/s.', 'The coil speed assumption is wrong: the coil is at rest.']
    assert paired.plan({'check': "Compare the coil speed v′ with the frame speed."}).startswith('Compare')
    test = paired.binding(dict(kind='numeric',start_line=1,end_line=1,comparison='The inferred speed conflicts with rest.',
                               observed=2,expected=0,tolerance=0.1), lines)
    assert paired.later_passages(lines,test)[0]['line'] == 2
    verdict = paired.decision({'decision':'retracted','reason':'The second line rejects the trial speed.'})
    assert method.publish(test, method.comparison(test), verdict) is None
