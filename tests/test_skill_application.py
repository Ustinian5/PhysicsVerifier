from rule_framework import skill_application as method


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
