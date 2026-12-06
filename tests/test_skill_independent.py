from scripts import skill_independent as s


def test_independent_family_assignments():
    registered=s.read(s.D/'partition.json')
    groups=registered['groups']
    assert set(groups)=={'dev','replica1','replica2'}
    assert {len(v) for v in groups.values()}=={80}
    assert len(set().union(*groups.values()))==240
    indices=[i for group in groups.values() for members in group.values() for i in members]
    assert len(indices)==len(set(indices))==357
    assert registered['candidates']==list(s.CANDIDATES)
    assert sum(bool(set(g)&set(s.CANDIDATES)) for g in groups['dev'].values())==len(s.CANDIDATES)
    assert len(s.read(s.D/'neighbors.json'))==len(s.CANDIDATES)


def test_numeric_change_is_not_enough_for_a_new_family():
    bank=[dict(id='a',question='Two equal masses move through 20 metres'),
          dict(id='b',question='A uniform current runs around the wire')]
    target=[dict(id='heldout',question='Two equal masses move through 90 metres')]
    assert s.neighbors(bank,target)['heldout'][0]['id']=='a'


def test_blind_verification_cannot_introduce_evidence():
    import json
    import pytest
    from scripts import skill_independent_run as runner
    cfg=s.read(runner.c.base.DESIGN/'protocol.json')
    p=dict(row=dict(id='A',question='question',context='',prediction='first\n\nsecond'),
           cards=[dict(title='historic',text='secret')],first=dict(diagnostics=[]))
    dx=dict(message='draft',evidence=dict(quote='first'))
    rows=[dict(id='A',arm=g,diagnostics=[dx] if g=='skill' else []) for g in runner.c.ARMS]
    jobs=runner.verification_jobs([p],rows,cfg)
    body=jobs['A','skill']
    payload=json.loads(body['messages'][1]['content'])
    assert set(payload)=={'student_passages','first_review','question','context','candidates'}
    assert 'secret' not in str(payload)
    changed=dict(id=1,message='fixed',evidence=dict(quote='second'))
    assert runner.accept(body)(dict(accepted=[changed]))==[dict(dx,message='fixed')]
    with pytest.raises(ValueError):
        runner.accept(jobs['A','empty'])(dict(accepted=[changed]))
    with pytest.raises(ValueError):
        runner.accept(body)(dict(accepted=[changed,changed]))
