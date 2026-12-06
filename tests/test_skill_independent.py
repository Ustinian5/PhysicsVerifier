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


def test_new_panel_scores_whole_paper_and_duplicate_penalty(tmp_path):
    from scripts import skill_semantic as blind
    for m,_ in blind.MODELS:
        s.write(tmp_path/m/'0/grades.json',dict(grades=[dict(root='E1'),dict(root='E1'),dict(root='E2')]))
    entry=dict(id='q',panel='independent',data=dict(roots=[1,2,3],candidates=[1,2,3]),
               arms=dict(pure=[1],empty=[1,2],title=[1],skill=[1,3]))
    blind.summarize([entry],tmp_path)
    result=s.read(tmp_path/'scores.json')['consensus']['all']
    assert result['scores']['pure']['f1']==0.5
    assert result['scores']['empty']['f1']==0.4
    assert result['scores']['skill']['f1']==0.8
    assert result['comparisons']['skill_vs_empty']['paired_two_sided_p']==1


def test_segment_binding_anonymizes_every_arm_and_locks_first(tmp_path):
    from scripts import skill_semantic as blind
    papers=[dict(row=dict(id='s',question='q',context='',prediction='answer',roots=[dict(root_id='E1')]),
                 cards=[dict(title='historical title',text='hidden method')])]
    report={}
    for step,arms in [('first',['pure']),('discover',blind.c.ARMS),('verify',blind.c.ARMS)]:
        data=[dict(id='s',arm=g,diagnostics=[dict(message=step+str(i),evidence=dict(quote='answer'))])
              for i,g in enumerate(arms)]
        path=tmp_path/step/'published.json'
        s.write(path,data)
        report[step]=dict(published=s.sha(path))
    s.write(tmp_path/'published.json',data)
    s.write(tmp_path/'readout.json',dict(report,published=report['verify']['published']))
    entry,=blind.independent_segment(tmp_path,papers)
    assert len(entry['data']['candidates'])==7
    assert all(ids[0]==entry['arms']['pure'][0] for ids in entry['arms'].values())
    for model,effort in blind.MODELS:
        packet=blind.packet(entry['data'],model,effort)
        assert all(x not in str(packet['input']) for x in ('historical title','hidden method','draft_skill','"arm"'))
    import pytest
    (tmp_path/'first/published.json').write_text('[]')
    with pytest.raises(ValueError):
        blind.independent_segment(tmp_path,papers)
