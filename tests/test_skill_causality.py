import json

import pytest

from scripts import skill_causality as c, skill_semantic as blind


def test_arms_change_only_historical_input():
    card=dict(title='A',text='B')
    source=dict(row=dict(id='s',question='q',prediction='original',context='',roots=['hidden']),
                cards=[dict(card,calculation='secret')],first=dict(diagnostics=[]))
    cfg=c.read(c.base.DESIGN/'protocol.json')
    jobs=c.jobs_for([source],cfg,'prompt',{c.digest(card):card})
    empty,title,full=[json.loads(jobs['s',arm]['messages'][1]['content']) for arm in c.ARMS]
    assert empty.pop('historical_skills')==[]
    assert title.pop('historical_skills')==[dict(title='A')]
    assert full.pop('historical_skills')==[card]
    assert empty==title==full and set(full)=={'question','context','student_passages','first_review'}


def test_semantics_reject_invalid_roots_and_reused_ids():
    data=dict(roots=[dict(root_id='E1')],candidates=[dict(id=1),dict(id=2)])
    body=blind.packet(data,*blind.MODELS[0])
    def check(grades):
        response=dict(model=body['model'],reasoning=body['reasoning'],status='completed',
                      output=[dict(type='message',content=[dict(type='output_text',text=json.dumps(dict(grades=grades)))])])
        return blind.parse(response,body,data)
    grade=dict(id=1,root='E1',status='correct',reason='test')
    no=dict(id=2,root=None,status='other',reason='other')
    assert check([no,grade])==[grade,no]
    assert check([dict(grade,status='invalid'),no])[0]['root'] is None
    for bad in [[grade,grade],[dict(grade,root='E3'),no], [dict(grade,status='unknown'),no]]:
        with pytest.raises(ValueError):
            check(bad)


def test_consensus_does_not_mix_disagreeing_diagnoses(tmp_path):
    arms=dict(pure=[],empty=[1],title=[2],skill=[1,1,2])
    entries=[dict(id='s'+str(i),panel=panel,arms=arms,data=dict(candidates=[1,2],roots=[1,2]))
             for i,panel in enumerate(['fresh-operations','pooled-operations'])]
    for i in range(2):
        for (m,_),root in zip(blind.MODELS,['E1','E2']):
            c.write(tmp_path/m/str(i)/'grades.json',dict(grades=[dict(root='E1'),dict(root=root)]))
    blind.summarize(entries,tmp_path)
    results=c.read(tmp_path/'scores.json')['consensus']['all']['scores']
    assert results['skill']['hits']==2 and results['skill']['published']==6
    assert results['title']['hits']==0


def test_execute_slots_and_anonymous_order():
    cards=[dict(title='same prompt',text=k) for k in ['one','two']]
    p=dict(row=dict(id='id',question='q',context='',prediction='student',roots=['hidden']),
           first=dict(diagnostics=[]),cards=cards)
    jobs=c.jobs_for([p],c.read(c.base.DESIGN/'protocol.json'),'common',{c.digest(x):x for x in cards},True)
    values=[json.loads(v['messages'][1]['content']) for v in jobs.values()]
    assert [v.pop('historical_skills') for v in values]==[[],[dict(title='same prompt')]*2,cards]
    assert values[0]==values[1]==values[2] and values[0]['test_slots']==2
    data=dict(question='q',candidates=[dict(id=1),dict(id=2)])
    ordered=[json.loads(blind.packet(data,m,f)['input'][0]['content'])['candidates'] for m,f in blind.MODELS]
    assert ordered==[data['candidates'],data['candidates'][::-1]]


def test_combination_requires_all_previous_votes(tmp_path):
    combo=tmp_path/'causal-combine'
    proposals=[dict(message='a'),dict(message='b')]
    data=dict(roots=[dict(root_id='E1')],candidates=[dict(id=k+1,**q) for k,q in enumerate(proposals)])
    entries=[dict(id='one',data=data)]
    sources={}
    for name in ['original','execute']:
        root=tmp_path/('causal-'+name)
        c.write(root/'published.json',proposals)
        sources[name]=c.sha(root/'published.json')
        folder=root/('semantic-'+name)
        c.write(folder/'bindings.json',entries)
        c.write(folder/'freeze.json',dict(bindings=c.sha(folder/'bindings.json')))
        c.write(folder/'scores.json',{})
        for m,_ in blind.MODELS:
            c.write(folder/m/'0/grades.json',dict(grades=[
                dict(id=1,root='E1'),dict(id=2,root='E1' if name=='original' else None)]))
    c.write(combo/'freeze.json',dict(sources=sources))
    blind.reuse_grades(combo,combo/'scores',entries)
    for m,_ in blind.MODELS:
        assert [g['root'] for g in c.read(combo/'scores'/m/'0/grades.json')['grades']]==['E1',None]


def test_local_anchor_requires_unique_literal():
    data=dict(student_passages=[[1,'some shared text'],[2,'some shared text then unique equation']],test_slots=1)
    check=c.local_validator(dict(messages=[{},dict(content=json.dumps(data))]))
    def quote(fragment):
        return check(dict(additions=[dict(passage=1,anchor=fragment,message='The statement is false.')]))[0]['evidence']['quote']
    assert quote('unique equation')==data['student_passages'][1][1]
    assert quote('some shared text')==quote('missing')==data['student_passages'][0][1]


def test_oracle_never_removes_locked_false_positives():
    from scripts.skill_attribution import ceiling
    initial=dict(id='a',gt=3,locatable=3,roots=['E2'])
    rows=dict(pure=[initial],skill=[dict(initial,locatable=8,roots=['E2','E3'])])
    assert ceiling(rows)['skill']==dict(hits=2,kept=4,gt=3,f1=4/7)
    rows['skill'][0]['roots']=['E3']
    with pytest.raises(ValueError):
        ceiling(rows)


def test_focus_locality_and_ablation_boundaries():
    from scripts import skill_focus as focus
    data = dict(marked_passages=[1,3],student_passages=[[1,'before'],[2,'not tested'],[3,'after']])
    check = focus.validate(dict(messages=[{},dict(content=json.dumps(data))]))
    item = dict(passage=1,message='false')
    assert check(dict(additions=[item]))==[dict(evidence=dict(quote='before'),message='false')]
    for wrong in [[dict(item,passage=2)],[item,item]]:
        with pytest.raises(ValueError):
            check(dict(additions=wrong))


def test_focus_referees_cannot_reassign_a_correct_control(tmp_path):
    entries=[]
    for i,panel in enumerate(('fresh-operations','pooled-operations')):
        entries.append(dict(id=str(i),panel=panel,arms=dict(empty=[1],title=[2],skill=[3]),
                     data=dict(candidates=[1,2,3],roots=[dict(root_id='E1'),dict(root_id='E2')]),
                     expected=[None,'E1','E2']))
        for model,_ in blind.MODELS:
            blind.write(tmp_path/model/str(i)/'grades.json',dict(grades=[dict(root='E2')]*3))
    blind.summarize(entries,tmp_path)
    scores=blind.read(tmp_path/'scores.json')
    assert [v['hits'] for v in blind.read(tmp_path/'consensus.json')['empty']]==[0,0]
    assert scores['consensus']['all']['scores']['title']['hits']==0
    assert scores['location']['all']['scores']['title']['hits']==2
    assert scores['consensus']['all']['scores']['skill']['hits']==2


def test_isolated_verdict_is_bound_to_its_single_prompted_passage():
    from scripts import skill_isolate
    data=dict(student_passages=[[1,'first'],[2,'second']],passage_to_test=2)
    parse=skill_isolate.validate(dict(messages=[{},dict(content=json.dumps(data))]))
    assert parse(dict(wrong=False,comparison='fine'))==[]
    assert parse(dict(wrong=True,comparison='wrong step',passage=1))==[
        dict(message='wrong step',evidence=dict(quote='second'))]
    with pytest.raises(ValueError):
        parse(dict(wrong='true',comparison='unclear'))


def test_frozen_evidence_preserves_denominator_without_new_findings(tmp_path):
    locked={m:dict(roots=['E1'],count=2) for m in [k for k,_ in blind.MODELS]+['consensus','location']}
    entries=[dict(id=str(i),panel=panel,arms=dict(empty=[],title=[],skill=[]),
                  data=dict(candidates=[],roots=[dict(root_id='E1')]),expected=[],locked=locked)
             for i,panel in enumerate(('fresh-operations','pooled-operations'))]
    blind.summarize(entries,tmp_path)
    score=blind.read(tmp_path/'scores.json')['consensus']['all']['scores']['empty']
    assert score['hits']==2 and score['published']==4


def test_complete_carries_only_same_arm_independent_verdicts(tmp_path):
    saved={m:dict(empty=dict(roots=[],count=0),title=dict(roots=[],count=1),
                  skill=dict(roots=['E1'],count=1))
           for m in [k for k,_ in blind.MODELS]+['consensus','location']}
    entries=[dict(id=str(i),panel=panel,arms=dict(empty=[1],title=[],skill=[1]),
                  data=dict(candidates=[1],roots=[dict(root_id='E1'),dict(root_id='E2')]),
                  expected=['E2'],carried=saved)
             for i,panel in enumerate(('fresh-operations','pooled-operations'))]
    for i in range(2):
        for model,_ in blind.MODELS:
            blind.write(tmp_path/model/str(i)/'grades.json',dict(grades=[dict(root='E2')]))
    blind.summarize(entries,tmp_path)
    rows=blind.read(tmp_path/'consensus.json')
    assert [(rows[g][0]['roots'],rows[g][0]['locatable']) for g in ('empty','title','skill')]==[
        (['E2'],1),([],1),(['E1','E2'],2)]
