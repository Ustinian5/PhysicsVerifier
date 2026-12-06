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
