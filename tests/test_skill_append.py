import json

import pytest

from scripts import skill_append as add


def test_only_material_varies_and_neither_arm_sees_grading():
    first = [{'message':'initial','evidence':{'quote':'first'}}]
    paper = dict(row=dict(question='question',context='',prediction='first\n\nsecond',roots=['hidden']),
                 first=dict(diagnostics=first),cards=[dict(title='method',text='test')],votes=['hidden'])
    cfg = add.read(add.base.DESIGN/'protocol.json')
    empty, skill = [add.request(paper,arm,cfg,'prompt') for arm in ('empty','skill')]
    left, right = [json.loads(job['messages'][1]['content']) for job in (empty,skill)]
    assert right.pop('historical_skills') == paper['cards']
    assert left.pop('historical_skills') == []
    assert left == right and set(left) == {'question','context','student_passages','first_review'}
    assert left['first_review']==first
    check = add.validator(skill)
    assert check(dict(additions=[]))==[]
    assert check(dict(additions=[dict(passage=2,message='new')]))==[
        dict(message='new',evidence=dict(quote='second'))]
    for invalid in [0,-1,3,True,'1']:
        with pytest.raises(ValueError):
            check(dict(additions=[dict(passage=invalid,message='invalid')]))
    with pytest.raises(ValueError):
        check(dict(additions=[dict(passage=1,message='too many')]*3))


def test_repeated_claim_cannot_raise_hits():
    rows, examples, _, _ = add.base.judge.controls()
    row, = rows
    d = examples[row['id'],'pure']['diagnostics'][0]
    vote = dict(span=None,effective_decision=dict(disposition='same_root',root_ids=['E1'],
                source_quote=d['evidence']['quote'],rationale='Same error.'))
    first = dict(diagnostics=[d],failed=False,status='complete')
    pure = add.score(row,first,[vote])
    both = add.score(row,dict(first,diagnostics=[d,d]),[vote,vote])
    assert pure['hits']==both['hits']==1
    assert pure['locatable']==1 and both['locatable']==2


def test_search_hints_use_only_visible_text_and_skip_first_quote():
    test = (add.DESIGN/'compact.txt').read_text().splitlines()[0]
    paper = dict(row=dict(prediction='pivot = 1\n\nangular acceleration = 2\n\nrotation\n\ncentripetal'),
                 first=dict(diagnostics=[dict(evidence=dict(quote='pivot = 1'))]),
                 cards=[dict(test=test)])
    result = add.anchor(paper)['cards']
    assert result[0]['search_hints_only_not_error_labels']==[2,4]
    paper['row'].update(roots=['hidden'],id='changed',reference='pivot')
    assert add.anchor(paper)['cards']==result


def test_screen_cannot_add_reorder_or_repeat_findings():
    items = [dict(message='A'),dict(message='B')]
    validate = add.screen_validator(items)
    assert validate(dict(keep=[2])) == items[1:]
    assert validate(dict(keep=[])) == []
    for bad in [[True],[0],[-1],[3],[1,1],[2,1],'1',None]:
        with pytest.raises(ValueError):
            validate(dict(keep=bad))


def test_witness_publishes_only_disproved_passages():
    body = dict(messages=[{},dict(content=json.dumps(dict(test_slots=2,student_passages=[[1,'one'],[2,'two']])))])
    parse = add.witness_validator(body)
    err = dict(passage=2,verdict='error',message='contradiction')
    assert parse(dict(tests=[dict(passage=0,verdict='unknown'),err])) == [
        dict(message='contradiction',evidence=dict(quote='two'))]
    for bad in [[err]*3,[dict(err,passage=0)],[dict(err,verdict='maybe')]]:
        with pytest.raises(ValueError):
            parse(dict(tests=bad))


def test_novel_requires_a_single_valid_finding_or_explicit_abstention():
    body = dict(messages=[{},dict(content=json.dumps(dict(student_passages=[[1,'one']])))])
    parse = add.novel_validator(body)
    assert parse(dict(passage=0,message='')) == []
    assert parse(dict(passage=1,message='false')) == [dict(message='false',evidence=dict(quote='one'))]
    for bad in [dict(passage=False,message=''),dict(passage=0,message='error'),dict(additions=[])]:
        with pytest.raises(ValueError):
            parse(bad)
