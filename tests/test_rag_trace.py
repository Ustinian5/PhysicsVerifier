import json
import pytest

from scripts import rag_trace as trace
from scripts.rag_evidence_audit import masked

CASE = dict(summary='Historical spring', key_errors=[dict(message='Energy loss on both legs',
                                                           correction='Include the full path')])
TARGET = dict(question='What is the loss?',context='',answer_lines=[[1,'The path is x.'],[2,'Answer: zero']])
FIRST = [dict(message='Check the path',evidence=dict(quote='path is x.'))]


def example(case=CASE):
    return trace.turns('instruction',TARGET,FIRST,case)


def record(**update):
    d = dict(case_id='C1',use='applied',source_quote='Include the full path',transfer='Both legs have friction',
             target=dict(line=1,quote='path is x.'),test='The two legs give 2x.',verdict='already_reported',
             diagnoses=[])
    return dict(d,**update)


def test_paired_inputs_and_blinding():
    off, on = example(None), example()
    assert off[0]==on[0] and off[-1]==on[-1] and off[1]!=on[1]
    assert set(json.loads(on[-1]['content']))=={'current_submission','first_review'}
    assert json.loads(on[-1]['content'])['first_review']==FIRST
    row = dict(id='paper',question='question',context='',prediction='a',roots=[])
    mapping, data = masked(row,{a:dict(diagnostics=FIRST) for a in ('pure','expert')})
    assert len(mapping)==2 and all(set(c)=={'id','message','quote'} for c in data['candidates'])
    assert all(a not in json.dumps(data) for a in ('pure','expert','C1'))


def test_unverified_use_not_silently_accepted():
    assert trace.inspect_record(record(),example())['flags']==[]
    bad = record(source_quote='not in the case',target=dict(line=2,quote='path is x.'))
    res = trace.inspect_record(bad,example())
    assert res['flags']==['source_quote','line_mismatch'] and res['matched_lines']==[1]
    assert trace.inspect_record(record(),example(None))['flags']==['invented_case']
    assert not trace.inspect_record(record(case_id=None,use='absent',source_quote=None),example(None))['flags']
    assert not trace.inspect_record(record(use='skipped'),example())['flags']
    assert 'case_status' in trace.inspect_record(record(use=None),example())['flags']


def test_diagnosis_separate_and_single():
    assert trace.inspect_record(record(),example())['diagnostics']==[]
    res = trace.inspect_record(record(verdict='new_error',diagnoses=['Independent error']),example())
    assert res['diagnostics']==[dict(message='Independent error',evidence=dict(quote='path is x.'))]
    assert 'verdict_conflict' in trace.inspect_record(record(verdict='new_error'),example())['flags']
    with pytest.raises(ValueError):
        trace.inspect_record(record(diagnoses=['a','b']),example())


def test_separate_method_calls():
    from scripts import rag_methods as m
    source = m.messages('extract',dict(historical_review=CASE))
    assert json.loads(source[-1]['content'])=={'historical_review':CASE}
    method = dict(trigger='motion',operation='sum paths',criterion='positive length')
    assert m.methods(dict(methods=[method,method]))==[method,method]
    with pytest.raises(ValueError):
        m.methods(dict(methods=[method]))
    with pytest.raises(ValueError):
        m.check(dict(verdict='new_error',diagnoses=[]))
