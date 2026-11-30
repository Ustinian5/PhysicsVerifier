import json

import pytest
from rule_framework import scoped_experience as prompts, verifier_english as english
from scripts.release_scoped_libraries import materialize


def test_corroboration_requires_a_real_independent_line():
    value=dict(decision='supported',finding='Different units were added.',public_step=2,
               principle=dict(relation='Terms in a sum have the same dimension.',
                              prerequisites='A student reports a sum.',failure_operation='Add unlike dimensions.'))
    with pytest.raises(ValueError):
        prompts.validate_witness(value,steps=['One line.'])
    prompts.validate_witness(dict(value,public_step=1),steps=['One line.'])
    with pytest.raises(ValueError):
        prompts.validate_witness(dict(value,decision='uncertain'),steps=['One line.'])


def test_multiple_historical_roots_share_one_case_and_bind_both_other_formats():
    source=dict(id='source',question='Calculate the interval.',context='A clock is supplied.',
                prediction='Historical student answer',official_reference='PRIVATE REFERENCE')
    taxonomy={'domains':[dict(id='mechanics',name='Mechanics',summary='Physical motion.',
                     topics=[dict(id='time',name='Time',summary='Time intervals.',rules=[])])]}
    case=dict(source='source',topic=dict(domain='Mechanics',topic='Time'),type='calculation')
    card=dict(title='Elapsed time',when='Two events have stated times.',
              test='Subtract the initial time from the final time.',accepts='A consistent change of units.')
    items=[(key,dict(case,cause=key,decision=dict(decision='transfer',finding='Finding '+key,card=card)),key)
           for key in ('first','second')]
    view=materialize({'source':source},taxonomy,items)
    case,=view['cases']
    assert len(view['skills'])==len(view['source_roots'])==2
    assert [r['id'] for r in json.loads(english.review_text(case['text']))['key_errors']]==['first','second']
    assert source['context'] in case['text'] and source['prediction'] in case['text']
    assert 'PRIVATE REFERENCE' not in json.dumps(view) and 'Finding first' not in view['skills'][0]['text']
    assert not taxonomy['domains'][0]['topics'][0]['rules']
