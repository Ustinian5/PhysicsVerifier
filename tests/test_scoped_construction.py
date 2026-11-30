import json

import pytest
from rule_framework import scoped_experience as prompts, verifier_english as english
from scripts.release_scoped_libraries import materialize
from scripts import review_scoped_publication as publication
from scripts import check_scoped_attribution as attribution
from scripts import resolve_scoped_disagreements as resolution
from scripts import compare_scoped_observables as observables
from scripts import build_measured_scoped_libraries as measured
from scripts import compare_relation_wording as wording
from scripts import review_construction_handoff as handoff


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


def test_withheld_publication_cannot_be_returned_as_an_unchanged_rule(tmp_path):
    from scripts.construction_quality_report import freeze, sha
    folder=tmp_path/'critic/items/key'
    for name, value in [('request',{}),('raw',{}),('result',dict(output={'decision':'withhold','reason':'Student was correct.'}))]:
        freeze(folder/(name+'.json'),value)
    receipt=dict(key='key',request_sha256=sha(folder/'request.json'),raw_sha256=sha(folder/'raw.json'),
                 output_sha256=sha(folder/'result.json'))
    freeze(tmp_path/'review.json',dict(action='keep',card={'title':'Bad transfer'},calls={'critic':receipt}))
    with pytest.raises(ValueError,match='Final card differs'):
        publication.verified(tmp_path,{'title':'Bad transfer'})


def test_corrected_student_or_an_invalid_alternative_cannot_publish():
    subject={'status':'error_stands'}
    test={'owner':'student','same_error':True,'check':'discriminates'}
    assert attribution.admits(subject,test)
    assert not attribution.admits({'status':'correct_or_corrected'},test)
    assert not attribution.admits(subject,dict(test,owner='reference_or_commentator'))
    assert not attribution.admits(subject,dict(test,same_error=False))
    assert not attribution.admits(subject,dict(test,check='also_rejects_correct'))
    assert not attribution.admits(subject,None)


def test_only_a_completed_conflicting_review_can_be_arbitrated():
    assert not resolution.disagreement(dict(admitted=False,subject=None,test=None))
    assert not resolution.disagreement(dict(admitted=False,subject={'status':'error_stands'},test=None))
    assert resolution.disagreement(dict(admitted=False,subject={'status':'correct_or_corrected'},test=None))
    assert resolution.disagreement(dict(admitted=False,subject={'status':'error_stands'},test={'check':'fails_to_test'}))
    assert not resolution.admits(dict(source='correct_or_superseded',entry='discriminating'))


def test_different_observables_or_a_counterexample_cannot_support_a_transfer():
    assert observables.admits(dict(comparison='contradiction',check='sound'))
    assert not observables.admits(dict(comparison='different_observables',check='sound'))
    assert not observables.admits(dict(comparison='contradiction',check='counterexample'))
    assert not observables.admits(None)


def test_applicability_and_source_comparison_have_separate_evidence():
    check={'decision':'keep'}; pair={'comparison':'contradiction','check':'undetermined'}
    assert measured.admitted(check,pair)
    assert not measured.admitted(check,dict(pair,comparison='consistent'))
    assert not measured.admitted({'decision':'revise'},pair)
    assert not measured.admitted(None,pair)


def test_replaying_a_mirrored_candidate_preserves_model_visible_key_order(tmp_path):
    source=tmp_path/'original.json'; mirror=tmp_path/'mirror.json'
    card=dict(title='Kinematics',when='Uniform motion',test='v is constant',accepts='Translated coordinates')
    source.write_text(json.dumps(card));mirror.write_text(json.dumps(card,sort_keys=True))
    assert list(measured.pilot_record(mirror,source))==list(card)
    assert list(measured.pilot_record(tmp_path/'fresh.json',source))==list(card)


def test_equivalence_ablation_changes_only_one_system_sentence():
    req=dict(messages=[dict(role='system',content=prompts.BOUNDED_RELATION_PROMPT),
                       dict(role='user',content='{"relation":"pV=nRT"}')],max_tokens=8192)
    changed=wording.changed_request(req)
    assert changed['messages'][0]['content'].replace(wording.NEW,wording.OLD)==req['messages'][0]['content']
    assert changed['messages'][1:]==req['messages'][1:] and changed['max_tokens']==req['max_tokens']


def test_revised_writer_sees_the_actual_narrowed_check_and_full_historical_answer(monkeypatch):
    history = dict(problem='Cooled body', student_answer_lines=['First claim', 'Corrected claim'],
                   construction_reference={'answer': 'Reference solution'})
    old_request = dict(messages=[dict(role='system', content='old'), dict(role='user', content='{}')],
                       max_tokens=8192)
    entry = dict(title='Heat balance', conditions='Closed system', invariant='Energy is conserved',
                 equivalence='Other consistent conventions')
    narrower = dict(title='Measured boundary heat', when='Closed body with a measured boundary flux')
    witness = dict(finding='A source-specific claim', principle={'failure_operation': 'Mixed conventions'})
    archive = {
        'witness': (dict(messages=[{}, {'content': json.dumps(history)}]), witness),
        'challenge': ({}, dict(decision='narrow', reason='Missing boundary', card=narrower)),
        'distill': ({}, dict(card={'title': 'Broader obsolete draft'})),
        'relation': (old_request, dict(entry=entry)),
    }
    monkeypatch.setattr(handoff, 'archived_call', archive.__getitem__)
    candidate = dict(decision='transfer', finding=witness['finding'], card=prompts.relation_card(entry))
    record = dict(calls={stage: stage for stage in archive}, decisions={'active': candidate})
    revised, decision = handoff.paired_request(record, 'active')
    submitted = json.loads(revised['messages'][1]['content'])
    assert decision == 'narrow' and submitted['reviewed_check'] == narrower
    assert submitted['historical_source'] == history
    assert submitted['proposed_principle'] == witness['principle']
    assert revised['max_tokens'] == old_request['max_tokens']
