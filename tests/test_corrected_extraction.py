import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import run_corrected_extraction as e
from tests.test_experience_first_120b import ROWS, TAXONOMY

REFERENCE = dict(label=['参考', ''], context='Given condition <|end|>',
                 marking=[dict(desc='Use the original condition.', pt=0.75), dict(desc='Check units.', pt=0.25)])


class ExtractionTests(unittest.TestCase):
    def test_delivery_evidence_checks_the_actual_reference_even_for_a_no_error_review(self):
        row = dict(id='item', question='Find the mean speed.', prediction='A line.\nAnother line.',
                   official_reference=REFERENCE)
        fields = dict(e.reference_fields(REFERENCE), sample_id=row['id'], question=row['question'],
                      prediction_lines=[dict(line=1,text='A line.\n'),dict(line=2,text='Another line.')])
        tokens = [7, 19, 27]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record = dict(id=row['id'], value={'semantic_audit':{'status':'no_error_found'}}, evidence=[])
            def save(stage, visible):
                path = root/'raw'/stage/'key'/'request_001.json'
                e.write(path,dict(status='received',request={'messages':[{},dict(content=json.dumps(visible))]},
                                  response={'prompt_token_ids':tokens}))
                ev = dict(file=str(path.relative_to(root)), sha256=e.sha(path))
                e.write(root/'decoded'/stage/(e.digest(row['id'])+'.json'), dict(evidence=ev,
                        effective_input=dict(sha256=e.digest(tokens),
                        construction_reference_sha256=e.digest(e.reference_fields(REFERENCE)))))
                return ev
            record['evidence'] = [save('extract_experience',fields), save('repair_experience',fields)]
            self.assertEqual(e.verify_review_delivery(root,row,record),2)
            record['evidence'][1] = save('repair_experience', dict(fields, **{e.MARKING:[]}))
            with self.assertRaisesRegex(ValueError, 'Incomplete construction reference'):
                e.verify_review_delivery(root,row,record)

    def source_fixture(self, drift=False):
        tasks=[{'role':'build','row':{'id':str(i),'question':'q'+str(i),'answer':'SECRET'}} for i in range(2000)]
        tasks.append({'role':'heldout','row':{'id':'test','question':'DO NOT READ'}})
        config={'generator_config':{'fixed':'sampling'}}
        def read(path):
            if path.name=='tasks.json':return tasks
            if path.name=='execution_status.json':return {'state':'generation_finished'}
            i=int(path.stem);row=tasks[i]['row']
            return {'signature':'drift' if drift else e.digest([row,config['generator_config']]),
                    'state':'incomplete' if i==1999 else 'complete','finish_reason':'length' if i==1999 else 'stop',
                    'prediction':'student','evidence':{'file':'raw/'+str(i),'sha256':'hash'}}
        return config,read

    def test_frozen_build_only_and_no_reference_leak(self):
        config,read=self.source_fixture()
        with patch.object(e.c,'verify',return_value={'configuration':config}),patch.object(e,'read',side_effect=read),\
                patch.object(e,'sha',return_value='hash'),patch.object(e.c.corpus,'evidence_valid') as check:
            rows,failed,proof=e.build_rows(Path('/source'))
        self.assertEqual(len(rows),1999)
        self.assertEqual(failed,[{'id':'1999','state':'incomplete','finish_reason':'length'}])
        self.assertEqual(check.call_count,2000)
        self.assertEqual(len(proof),4000)
        self.assertTrue(all(set(x)=={'id','question','prediction','context','answer'} and x['answer']==x['context']=='' for x in rows))
        self.assertNotIn('SECRET',str(rows));self.assertNotIn('DO NOT READ',str(rows))

    def test_generation_signature_drift_stops(self):
        config,read=self.source_fixture(drift=True)
        with patch.object(e.c,'verify',return_value={'configuration':config}),patch.object(e,'read',side_effect=read):
            with self.assertRaisesRegex(ValueError,'Generation drift'):e.build_rows(Path('/source'))

    def test_prior_raw_is_reused_only_for_an_identical_request_without_new_units(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            req = {'model':'frozen', 'messages':[{'role':'user','content':'exact private input'}]}
            raw = dict(model='frozen', prompt_token_ids=[1,2,3])
            old = root/'prior.json'
            e.write(old, dict(status='received', request=req, response=raw))
            ref = {'path':str(old), 'sha256':e.sha(old)}
            registry = root/'registry.json'
            e.write(registry,dict(received={'q':{'extract_experience':ref,'repair_experience':ref}}))
            cfg = dict(model='frozen',prior_review_calls=dict(path=str(registry),sha256=e.sha(registry)))
            payload = dict(sample=dict(official_reference=REFERENCE))
            for stage, form in [('extract_experience',payload), ('repair_experience',dict(original=payload))]:
                saved, ev = e.previous_response(root/'new',cfg,stage,'q',form,req)
                self.assertEqual(saved,raw)
                self.assertEqual((root/'new'/ev['file']).resolve(),old.resolve())
                with self.assertRaisesRegex(ValueError,'different actual request'):
                    e.previous_response(root/'new',cfg,stage,'q',form,dict(req,temperature=1))
            changed = dict(sample=dict(official_reference=dict(REFERENCE,unit=['m'])))
            self.assertIsNone(e.previous_response(root/'new',cfg,'extract_experience','q',changed,req))

    def test_prepared_input_tamper_stops(self):
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp)/'construction';source=Path(temp)/'source'
            e.write(source/'plan.json',{'configuration':{'split_path':'../source_screen/split.json'}})
            with patch.object(e,'build_rows',return_value=([{'id':'a'}],[],{})), \
                 patch.object(e.scope,'source_scope',return_value=dict(registered=['a'],excluded={},evidence={})), \
                 patch.object(e,'build_references',return_value=({'a': REFERENCE},{})):
                e.prepare(out,source)
            e.verify(out)
            e.write(out/'inputs.json',[{'id':'tampered'}])
            with self.assertRaisesRegex(ValueError,'Input drift'):e.verify(out)

    def test_new_and_historical_plans_use_their_own_review_and_repair_prefix(self):
        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / 'source'
            output = Path(temp) / 'construction'
            e.write(source / 'plan.json', {'configuration': {'split_path':'../source_screen/split.json'}})
            with patch.object(e, 'build_rows', return_value=(ROWS[:1], [], {})), \
                 patch.object(e.scope,'source_scope',return_value=dict(registered=[ROWS[0]['id']],excluded={},evidence={})), \
                 patch.object(e, 'build_references', return_value=({ROWS[0]['id']: REFERENCE},{})):
                e.prepare(output, source)
            config = e.verify(output)['configuration']

        original = dict(sample=dict(ROWS[0], official_reference=REFERENCE), taxonomy=TAXONOMY, max_rules_per_sample=2)
        repair = dict(original=original, draft={'_unparsed_response_text': 'bad JSON'},
                      validation_error='Invalid error ID/type')
        archive = e.old.Journal.__new__(e.old.Journal)
        current_system = e.AUDIT_PROMPT_FILE.read_text(encoding='utf-8').rstrip('\n')
        self.assertEqual(config['audit_system_prompt'], current_system)
        self.assertNotEqual(current_system, archive.messages('extract_experience', original)[0]['content'])
        # Once prepared, even a repair must take its prompt from the plan, not from a live file.
        with patch.object(e, 'AUDIT_PROMPT_FILE', output / 'absent.txt'):
            for stage, payload in [('extract_experience', original), ('repair_experience', repair)]:
                old_messages = archive.messages(stage, payload)
                self.assertEqual(e.request_messages(stage, payload, {}), old_messages)
                previous = e.request_messages(stage, payload, {'audit_system_prompt': '上版首审'})
                self.assertEqual(previous, [{'role':'system', 'content':'上版首审'}, *old_messages[1:]])
                current = e.request_messages(stage, payload, config)
                self.assertEqual(current[0]['content'], current_system)
                self.assertNotIn('<|end|>', current[1]['content'])
                fields = json.loads(current[1]['content'])
                self.assertEqual(fields.pop(e.en.EXAM_REFERENCE), ['参考', ''])
                self.assertEqual(fields.pop(e.BACKGROUND), REFERENCE['context'])
                self.assertEqual(fields.pop(e.MARKING), REFERENCE['marking'])
                self.assertEqual(fields, json.loads(old_messages[1]['content']))
                label_only = dict(config)
                del label_only['reference_profile']
                self.assertNotIn(e.MARKING, json.loads(e.request_messages(stage, payload, label_only)[1]['content']))
                if stage == 'repair_experience':
                    self.assertEqual(current[:2], e.request_messages('extract_experience', original, config))
                    self.assertEqual(current[2], old_messages[2])
                    self.assertIn('structural validation', current[-1]['content'])
            self.assertEqual(e.request_messages('taxonomy', TAXONOMY, config)[0]['content'], e.en.TAXONOMY)

    def test_original_prompt_and_received_prefix_replay(self):
        payload={'domains':[{'id':'d','name':'Physics','topics':[]}]}
        with tempfile.TemporaryDirectory() as temp:
            out=Path(temp);cfg={'model':'fixed-model','max_tokens':16384,'fixed_date':'2026-11-07',
                              'max_request_input_bytes':400000}
            journal=e.c.corpus.Journal(out,cfg,None)
            messages=e.old.flow.experience_120b_messages('taxonomy',payload)
            body=e.c.corpus.r.request_body(cfg['model'],messages,16384,backend='vllm')
            body.update(stream=False,return_token_ids=True,reasoning_effort='medium');body.pop('stream_options',None)
            raw={'model':cfg['model'],'content':'placeholder'}
            path=out/'raw'/'taxonomy'/e.digest('d')[:24]/'request_001.json'
            e.write(path,{'status':'received','fingerprint':e.digest(['d',body,cfg]),'response':raw})
            with patch.object(e.c.corpus.harmony,'decode_response',return_value={'content':'{"domains":[]}'}),\
                    patch.object(e,'validate_effective_input',return_value={'passed':True}),\
                    patch.object(e.c.corpus.httpx,'Client',side_effect=AssertionError('Must not request again')):
                value,evidence=e.call(out,journal,None,'taxonomy','d',payload)
            self.assertEqual(value,{'domains':[]});self.assertEqual(evidence['sha256'],e.sha(path))


if __name__=='__main__':unittest.main()
