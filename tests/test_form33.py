import json
import unittest

from scripts import form33_report as report
from scripts import form33_run as run
from scripts import form33_template as template
from scripts import form33_policy as policy

src=run.src


def row():
    return dict(id='paper1',context='common',question='How?',prediction='assume X.\nthen Y.',
            roots=[dict(root_id='E1',quote='assume X.',claim='uses X',premises='wet',reason='x',correct_relation='not X'),
                   dict(root_id='E2',quote='then Y.',claim='uses Y',premises='dry',reason='y',correct_relation='not Y')])


class Formatting(unittest.TestCase):
    def test_only_output_edited(self):
        prompt='Check the solution.\n\nOutput\n'+'error and justification'
        original=[dict(role='system',content=prompt),dict(role='user',content='the student')]
        for f in src.isolated,template.revised:
            msgs=f(original)
            self.assertEqual(original[0]['content'],prompt)
            self.assertTrue(msgs[0]['content'].startswith('Check the solution.\n\nOutput\n'))
            self.assertEqual(msgs[1],original[1])
            self.assertIn('Correction:',msgs[0]['content'])
        template_item=next(json.loads(s) for s in template.FORMAT.splitlines() if s.startswith('{'))
        item=src.prev.model.direct.validate(template_item)[0]
        self.assertEqual(set(item),{'message','evidence','reference_ids'})
        self.assertEqual(len(src.markup(item['message'])),3)
        del item['evidence']
        with self.assertRaises(ValueError):
            src.prev.model.direct.validate(template_item)

    def test_lossless_not_rewrite(self):
        text='Use g=9.8, but g=10 is approximate.\n Hence it is fine.'
        parts=src.pieces(text)
        self.assertEqual(''.join(parts),text)
        self.assertIn('g=9.8',parts[0])
        request=src.annotate(text)
        self.assertEqual(''.join(t for n,t in json.loads(request[1]['content'])),text)
        self.assertNotIn('verified_errors',request[1]['content'])
        d=dict(message=text,quote='wrong quote')
        rec=policy.record(d,dict(A=[1],B=[2],C=[]))
        a,b=[policy.messages(row(),rec,m) for m in ('text','roles')]
        self.assertEqual(a[0],b[0])
        x,y=[json.loads(msg[1]['content']) for msg in (a,b)]
        self.assertNotIn('wrong quote',str(y))
        self.assertEqual(y.pop('roles'),rec['roles'])
        self.assertEqual(x,y)
        for ids in ([True],[1,1],[0],[9],['2'],None):
            with self.assertRaises(ValueError):
                src.validate_tags(3,dict(A=ids,B=[],C=[]))

    def test_native_and_missing_tags(self):
        d=dict(message='Claim: a | Reason: b | Correction: c')
        self.assertEqual(policy.record(d,native=True),dict(segments=['a','b','c'],roles=dict(A=[1],B=[2],C=[3])))
        for malformed in ['claim a','Claim: a | Reason: b | Correction: ','Claim: a | Reason: b | Reason: c | Correction: d']:
            fallback=policy.record(dict(message=malformed),native=True)
            self.assertEqual(fallback,dict(segments=[malformed],roles={}))
            views=[policy.messages(row(),fallback,m) for m in ('text','roles')]
            self.assertEqual(views[0],views[1])
        bad=policy.record(d,src.base.fallback('bad roles'))
        self.assertEqual(bad['roles'],{})
        self.assertEqual(''.join(bad['segments']),d['message'])

    def test_independent_decisions(self):
        r=row()
        panel=dict(jobs={'d':dict(i=1,diagnosis={'message':'x'},arm='hidden',label=['E1'])})
        links,jobs=policy.tasks([r],panel,dict(d=dict(segments=['note'],roles=dict(A=[1],B=[],C=[]))))
        self.assertEqual(len(jobs),3)
        codes={v['root_id']:k for k,v in policy.items(r).items()}
        def compare(conflicts,missing=False):
            ratings={}
            for h,(k,m,x,msg,_,fn) in jobs.items():
                self.assertNotIn('hidden',str(msg))
                value=dict(basis='test',accept=list(codes.values()))
                if m=='challenge':
                    value.update(accept=[codes['E1']],conflict=conflicts)
                ratings[h]=src.base.fallback('failed') if m=='challenge' and missing else fn(value)
            return policy.combine([r],panel,links,ratings)
        self.assertEqual(compare([])['both']['d']['effective_decision']['root_ids'],['E1'])
        self.assertEqual(compare([])['veto']['d']['effective_decision']['root_ids'],['E1','E2'])
        self.assertEqual(compare([codes['E2']])['veto']['d']['effective_decision']['root_ids'],['E1'])
        self.assertEqual(compare([],True)['veto']['d']['location_status'],'content_failure')
        with self.assertRaises(ValueError):
            compare([codes['E1']])
        for bad in [['R0'],['R1','R1'],['E1'],[1]]:
            with self.assertRaises(ValueError):
                policy.validate(r,'text',dict(basis='x',accept=bad))

    def test_arms_restored_on_error(self):
        arms=src.base.ARMS
        with self.assertRaises(ValueError):
            report.grade([row()],dict(groups=[],jobs=dict(a={})),{})
        self.assertEqual(src.base.ARMS,arms)


class Deployment(unittest.TestCase):
    def test_offline_entry_without_strong_decisions(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        import subprocess
        import sys
        from scripts import package_form33 as pack

        r=row()
        r['gt']=[dict(error_id=r['id']+'/'+e['root_id'],start_char=r['prediction'].index(e['quote']),
                      end_char=r['prediction'].index(e['quote'])+len(e['quote'])) for e in r['roots']]
        r['unresolved']=[]
        rec=dict(message='Claim: X | Reason: contradiction | Correction: not X',quote='assume X.')
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            pack.modules(p)
            pack.save(p/'bench.json',dict(labels=[r]))
            pack.save(p/'manifest.json',{})
            cfg=dict(serving=dict(parallel_requests=2))
            theta=dict(fold={'paper1':0},weights={'0':[-1,3]+[0]*(len(pack.cal.FEATURES)-1)})
            pack.save(p/'config.json',dict(roles=cfg,review=cfg,coefficients=theta))
            pack.save(p/'input.json',[dict(id=r['id'],diagnostics=[rec,rec])])
            code="""from types import SimpleNamespace
from pathlib import Path
import form
rows,config=form.verify()
code=next(k for k,v in form.policy.items(rows[0]).items() if v['root_id']=='E1')
calls=[]
def stub(port,tokenizer,model,msg,*args,validator):
    calls.append(msg)
    if msg[0]['content']==form.source.TAGS:
        return dict(A=[1],B=[1],C=[1]),{}
    v=dict(basis='proof',accept=[code])
    if msg[0]['content']==form.policy.CHALLENGE:
        v['conflict']=[]
    return v,{}
form.old.load_tokenizer=lambda _:None
form.old.request=stub
for mode in ['free','native']:
    a=SimpleNamespace(submissions=Path('input.json'),weights=None,out=Path(mode),form=mode,port=0)
    for _ in range(2):
        form.infer(a,rows,config)
    grades=form.old.data(mode+'/grades.json')
    assert set(grades)==set(form.policy.METHODS)|{'calibrated'}
    for g in grades.values():
        t=g['totals']['submission']
        assert t['hits']==1 and t['published']==2
assert len(calls)==7 and not Path('history.json').exists()
ref=form.policy.project(rows[0],{'E1'},'valid')
empty=form.policy.project(rows[0],set(),'abstain from credit')
bad=form.runbook.fallback('invalid')
main=dict(enumerate([ref,empty,empty,ref,ref,ref]))
other=dict(enumerate([ref,empty,empty,ref,ref,empty]))
answers={name:dict(enumerate([empty,ref,bad,ref,empty,empty])) for name in form.policy.VIEWS}
answers['text'][4]=ref
stats=form.agreement(dict(answers,judge1=main,judge2=other))
assert stats==dict(total=6,reference_agreed=5,valid_triples=4,no_exact_view=2,unanimous=3,
                   shared_error=2,shared_extra_credit=1,shared_missed_credit=1,shared_other=0)
"""
            subprocess.run([sys.executable,'-B','-S','-c',code],cwd=p,check=True,stdout=subprocess.DEVNULL)


class Calibration(unittest.TestCase):
    def test_no_held_out_paper_labels_used(self):
        from scripts import calibrate_form33 as cal
        from scripts import package_form33 as pack
        from unittest.mock import patch
        import numpy as np

        def fit_checked():
            # Some Accelerate builds raise spurious flags for small products. Verify every
            # fitted coefficient independently rather than relying on a backend warning.
            args=rows,panel,entries,votes,judge,split
            with np.errstate(divide='ignore',invalid='ignore',over='ignore'):
                result=cal.fit(*args)
            with patch.object(cal,'logistic',pack.logistic):
                independent=cal.fit(*args)
            for k,b in result['weights'].items():
                self.assertTrue(np.isfinite(b).all())
                np.testing.assert_allclose(b,independent['weights'][k],rtol=0,atol=1.e-12)
            return result

        rows=[dict(row(),id='p'+str(i)) for i in range(10)]
        panel=dict(jobs={str(i):dict(i=i+1,diagnosis=dict(message='contradicts X',quote='assume X.'))
                         for i in range(10)})
        entries={k:policy.record(j['diagnosis'],dict(A=[1],B=[1],C=[])) for k,j in panel['jobs'].items()}
        votes={m:{k:dict(policy.policy.project(rows[j['i']-1],{'E1'},'explicit'),conflicts=[])
                  for k,j in panel['jobs'].items()} for m in policy.VIEWS}
        split={r['id']:i%5 for i,r in enumerate(rows)}
        judge={k:dict(disposition='same_root',root_ids=['E1']) for k in panel['jobs']}
        fitted=fit_checked()
        # Alter every label in the held-out fold. Its deployed weights cannot change.
        for k in ('0','5'):
            judge[k]=dict(disposition='other_claim',root_ids=[])
        altered=fit_checked()
        self.assertEqual(fitted['weights']['0'],altered['weights']['0'])
        self.assertNotEqual(fitted['weights']['1'],altered['weights']['1'])
        self.assertEqual(set(cal.apply(rows,panel,entries,votes,altered)),set(judge))
