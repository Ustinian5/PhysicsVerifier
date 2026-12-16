import json
import unittest

from scripts import (judge33_claims as policy, run_claims33, score_claims33,
                     attribution_claims33 as att, consensus_claims33 as strict)


def fixture():
    row = dict(id='s',question='Position?',context='',prediction='Let a = 1.\nChoose b = 3.',
               roots=[dict(root_id=k,quote=q,claim='wrong sign',correct_relation='negative',
                           reason='opposite slope',premises='linear') for k,q in
                      [('E1','a = 1'),('E2','b = 3')]])
    choices={k:dict(support=k+' negative',contradicts=k+' positive',nearby=k+' constant')
             for k in ('E1','E2')}
    return row,choices


def view(method,targets):
    row,cards=fixture()
    mapping=policy.checklist(row,cards,method)[1]
    codes=[k for k,(root,role) in mapping.items() if role=='support' and root in targets]
    return policy.validate(row,cards,method,dict(claim='the sign',codes=codes))


class Claims(unittest.TestCase):
    def test_three_ways_are_blind(self):
        row,cards=fixture()
        job=dict(diagnosis=dict(message='change the sign',quote='a = 1'),
                 hidden='judge1',arm='secret',label=['E1'])
        for method in policy.VIEWS:
            msg=policy.messages(row,job,cards,method)
            user=json.loads(msg[1]['content'])
            self.assertTrue({'critic','quoted_student_words','items'}<=user.keys())
            self.assertFalse({'arm','hidden','label'}&user.keys())
            self.assertNotIn('secret',msg[1]['content'])
            if method=='blind':
                self.assertEqual(set(user['items'][0]),{'issue','positions'})
                self.assertNotIn('verified_fact',msg[1]['content'])
                self.assertNotIn('support',msg[1]['content'])

    def test_choice_and_direction(self):
        row,cards=fixture()
        for method in policy.VIEWS:
            x=view(method,['E1','E2'])
            self.assertEqual(x['bench_anchors'],[[1,1],[2,2]])
            self.assertEqual(x['effective_decision']['root_ids'],['E1','E2'])
            self.assertEqual(view(method,[])['effective_decision']['root_ids'],[])
        obj=policy.validate(row,cards,'blind',dict(claim='x',codes=[
            code for code,(root,direction) in policy.checklist(row,cards,'blind')[1].items()
            if direction=='contradicts']))
        self.assertFalse(obj['effective_decision']['root_ids'])
        for codes in (['2C','2A'], ['XX'], [1], 'A', ['1A','1A']):
            with self.assertRaises(ValueError):
                policy.validate(row,cards,'blind',dict(claim='x',codes=codes))

    def test_missing_view_and_disagreement(self):
        row,_=fixture()
        a=view('test',['E1'])
        b=view('blind',[])
        c=run_claims33.base.fallback('x')
        for v1,v2,v3,result in [(a,b,c,None),(a,a,c,['E1']),(b,b,c,[]),(a,c,c,None),(b,b,a,[])]:
            x=dict(zip(policy.VIEWS,(v1,v2,v3)))
            merged=policy.votes(row,x)
            ballots={k:{'key':v} for k,v in dict(x,vote=merged).items()}
            actual,ties=score_claims33.adjudicate(ballots)
            d=actual['vote']['key']
            if result is None:
                self.assertEqual(d['location_status'],'content_failure')
            else:
                self.assertEqual(d['effective_decision']['root_ids'],result)

    def test_root_specific_vote_and_anchor(self):
        row,_=fixture()
        triple=dict(blind=view('blind',['E1','E2']),test=view('test',['E2']),direction=view('direction',[]))
        x=policy.votes(row,triple)
        self.assertEqual(x['effective_decision']['root_ids'],['E2'])
        self.assertEqual(x['bench_anchors'],[[2,2]])
        row['prediction'] += '\nb = 3'
        with self.assertRaises(ValueError):
            policy.votes(row,triple)

    def test_strict_approval_not_per_diagnosis(self):
        row,_=fixture()
        votes={v:{'a':view(v,['E1','E2'] if v!='test' else ['E2'])} for v in policy.VIEWS}
        panel=dict(jobs=dict(a=dict(i=1)))
        self.assertEqual(strict.consensus([row],panel,votes)['a']['effective_decision']['root_ids'],['E2'])
        votes['blind']['a']=run_claims33.base.fallback('invalid')
        self.assertEqual(strict.consensus([row],panel,votes)['a']['location_status'],'content_failure')

    def test_question_visible_to_critic(self):
        row,_=fixture()
        initial={'a':view('test',['E1','E2']),'b':view('test',[])}
        jobs={k:dict(i=1,diagnosis=dict(message='keep the sign',quote='do not show')) for k in initial}
        panel=dict(jobs=jobs)
        qs={'s':{r:dict(test=r+'?',exclude='a different sign') for r in ('E1','E2')}}
        mapping,tasks=att.targeted([row],panel,initial,qs)
        self.assertEqual(len(tasks),2)
        self.assertEqual(mapping['b'],{})
        for task in tasks.values():
            user=json.loads(task[3][1]['content'])
            self.assertEqual(set(user),{'critic_message','question','exclude'})
            self.assertNotIn('do not show',task[3][1]['content'])
        results={h:att.validate(dict(ground='reason',attribution='supported' if r=='E1' else 'missing'))
                 for r,h in mapping['a'].items()}
        final=att.resolve([row],panel,initial,mapping,results)
        self.assertEqual(final['a']['effective_decision']['root_ids'],['E1'])
        self.assertEqual(final['b'],initial['b'])
        results[mapping['a']['E2']]=run_claims33.base.fallback('bad')
        self.assertEqual(att.resolve([row],panel,initial,mapping,results)['a']['location_status'],'content_failure')
        with self.assertRaises(ValueError):
            att.validate(dict(ground='vague',attribution='yes'))


class Packaging(unittest.TestCase):
    def test_release_without_history(self):
        from pathlib import Path
        import subprocess
        import sys
        from tempfile import TemporaryDirectory
        from scripts import package_claims33 as pack

        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            pack.earlier.extract(p)
            pack.modules(p)
            row, options = fixture()
            row['gt']=[dict(error_id='s/'+q['root_id'],start_char=row['prediction'].index(q['quote']),
                            end_char=row['prediction'].index(q['quote'])+len(q['quote'])) for q in row['roots']]
            row['unresolved']=[]
            pack.save(p/'bench.json',dict(labels=[row]))
            pack.save(p/'claims.json',dict(items={row['id']:options},model={}))
            pack.save(p/'manifest.json',{'history/main.json':'removed','verdicts.json':'removed'})
            code="""import claims as cli
from frozen import policy, claims
rows,items=cli.verify(True)
d=cli.prior.custom_panel(rows,[dict(id='s',diagnostics=[dict(message='sign error',quote='a = 1')])])
cli.runbook.ARMS=('submission',)
jobs=claims.tasks(rows,d,items['items'])
assert len(jobs)==3
out={}
for key,method,row,msg,h,validate in jobs:
    codes=[s for s,(i,j) in policy.checklist(row,items['items']['s'],method)[1].items() if i=='E1' and j=='support']
    out[method]={key:validate(dict(claim='negative',codes=codes))}
votes=cli.assemble(rows,d,out)
merged,ties=claims.adjudicate(votes)
assert not ties
assert cli.runbook.grade(rows,d,merged['vote'])['totals']['submission']['hits']==1
"""
            subprocess.run([sys.executable,'-S','-B','-c',code],cwd=p,check=True)
            subprocess.run([sys.executable,'-B','-c',
                'from frozen import claim_report as r; assert r.scoring.stats.concordance is r.stats.concordance'],
                cwd=p,check=True)
