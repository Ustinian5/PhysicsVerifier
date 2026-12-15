import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from copy import deepcopy

import numpy as np

from scripts import local_judge33_gold as g, run_local_judge33 as r, score_local_judge33 as scoring
from scripts import judge33_entailment as criterion
from rule_framework import step_match_lines as lines


def paper():
    root=dict(root_id="E1",claim="false sign",quote="x=1",premises="given",reason="sign",correct_relation="x=-1")
    return dict(id='s',question="find x",context="",prediction="x=1\nwhy\nx=1",roots=[root],unresolved=[],
                gt=[dict(error_id="s/E1",start_char=0,end_char=3,error_text="false sign",answer_quote="x=1",
                         span_valid=True,paragraph_valid=False,paragraph_index=-1)])


def rating(hit=True):
    return lines.validate(paper(),dict(disposition='same_root' if hit else 'other_claim',
                                      root_ids=['E1'] if hit else [],start_line=3,end_line=3,rationale='evidence'))


class Protocol(unittest.TestCase):
    def test_criterion_logic(self):
        row = paper()
        job = dict(diagnosis=dict(message="The sign is wrong. Use -1.",quote="x=1"))
        spec = g.card(['scope','positive','negative','sign&negative~equivalent','other','@,R3:repeat'],
                      row['prediction'],row['roots'][0])
        obj = dict(E1=dict(why='wrong sign, fixes it',veto='none',paths=[[1,2],[0]],anchor=2))
        def check():
            return criterion.validate(row,job,dict(E1=spec),obj)
        self.assertEqual(scoring.targets(check()),{'E1'})
        self.assertEqual(check()['span']['start'],8)
        obj['E1']['paths'] = [[1,0],[0]]
        self.assertFalse(scoring.targets(check()))
        obj['E1']['paths'] = [[1,0],[2]]
        self.assertTrue(scoring.targets(check()))
        obj['E1']['veto'] = 'wrong'
        self.assertFalse(scoring.targets(check()))
        obj['E1']['paths'] = [[3,0],[0]]
        with self.assertRaises(ValueError):
            check()
        obj.clear()
        with self.assertRaises(ValueError):
            check()

    def test_only_additive(self):
        row=paper()
        copy=deepcopy(row)
        spec=dict(diagnosis=dict(quote='x=1',message='sign'))
        a=r.messages(row,spec)
        b=r.messages(row,spec,{'E1':dict(scope='x')})
        self.assertEqual(a[0],b[0])
        body=json.loads(b[1]['content'])
        self.assertEqual(body['active_reference_roots'][0].pop('grading_supplement'),dict(scope='x'))
        self.assertEqual(json.loads(a[1]['content']),body)
        self.assertEqual(row,copy)

    def test_anchored_occurrence(self):
        row=paper()
        row['prediction']='x=2\nx=1\nx=1'
        root=dict(row['roots'][0],quote='x=2')
        item=g.card(['x','change','fix','claim&direction~equivalent','other','@,R3:repeat'],
                    row['prediction'],root)
        g.check_card(row,item)
        self.assertEqual(item['evidence'][1]['occurrence'],2)
        self.assertEqual(item['evidence'][1]['lines'],[3,3])
        self.assertEqual(item['sufficient_routes'],[['claim','direction'],['equivalent']])
        item['evidence'][1]['start']-=1
        with self.assertRaises(ValueError):
            g.check_card(row,item)

    def test_score_binding_and_duplicates(self):
        spec=dict(i=1,diagnosis=dict(quote='x=1',message='sign'))
        groups=[dict(i=1,arm=a,keys=['x','x'],status='complete',failed=False) for a in r.ARMS]
        panel=dict(groups=groups,jobs={'x':spec})
        d=r.grade([paper()],panel,{'x':rating()})
        self.assertEqual(d['totals']['plain']['hits'],1)
        self.assertEqual(d['totals']['plain']['published'],2)
        self.assertAlmostEqual(d['totals']['U']['all_published']['f1'],2/3)
        self.assertTrue(d['release']['formal_metrics_released'])
        d=r.grade([paper()],panel,{'x':r.fallback('failure')})
        self.assertFalse(d['release']['formal_metrics_released'])

    def test_cluster_pairing(self):
        ref={str(k):dict(rating(k==2),sid=k//2) for k in range(3)}
        panel=dict(jobs={str(k):dict(i=k//2+1) for k in range(3)})
        base=dict(ref)
        base["0"]=r.fallback("missing")
        base["1"]=rating()
        values=dict(base=base,detailed=ref,peer=ref)
        x=scoring.concordance(panel,ref,values,np.array([[2,0],[0,2],[1,1]]))
        self.assertEqual(x["scores"]["base"]["strict"],1)
        self.assertEqual(x["scores"]["base"]["outcomes"]["unusable"],1)
        self.assertEqual(x["comparisons"]["detailed-base"]["by_paper"],[2,0])
        self.assertEqual(x["comparisons"]["detailed-peer"]["ci"],[0.,0.])

    def test_secondary_intersection(self):
        self.assertEqual(scoring.targets(scoring.shared_roots(rating(),rating())), {'E1'})
        self.assertEqual(scoring.targets(scoring.shared_roots(rating(False),rating())), set())
        failed = scoring.shared_roots(rating(), r.fallback('content failure'))
        self.assertEqual(scoring.outcome(rating(False),failed), 'unusable')
        uncertain = rating(False)
        uncertain['effective_decision']['disposition']='unclear'
        self.assertEqual(scoring.outcome(rating(False),scoring.shared_roots(uncertain,rating())), 'unusable')

    def test_standalone_scorer(self):
        from scripts import package_local_judge33 as pack
        with TemporaryDirectory() as tmp:
            p=Path(tmp)
            pack.extract(p)
            pack.save(p/'input.json',paper())
            check = """import reproduce as demo
from frozen import inference, codec
rows = [demo.data('input.json')]
item = {'message':'wrong sign', 'quote':'x=1'}
panel = demo.custom_panel(rows,[{'id':'s','diagnostics':[item,item]}])
assert len(panel['jobs']) == 1 and len(panel['groups'][0]['keys']) == 2
demo.runbook.ARMS = ('submission',)
raw = {next(iter(panel['jobs'])):dict(disposition='same_root', root_ids=['E1'], start_line=3,
                                    end_line=3, rationale='direction')}
v = demo.unpack(rows, panel, raw)
g = demo.runbook.grade(rows,panel,v)
assert g['totals']['submission']['hits'] == 1
assert g['totals']['submission']['all_published']['f1'] == 2/3
assert g['details']['submission'][0]['matches'][0]['prediction_span']['start'] == 8
try:
    demo.custom_panel(rows,[])
except ValueError:
    pass
else:
    raise AssertionError('accepted missing paper')
"""
            subprocess.run([sys.executable,'-B','-c',check],cwd=p,check=True)
