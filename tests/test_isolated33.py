"""Only synthetic judgments, no model or study files."""
import unittest
import json
from scripts import score_isolated33 as scoring
from scripts import isolated33_delivery as delivery


class IsolatedAnswer(unittest.TestCase):
    row = dict(prediction="one\ntwo\nthree",roots=[dict(root_id="E1")])

    def verdict(self,**overrides):
        data = dict(disposition='same_root',root_ids=['E1'],start_line=2,end_line=2,rationale='reason')
        data.update(overrides)
        return scoring.first_reply(self.row,json.dumps(data))

    def test_support(self):
        reply=self.verdict()
        self.assertEqual(reply['location_status'],'located')
        self.assertEqual(reply['effective_decision']['source_quote'],'two\n')

    def test_no_repair(self):
        self.assertEqual(self.verdict(root_ids=['E2'])['location_status'],'content_failure')
        self.assertEqual(self.verdict(start_line=9,end_line=9)['location_status'],'invalid_range')
        self.assertEqual(self.verdict(start_line=None,end_line=None)['location_status'],'missing_match_evidence')
        self.assertEqual(scoring.first_reply(self.row,'no')['location_status'],'content_failure')

    def test_rejection(self):
        reply=self.verdict(disposition='other_claim',root_ids=[],start_line=None,end_line=None)
        self.assertEqual(reply['location_status'],'no_passage')
        self.assertFalse(scoring.score.targets(reply))

    def test_split_preserves_text(self):
        body = json.dumps([[i, '物理原文'] for i in range(24)], ensure_ascii=False)
        first, second = delivery.chunks([dict(content='instruction'), dict(content=body)])
        self.assertEqual(first + second, '----- system -----\ninstruction\n----- user -----\n' + body)

    def test_delivered_panel_requires_both_parts_and_preserves_first_answer(self):
        panel = dict(jobs={'k':dict(i=1)})
        plan = dict(schedule={'001':dict(key='k', packet='original')})
        audit = dict(parts={'001':['a','b']}, audit=dict(gaps={'001':1}))
        original = {'k':self.verdict()}
        answer = dict(task='d001', packet='original', readings=[[1,'a'],[2,'b']], submitted=3,
                      reply=json.dumps(self.verdict(disposition='other_claim', root_ids=[])['raw_decision']))
        def complete(**kw):
            return scoring.complete_delivery([self.row],panel,plan,original,audit,{'001':dict(answer,**kw)})
        self.assertFalse(scoring.score.targets(complete()['k']))
        self.assertEqual(scoring.score.targets(original['k']),{'E1'})
        for change in [dict(packet='different'),dict(submitted=2),dict(readings=[[1,'b']])]:
            with self.assertRaises((ValueError, RuntimeError)):
                complete(**change)
