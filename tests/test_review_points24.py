"""Fictional data only. Review pipeline invariants, independently of the project archive."""
import json
import unittest
from unittest.mock import patch

from scripts import review_points24 as review, run_points24 as batch


def row(i, arm, text, failed=None):
    item = batch.point_result(dict(i=i, arm=arm, pin="p", prediction="z\nx + y\nz"), text, failed)
    return dict(item, usage=dict(prompt_tokens=9, completion_tokens=3), elapsed=1.0)


def votes(key):
    return [dict(kind="hit" if k else "correct", root=k, why="example") for k in (key,key,None)]


class ReviewTests(unittest.TestCase):
    def test_line_audit_does_not_rescue_quotes(self):
        text = "z\nx + y\nz"
        papers = [dict(public=dict(prediction=text))]
        answers = ['{"points":[[1,"x"],[2,"x+y"]]}', '{"points":[[1,null],[2,"y"]]}']
        rows = [row(1, arm, answer) for arm, answer in zip(batch.ARMS, answers)]
        with patch.object(review, "read", side_effect=[dict(content=v) for v in answers]):
            check = review.check_quotes(papers, rows)
        self.assertEqual(check["plain"], {"other_line":1, "no_literal_match":1})
        self.assertEqual(check["history"], {"whole_line":1, "substring":1})
        self.assertEqual(rows[0]["points"], [None, None])

    def test_full_failure_and_one_missing_address(self):
        a = row(1, "history", '{"points":[[2,"x" more],[3,null]]}')
        self.assertTrue(a["failure"])
        self.assertEqual(a["points"], [None,None])
        b = row(1, "plain", '{"points":[[2,"missing"],[3,null]]}')
        self.assertFalse(b["failure"])
        self.assertEqual(len(b["invalid"]),1)
        self.assertEqual(b["points"][1]["occurrence"],2)
        self.assertIsNone(b["points"][0])

    def test_one_ballot_per_unique_occurrence(self):
        public = dict(i=1, public=dict(prediction="z\nx + y\nz"))
        rows = [row(1,"plain",'{"points":[[1,null],[3,null]]}'),
                row(1,"history",'{"points":[[3,"z"],[1,"z"]]}')]
        by_reader=review.assignments([public],rows,dict(results="salt"))
        self.assertEqual(len(by_reader),3)
        all_aliases=set()
        for packet in by_reader.values():
            choices=packet[1]
            self.assertEqual(sorted(x["occurrence"] for x in choices.values()),[1,2])
            self.assertFalse(all_aliases.intersection(choices))
            all_aliases.update(choices)
            self.assertTrue(all(set(v)=={"quote","occurrence","start","end"} for v in choices.values()))

    def test_same_error_and_multiple_modes(self):
        papers = {i:dict(i=i,family=str(i),partial=False,roots=["E1","E2"]) for i in (1,2)}
        rows=[row(1,"plain",'{"points":[[1,null],[3,null]]}'),
              row(1,"history",'{"points":[[2,null],[3,null]]}'),
              row(2,"plain",'{"points":[[2,"absent"],[3,null]]}'),
              row(2,"history",'{"points":[[2,null],null]}')]
        by_id={(r["i"],r["arm"]):r for r in rows}
        panel={(r["i"],review.spec.Point(**p)):votes("E1" if p["quote"]=="z" else "E2")
               for r in rows for p in r["points"] if p}
        data,info=review.describe(papers,by_id,panel)
        self.assertEqual(info["plain"]["invalid_addresses"],1)
        self.assertEqual(info["history"]["empty"],1)
        self.assertTrue(data[0]["clean"])
        self.assertFalse(data[1]["clean"])
        main=review.aggregate(data,"primary")
        self.assertEqual(main["net"],1)
        self.assertEqual(main["counts"],dict(plain=2,history=3,added=2,lost=1,shared=1))
        self.assertEqual(main["roots"]["lost"],["T02.E1"])
        self.assertEqual(review.aggregate(data,"first")["counts"]["plain"],1)
        self.assertEqual(review.aggregate(data,"equal")["budget"],3)
        self.assertEqual(review.aggregate(data,"unanimous")["counts"]["history"],0)
