"""Protocol checks on invented examples. No real questions, labels, or model requests."""
import json
import unittest
from unittest.mock import patch

from scripts import select_points24 as plan


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.text = "  v = 3\r\n\r\n  f = 4, a = 5.\r\n v = 3  "
        self.public = dict(question="Question", context="SI <|end|>", prediction=self.text)

    def test_matched_conditions(self):
        material = "invented text\nno student answer"
        with patch.object(plan, "MATERIAL_DIGEST", plan.digest(material)):
            groups = plan.paired_messages(self.public, material)
            with self.assertRaises(ValueError):
                plan.paired_messages(dict(self.public, roots=["secret"]), material)
            with self.assertRaises(ValueError):
                plan.paired_messages(self.public, material[:3])
        left, right = groups["plain"], groups["history"]
        self.assertEqual(left[0], right[0])
        self.assertNotIn("<|", left[1]["content"])
        a,b = [json.loads(x[1]["content"]) for x in (left,right)]
        self.assertEqual(a.pop("history"), "")
        self.assertEqual(b.pop("history"), material)
        self.assertEqual(a,b)
        self.assertEqual(a["student_lines"], [[1,"v = 3"], [2,"f = 4, a = 5."], [3,"v = 3"]])

    def test_offsets_and_duplicate_text(self):
        (p,q),errors = plan.parse(self.text, '{"points":[[3,null],[2,"a = 5"]]}')
        self.assertFalse(errors)
        self.assertEqual((p.occurrence, p.start), (2, self.text.rindex("v = 3")))
        self.assertEqual(self.text[q.start:q.end], "a = 5")
        self.assertEqual(q.occurrence,1)

    def test_bad_or_missing_address_cannot_be_repaired(self):
        for bad in ([0,None], [True,None], [4,None], [2,"a=5"], [2,"="], [1," "]):
            (p,q),errors = plan.parse(self.text, json.dumps(dict(points=[bad,[1,None]])))
            self.assertIsNone(p)
            self.assertEqual(q.quote, "v = 3")
            self.assertEqual(errors[0][0],1)
        self.assertEqual(plan.parse(self.text,'{"points":[null,null]}'), ((None,None),()))
        for malformed in ('{"points":[]}', '{"points":[null,[1,null]]}',
                          '{"points":[null,null],"memo":"answer"}',
                          '{"points":[],"points":[null,null]}', '{"points":[null,null,null]}'):
            with self.assertRaises(ValueError):
                plan.parse(self.text,malformed)

    def test_only_same_identity_votes_count(self):
        a = dict(kind="hit",root="A",why="claim")
        b = dict(a,root="B")
        c = dict(kind="uncertain",root=None,why="missing")
        self.assertIsNone(plan.consensus([a,b,c],{"A","B"}))
        self.assertEqual(plan.consensus([a,b,a],{"A","B"}),"A")
        self.assertIsNone(plan.consensus([a,b,a],{"A","B"},3))
        with self.assertRaises(ValueError):
            plan.consensus([a,a,b],{"A"})

    def test_repeated_claim_and_rank_prefix(self):
        (a,b),_ = plan.parse(self.text,'{"points":[[1,null],[3,null]]}')
        (c,_),_ = plan.parse(self.text,'{"points":[[2,"a = 5"],null]}')
        labels = {a:"X", b:"X", c:"Y"}
        result = plan.paired_counts((a,b),(c,b),labels,{"X","Y"})
        self.assertEqual((result["added"],result["lost"],result["delta"]),(["Y"],[],1))
        self.assertEqual(plan.paired_counts((a,a),(c,b),labels,{"X","Y"}),result)
        self.assertEqual(plan.paired_counts((None,a),(b,c),labels,{"X","Y"},"first")["plain"],[])
        self.assertEqual(plan.paired_counts((None,a),(b,c),labels,{"X","Y"},"equal")["delta"],0)
        with self.assertRaises(ValueError):
            plan.paired_counts((a,b),(c,b),{a:"X",b:"X"},{"X","Y"})

    def test_family_is_the_unit(self):
        self.assertEqual(plan.exact_p(["x","x"],[1,1]),1.0)
        self.assertEqual(plan.exact_p(["x","y"],[1,1]),0.5)
        self.assertEqual(plan.exact_p(["x","y"],[-1,1]),1.0)
        x = plan.contrast(["x","y","x"], [1,1,1])
        self.assertEqual(x["interval"],[50.,50.])
        self.assertEqual(x["omit_family"],{"x":1,"y":2})
        self.assertEqual(x["p"],0.5)
