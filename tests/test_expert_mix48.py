"""Offline controls for the nested mixed-library comparison."""
import unittest

from rule_framework.verified_resume import read
from scripts import score_expert_mix48 as grade
from scripts.expert_mix48 import ROOT, SIZES, base, mix


class MixedLibraryTest(unittest.TestCase):
    def test_replay_cyclic_order_and_no_replacement(self):
        sel = read(ROOT / "selection.json")
        parent = read(mix.FIRST)
        self.assertEqual([r["target"] for r in sel["ranking"]["near"]], (parent["order"]*2)[:48])
        for name in mix.ORDER:
            self.assertEqual(sel["ranking"][name][:24], parent[name+"_trace"])
        self.assertEqual(sel["ids"][:24], read(base.MIX)["arms"]["mix"])
        self.assertEqual(len({sel["families"][s] for s in sel["ids"]}), 48)
        self.assertEqual([x[0] for x in sel["slots"]], list(mix.ORDER)*24)
        self.assertEqual(next(i for i,(_,j) in enumerate(sel["slots"],1) if j>33),45)
        used = set()
        for s,(name,j) in zip(sel["ids"],sel["slots"],strict=True):
            ranking = sel["ranking"][name]
            expected = next(v["source"] for v in ranking if sel["families"][v["source"]] not in used)
            self.assertEqual(s,expected)
            self.assertEqual(s,ranking[j-1]["source"])
            used.add(sel["families"][s])

    def test_no_cache_double_counting(self):
        receipt = dict(model="gpt-6.3-astra",effort="medium",ms=42,input=200,cached=180,output=10)
        self.assertEqual(grade.summary({"s":receipt},["s"])["total"],210)
        with self.assertRaises(ValueError):
            grade.summary({"s":receipt},["s","s"])
        with self.assertRaises(ValueError):
            grade.summary({"s":dict(receipt,cached=211)},["s"])
        self.assertIsNone(grade.ratio(0,0))
