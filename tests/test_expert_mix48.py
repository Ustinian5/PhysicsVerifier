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

    def test_all_reused_sources_and_rule_texts_are_bound(self):
        lock, old, _, fresh, _, _ = grade.bound()
        self.assertEqual(len(old["states"]),33)
        self.assertEqual(len(fresh["states"]),15)
        self.assertEqual(len(old["entries"])+len(fresh["entries"]),77)
        self.assertEqual(fresh["states"]["N01"]["status"],"invalid_output")
        self.assertEqual(fresh["states"]["N01"]["rules"],[])
        self.assertEqual(set(lock["order"]),set(old["states"])|set(fresh["states"]))

    def test_direct_recount_from_each_vote_and_anonymous_receipt(self):
        published = read(ROOT/"results.json")
        self.assertEqual(grade.score(),published)
        jobs = read(ROOT/"lock.json")["order"]
        usage = read(ROOT/"usage.json")
        rules, approved = {}, set()
        for folder in (base.ROOT,ROOT):
            rules.update(read(folder/"rules.json")["entries"])
            votes = {}
            for name in ("a","b"):
                for j in range(3):
                    for rid,b in read(folder/f"reviews/{name}{j}.json").items():
                        for target in b["yes"]:
                            votes[rid,target] = votes.get((rid,target),0)+1
            pairs = read(folder/"third.json")["pairs"]
            for j in range(3):
                for key,op in read(folder/f"reviews/c{j}.json").items():
                    p = tuple(pairs[key])
                    if votes.get(p,0)+int(op[0])>=2:
                        approved.add(p)
        self.assertEqual({(p["rule"],p["target"]) for p in published["confirmed"]},approved)
        ref = {t for _,t in approved}
        for n in SIZES:
            prefix = jobs[:n]
            hits = {t for r,t in approved if rules[r]["source"] in prefix}
            row = published["runs"][str(n)]
            self.assertEqual(sorted(hits),row["roots_reached"])
            self.assertEqual(len({t.split(".")[0] for t in hits}),row["papers"])
            self.assertEqual(sorted(ref-hits),published["retention"][str(n)]["lost"])
            by_stage = published["costs"]["prefixes"]
            for stage, fixed in [("author_only",[]),("selection_and_author",list(grade.MATCH)),
                                 ("including_isolation",[*grade.SCREEN,*grade.MATCH])]:
                total = sum(usage[k]["input"]+usage[k]["output"] for k in fixed+prefix)
                self.assertEqual(total,by_stage[stage][str(n)]["total"])
