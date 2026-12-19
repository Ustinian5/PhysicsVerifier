"""Checks for the independent source pairing and nonsequential coverage counts."""
import unittest

from scripts import source_pairs20 as design


class Matching(unittest.TestCase):
    def test_one_per_family_and_global_optimum(self):
        # The closest control for A is the only reasonable choice for B.
        costs = {"A":{"x":1,"y":2,"z":4}, "B":{"x":5,"y":1,"z":8}}
        groups = {"f":["x","y"], "g":["z"]}
        self.assertEqual(design.closest(["A","B"],groups,lambda a,b:costs[a][b]),(5,("z","y")))

    def test_ties(self):
        self.assertEqual(design.closest(["A","B"],{"f":["z","b"],"g":["a"]},lambda a,b:0),
                         (0,("a","b")))

    def test_frozen(self):
        s = design.frozen()
        candidates,family,strong,controls = design.roster()
        self.assertEqual(len(candidates),162)
        self.assertEqual(len(controls),89)
        self.assertEqual(len({family[c] for c in s["codes"].values()}),20)
        self.assertEqual([s["codes"][r["strong"]] for r in s["pairs"]],strong)
        self.assertEqual(sum(not r["different"] for r in s["pairs"]),8)


class Recount(unittest.TestCase):
    def test_repeat_and_shared_novelty(self):
        from scripts.score_source_pairs20 import compare
        pairs = [("a","b"),("c","d"),("e","f")]
        roots = {"a":{"old","shared"},"b":{"shared"},"c":{"shared","only"},
                 "d":{"old"},"e":{"old"},"f":set()}
        row = compare(pairs,roots,{"old"})
        self.assertEqual(row["delta"],{"effective":1,"added":1})
        self.assertEqual(row["pairs"],{"strong_only":1,"both":2})
        self.assertEqual(row["drop_one_pair"][1]["added"],0)
        self.assertEqual(row["absolute_at_least_observed"]["effective"],8)

    def test_recompute_unions_in_swaps(self):
        from scripts.score_source_pairs20 import compare
        row = compare([("a","b"),("c","d")],{"a":{"x"},"b":set(),"c":{"x"},"d":set()},set())
        self.assertEqual(row["delta"],{"effective":2,"added":1})
        self.assertEqual(row["absolute_at_least_observed"],{"effective":2,"added":2})

    def test_no_vote_pooling_and_separate_reference(self):
        from scripts.score_source_pairs20 import policy_result
        selection = {"pairs":[{"strong":"a","control":"b"},{"strong":"c","control":"d"}]}
        bank = {"states":{k:{"rules":v} for k,v in
                          zip("abcd",[["1","2"],["3"],[],["4"]])},
                "entries":{k:{"source":v} for k,v in zip("1234","aabd")}}
        votes = {("1","T1.e"):[1,0,0],("2","T1.e"):[0,1,0],
                 ("3","T1.e"):[1,1,1],("4","T1.e"):[1,0,1]}
        old = {"confirmed":[{"target":"T1.e","votes":[1,0,1]}],"runs":{"48":{"roots":1}},
               "strict":{"unanimous":{"48":{"roots":0}}}}
        primary = policy_result("majority",selection,bank,votes,old)
        self.assertEqual(primary["delta"],{"effective":-2,"added":0})
        strict = policy_result("unanimous",selection,bank,votes,old)
        self.assertEqual(strict["delta"],{"effective":-1,"added":-1})

    def test_release(self):
        from scripts.score_source_pairs20 import score
        from rule_framework.verified_resume import read
        result = score()
        self.assertEqual(result, read(design.ROOT/"results.json"))
        self.assertEqual((result["rules"], result["comparisons"], result["third"]),(31,3937,107))
        row = result["policies"]["majority"]
        self.assertEqual((row["baseline"],row["delta"]),(41,{"effective":2,"added":2}))
        self.assertTrue(all(min(s.values())>0 for s in row["drop_one_pair"]))
