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
