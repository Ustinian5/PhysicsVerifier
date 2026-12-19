"""Exact sampling weights, overlap handling and release replay."""
from collections import Counter
import csv
from itertools import combinations
from math import comb
from unittest import TestCase

from scripts import source_ties24 as ties


class TieMath(TestCase):
    def test_mass_and_margins(self):
        # Generic identifiers only. Every top-nine set is equally likely in a random permutation.
        for n in (14,15):
            margin = Counter()
            count = 0
            for group in combinations(range(n),9):
                choices,weight = ties.paired_choices(group,0)
                subtotal = 0
                for triple in choices:
                    margin[triple] += weight
                    subtotal += weight
                    count += 1
                self.assertEqual(subtotal,ties.UNIT)
            self.assertEqual(set(margin),set(combinations(range(1,n),3)))
            self.assertEqual(len(set(margin.values())),1)
            self.assertEqual(count,comb(n-1,8)*56+comb(n-1,9)*84)

    def test_both_win_is_strict(self):
        x = ties.comparison
        thresholds = ties.benchmark((7,3),(5,4))
        pairs = [(8,5),(7,5),(8,4),(6,5)]
        result = ties.table(Counter(x(v,thresholds) for v in pairs))
        self.assertEqual(result["both_strict"],1)
        self.assertEqual(result["neither_worse"],3)
        self.assertEqual(result["added"],dict(win=3,tie=1,loss=0))

    def test_even_median(self):
        self.assertEqual(ties.distribution(Counter([7,7,8,8]))["median"],7.5)

    def test_excluded(self):
        l,links = ties.inputs()
        result = ties.publish(l,links,True,False)
        self.assertEqual(result["policies"]["majority"]["combinations"],2002)
        with (ties.ROOT/"without_C131.csv").open(encoding="utf-8") as stream:
            groups = {tuple(row["nine"].split()) for row in csv.DictReader(stream)}
        self.assertEqual(groups,set(combinations([s for s in l["tied"] if s!="C131"],9)))

    def test_all_subsets_and_analytical_means(self):
        l,links = ties.inputs()
        result = ties.publish(l,links,False,False)
        with (ties.ROOT/"all.csv").open(encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        with (ties.ROOT/"without_C131.csv").open(encoding="utf-8") as stream:
            self.assertEqual(list(csv.DictReader(stream)),[r for r in rows if "C131" not in r["nine"]])
        self.assertEqual([tuple(r["nine"].split()) for r in rows],list(combinations(l["tied"],9)))
        self.assertEqual([rows[0]["effective_of_12"],rows[0]["added"]],["8","6"])
        for policy,by in links.items():
            summary = result["policies"][policy]
            always = ties.ext.coverage(by,l["top"])
            prior = ties.ext.coverage(by,l["base"])
            variable = ties.ext.coverage(by,l["tied"]) - prior - always
            expected = len(always-prior)
            for root in variable:
                missing = sum(root not in by[c] for c in l["tied"])
                expected += 1 - comb(missing,9)/comb(15,9)
            self.assertAlmostEqual(expected,summary["added"]["mean"])
            self.assertAlmostEqual(summary["effective"]["mean"],
                                   sum(bool(by[c]) for c in l["top"]) +
                                   0.6*sum(bool(by[c]) for c in l["tied"]))
        s = result["policies"]["majority"]["comparisons"]
        self.assertEqual(s["both"]["both_strict"],3850)
        self.assertEqual(s["same_order_both"]["both_strict"],554356)
