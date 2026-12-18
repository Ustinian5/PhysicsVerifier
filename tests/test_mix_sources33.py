import unittest
from contextlib import redirect_stdout
from io import StringIO

from rule_framework.verified_resume import read
from scripts.mix_sources33 import BUDGETS, FIRST, ORDER, OUT, build, interleave
from scripts.score_mix_sources33 import score


class MixSourcesTests(unittest.TestCase):
    def test_duplicate_family_uses_next_from_same_ranking(self):
        families = dict(a="1", b="1", c="2", d="3", e="4")
        lists = dict(near="acde", joint="bdec")
        row, trace = interleave(lists, families, ORDER, 4)
        self.assertEqual(row, list("adce"))
        self.assertEqual(trace, [["near", 1], ["joint", 2], ["near", 2], ["joint", 3]])
        row, _ = interleave(lists, families, ORDER[::-1], 4)
        self.assertEqual(row, list("bcde"))
        with self.assertRaises(ValueError):
            interleave(dict(near="abcd", joint="bdec"), families, ORDER, 4)

    def test_every_prefix_matches_locked_selection_and_quota(self):
        parent, frozen = read(FIRST), build()
        self.assertEqual(frozen, read(OUT/"frozen.json"))
        lists = {g: parent["arms"][g] for g in ORDER}
        for name, order in (("mix", ORDER), ("reverse", ORDER[::-1])):
            for n in BUDGETS:
                row, trace = interleave(lists, parent["families"], order, n)
                self.assertEqual(row, frozen["arms"][name][:n])
                self.assertEqual(len({parent["families"][s] for s in row}), n)
                self.assertEqual([g for g, _ in trace], list(order) * (n//2))
                self.assertEqual(row, [lists[g][pos-1] for g, pos in trace])

    def test_frozen_counts_independent_of_score_implementation(self):
        with redirect_stdout(StringIO()):
            self.assertEqual(score(), read(OUT/"comparison.json"))
        parent, frozen = read(FIRST), read(OUT/"frozen.json")
        results = read(OUT/"comparison.json")
        sources = {s: h for h, s in parent["blind"].items()}
        evidence = read(FIRST.parent/"evidence.json")
        for name, ids in frozen["arms"].items():
            for n in BUDGETS:
                selected = {sources[s] for s in ids[:n]}
                rows = [e for e in evidence if e["source"] in selected]
                actual = results["runs"][name][str(n)]
                self.assertEqual(sorted({e["target"] for e in rows}), actual["roots_reached"])
                self.assertEqual(len({e["target"] for e in rows if e["missed"]}), actual["missed"])
                self.assertEqual(len({e["target"].split(".")[0] for e in rows}), actual["papers"])
                if n >= 12:
                    self.assertIn("H088", selected)  # Invalid review still costs one.


if __name__ == "__main__":
    unittest.main()
