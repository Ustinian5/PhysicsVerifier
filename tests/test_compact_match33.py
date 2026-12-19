import unittest

from scripts import compact_match33 as c


class CompactMatchTests(unittest.TestCase):
    def test_never_count_two_operations_in_one_target_as_two_targets(self):
        needs = {"T01": ["a","b"], "T02": ["c"]}
        rows = c.parse("C001 T01.1,T01.2 T02.1 -\nC002 T01.1,T02.1 - T02",
                       ["C001", "C002"], needs)
        self.assertEqual(c.multiple(c.per_source(c.positive(rows,rows),rows)),{"C002"})
        self.assertEqual(rows["C002"]["risk"],["T02"])
        self.assertEqual(c.positive(rows,{"C001"}),{("C001","T01.1"),("C001","T01.2")})

    def test_require_unambiguous_complete_labels(self):
        for bad in ("","C001 T01.2 - -","C001 T01.1 T01.1 -","C001 - T01.1,T01.1 -",
                    "C001 - - T02","C002 - - -","C001 - - -\nC001 - - -"):
            with self.assertRaises(ValueError):
                c.parse(bad, ["C001"], {"T01": ["a"]})

    def test_original_and_trial_match_costs_are_added_to_the_same_needs(self):
        u = c.read(c.BASE/"usage.json")
        rows = c.costs({k:u[k] for k in c.diag.graded.MATCH[1:]})
        self.assertEqual(rows["matching"]["before"]["total"],2416902)
        self.assertEqual(rows["selection"]["before"]["total"],2695209)
        self.assertEqual(rows["selection"]["saved_pct"]["total"],0)

    def test_replay_and_original_denominators(self):
        summary = c.score()
        self.assertEqual(summary,c.read(c.ROOT/"results.json"))
        self.assertEqual(summary["eligible"],162)
        self.assertEqual(summary["source"]["before"],27)
        self.assertEqual(summary["risk_sources"]["before"],4)
        self.assertEqual(summary["strong_paper"]["before"],111)
        self.assertEqual(set(summary["lost_to_one"] + summary["lost_to_none"]),
                         set(summary["source"]["lost"]))
        self.assertEqual(summary["strong_to_partial"] + summary["strong_to_zero"],
                         len(summary["strong_relation"]["lost"]))
        self.assertEqual(summary["reviewed_48"]["effective_multi"]["before"],12)
        for label in ("before","after"):
            group = summary["reviewed_48"][label]
            self.assertEqual(sum(row["n"] for row in group.values()),48)
            self.assertEqual(sum(row["effective"] for row in group.values()),22)
            self.assertEqual(sum(row["novel_roots"] for row in group.values()),41)
        costs=summary["cost"]
        for version in ("before","after"):
            self.assertEqual(costs["selection"][version]["total"]-
                             costs["matching"][version]["total"],278307)
