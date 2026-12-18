"""Offline tests for source deduplication, votes and the frozen reference cohort."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from rule_framework.verified_resume import read, sha
from scripts import expert_sources33 as exp, score_expert_sources33 as grade


class ExpertSourcesTest(unittest.TestCase):
    def test_frozen_development_cohort(self):
        sources, arms = exp.lists()
        self.assertEqual(sha(exp.ROOT / "lock.json"), grade.LOCK)
        lock = read(exp.ROOT / "lock.json")
        self.assertEqual(lock["arms"], arms)
        self.assertEqual(len(sources), 33)
        self.assertEqual(set(sources), set(arms["near"]) | set(arms["joint"]))
        self.assertEqual({v["origin"] for v in lock["jobs"].values()}, {"new_agent"})
        self.assertEqual((lock["author"], lock["effort"]), ("gpt-6.3-astra", "medium"))
        self.assertEqual(sha(exp.ROOT / "protocol.md"), lock["protocol"])
        self.assertEqual(sha(Path("experiments/local_judge33/annotations.json")), lock["gold"])

    def test_independent_partitions(self):
        ids = [f"R{x:03}" for x in range(47)]
        for panel in "abc":
            parts = exp.groups(ids, panel)
            self.assertCountEqual([i for part in parts.values() for i in part], ids)
            self.assertLessEqual(max(map(len, parts.values())) - min(map(len, parts.values())), 1)

    def test_quotation_is_verbatim(self):
        grade.check_evidence("any relation", ["relation", "解释"])
        for example in (["false quote", "解释"], ["","解释"], ["any", ""], [True, "说明"]):
            with self.assertRaises(ValueError):
                grade.check_evidence("any relation", example)

    def test_close_is_only_a_nomination_untouched_targets_get_no_credit(self):
        rules = {"R001": {"text": "verbatim rule"}}
        valid = {"T01.E1", "T02.E1", "T03.E1"}
        guide = {"assignments": {}}
        with TemporaryDirectory() as tmp, patch.object(grade, "ROOT", Path(tmp)), \
                patch.object(grade, "VOTES", Path(tmp)):
            for panel in ("a", "b"):
                for job, ids in exp.groups(rules, panel).items():
                    guide["assignments"][job] = dict(ids=ids, content=grade.digest(
                        {r: rules[r]["text"] for r in ids}))
                    yes = {"T01.E1": ["verbatim", "可核对"]} if panel == "a" else {}
                    exp.save(Path(tmp)/f"{job}.json", {
                        r: dict(note="限条件", yes=yes, close={"T02.E1": "边界未给出"}) for r in ids})
            _, check = grade.nominations(rules, valid, guide)
            exp.save(Path(tmp)/"third.json", check)
            for job, ids in check["groups"].items():
                exp.save(Path(tmp)/f"{job}.json", {k: [True, "rule", "能够核对"] for k in ids})
            flags, _ = grade.votes(rules, valid, guide)
        self.assertEqual(flags, {("R001","T01.E1"): [True,False,True],
                                 ("R001","T02.E1"): [False,False,True]})

    def test_one_target_counted_once_even_with_multiple_rules(self):
        arms = {"mix": [str(i) for i in range(24)]}
        bank = dict(entries={k: dict(source=s, text="r") for k, s in zip("abc", "001")},
                    states={str(i): dict(rules=["a","b"] if i == 0 else ["c"] if i == 1 else [],
                                         status="error_found" if i < 2 else "no_error_found")
                            for i in range(24)})
        pairs = {("a","T01.E1"), ("b","T01.E1"), ("a","T01.E2"), ("c","T01.E2"), ("c","T02.E1")}
        row = grade.summarize(arms, bank, pairs, {"T01.E2"})["mix"]["24"]
        self.assertEqual([row[k] for k in ("papers","roots","missed","sources","rules")],
                         [2,3,1,24,3])
        self.assertEqual(row["states"]["no_error_found"], 22)
        self.assertEqual(row["lost_if_removed"]["0"], 1)
        self.assertEqual(row["lost_if_removed"]["1"], 1)
        self.assertEqual(row["lost_if_removed"]["2"], 0)


if __name__ == "__main__":
    unittest.main()
