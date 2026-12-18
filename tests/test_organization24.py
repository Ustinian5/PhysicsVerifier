import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO

from rule_framework.verified_resume import read
from scripts.organize_sources24 import OUT, describe, export, partition, rendering
from scripts.review_organization24 import choices, layout, marks, report, tally


class SourceOnlyTests(unittest.TestCase):
    def test_disjoint_merge_keeps_singletons(self):
        draft = {"a": "a", "b": "b", "c": "c"}
        group = dict(members=["b", "a"], text="AB", why="One conditional action")
        owner, bodies = partition(draft, dict(drafts=draft, groups=[group]))
        self.assertEqual(owner, {"a":"a", "b":"a", "c":"c"})
        self.assertEqual(bodies, {"a":"AB", "c":"c"})
        for bad in (["b","c"], ["d","c"], ["c","c"]):
            with self.assertRaises(ValueError):
                partition(draft, dict(drafts=draft, groups=[group, dict(group, members=bad)]))

    def test_graph_requires_real_targets(self):
        raw = {"a":"alpha"}
        version = dict(drafts=raw, groups=[])
        for other in ("a", "unknown"):
            index = {"a": dict(obj="X", when="Y", guard="", links=[["related", other]])}
            with self.assertRaises(ValueError):
                rendering(raw, version, index)

    def test_released_graph_preserves_every_card(self):
        flat, merge, index = (read(OUT/f"{name}.json") for name in ("flat", "merge", "index"))
        members, arms = rendering(flat, merge, index)
        self.assertEqual(len(members), 21)
        self.assertEqual(len(set(members.values())), 18)
        lengths = read(OUT/"lengths.json")
        for name, cards in arms.items():
            self.assertEqual(describe(cards), lengths[name])
            with redirect_stdout(StringIO()) as out:
                export(name)
            self.assertEqual(len(out.getvalue()), lengths[name]["characters"])
        for key, text in arms["merged"].items():
            self.assertIn(text, arms["structured"][key])
        bad = {k: dict(v) for k, v in index.items()}
        bad.pop(next(iter(bad)))
        with self.assertRaises(ValueError):
            rendering(flat, merge, bad)


class BallotTests(unittest.TestCase):
    def test_public_votes_and_source_interventions(self):
        with redirect_stdout(StringIO()):
            result = report()
        self.assertEqual(result, read(OUT/"results.json"))
        self.assertEqual(len(result["decisions"]), 106)
        self.assertEqual(sum(len(v["texts"]) for v in result["decisions"].values()), 354)
        fidelity = read(OUT/"fidelity.json")
        members, _ = partition(read(OUT/"flat.json"), read(OUT/"merge.json"))
        self.assertEqual(set(fidelity), set(members))
        levels = ["extract", "qualify", "reason"]
        interventions = {k: max((fidelity[s]["intervention"] for s in members if members[s] == k),
                                key=levels.index) for k in set(members.values())}
        self.assertEqual(Counter(interventions.values()), {"reason": 7, "qualify": 3, "extract": 8})
        for arm, row in result["majority"].items():
            self.assertEqual(row["roots"], len(row["evidence"]))
            self.assertTrue(result["unanimous"][arm]["evidence"].keys() <= row["evidence"].keys())
            self.assertEqual(row["roots"] - result["majority"]["flat"]["roots"],
                             len(row["added"]) - len(row["lost"]))

    def test_double_blind_order_and_exact_substrings(self):
        texts = {"flat":{"one":"exact phrase"}, "merged":{"two":"different words"}}
        item = dict(cards=[(k, next(iter(v))) for k, v in texts.items()])
        for who in "abc":
            options = choices("C001", who, item)
            for letter, pair in options.items():
                value = texts[pair[0]][pair[1]]
                self.assertEqual(marks(dict(yes={letter:value},why="proof"), options, texts), {pair})
                with self.assertRaises(ValueError):
                    marks(dict(yes={letter:"wrong quote"},why="proof"), options, texts)
        keys = [f"C{i:03}" for i in range(71)]
        jobs = layout(keys)
        for who in "abc":
            flat = [k for job, part in jobs.items() if job[4] == who for k in part]
            self.assertEqual(sorted(flat), keys)
        self.assertLessEqual(max(map(len, jobs.values())), 32)

    def test_competing_cards_must_clear_votes_individually(self):
        cases = {"C1":dict(target="T01.E1"), "C2":dict(target="T01.E1"),
                 "N1":dict(target="S1.E1")}
        votes = {"C1":Counter({("flat","a"):1, ("flat","b"):1, ("merged","a"):3}),
                 "C2":Counter({("merged","c"):2}), "N1":Counter({("flat","a"):2})}
        result = tally(cases, votes, set(), {"T01.E1"}, 2)
        self.assertEqual(result["flat"]["roots"], 0)
        self.assertEqual(result["flat"]["risky"], ["S1.E1"])
        self.assertEqual(result["merged"]["roots"], 1)
        self.assertEqual(result["merged"]["missed"], 1)
        self.assertEqual(result["merged"]["useful_cards"], 2)
        self.assertEqual(tally(cases, votes, set(), set(), 3)["merged"]["useful_cards"], 1)
