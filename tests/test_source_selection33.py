import unittest

from scripts.select_sources33 import choose, random_lists, shortlist


class SelectionTests(unittest.TestCase):
    def test_round_robin_vs_joint_union(self):
        families = dict(a="f", b="f", c="h", d="i")
        keys = {"T01": ["x", "y"], "T02": ["u", "v"]}
        scores = {"T01": dict(a=4, b=2, c=0, d=0), "T02": dict(a=0, b=3, c=0, d=4)}
        ratings = dict(a={"x": 2, "y": 2}, b={"x": 2, "u": 2, "v": 2}, c={"y": 2}, d={"v": 2})
        near, joint = choose(families, keys, ratings, scores, list(keys), 2)
        self.assertEqual([r["source"] for r in near], ["a", "d"])
        self.assertEqual([r["source"] for r in joint], ["b", "c"])
        self.assertEqual([r["gain"] for r in joint], [18, 6])

    def test_repeated_partial_and_fallback(self):
        keys = {"a": ["x", "y"], "b": ["z", "w"]}
        grades = {"s": {"x": 1}, "t": {"x": 1}}
        scores = {"a": {"s": 3, "t": 2}, "b": {"s": 4, "t": 1}}
        near, joint = choose({"s": "s", "t": "t"}, keys, grades, scores, list(keys), 2)
        self.assertEqual([r["source"] for r in joint], [r["source"] for r in near])
        self.assertEqual([r["gain"] for r in joint], [3, 0])

    def test_families_and_seed_replay(self):
        family = {str(i): str(i // 2) for i in range(80)}
        x = random_lists(family)
        self.assertEqual(x, random_lists(dict(reversed(list(family.items())))))
        self.assertEqual(len(x), 5)
        for row in x.values():
            self.assertEqual(len({family[s] for s in row}), 24)
        candidates = shortlist({"T": {k: -int(k) for k in family}}, family)
        self.assertEqual(set(candidates.values()), {str(2*i) for i in range(6)})


class CoverageTests(unittest.TestCase):
    def test_count_once_per_paper_root_and_missed(self):
        from scripts.audit_sources33 import counts
        data = {"h1": {"T01.E1", "T01.E2"}, "h2": {"T01.E1", "T02.E1"}}
        self.assertEqual(counts(["h1","h2","empty"], data, {"T01.E2", "T03.E1"}),
                         dict(papers=2, roots=3, missed=1))
        self.assertEqual(counts(["empty"], data, set()), dict(papers=0, roots=0, missed=0))

    def test_unbound_claim_and_made_up_evidence_fail(self):
        from scripts.audit_sources33 import evidence
        audits = {"H": {"key_errors": [{"id": "E1", "message": "force issue", "correction": "keep torque"}]}}
        claims = {"T01.E1": []}
        evidence(("H","T01.E1"), ["E1","torque","why"], audits, claims)
        with self.assertRaises(ValueError):
            evidence(("H","T01.E2"), ["E1","torque","why"], audits, claims)
        with self.assertRaises(ValueError):
            evidence(("H","T01.E1"), ["E1","torque law","why"], audits, claims)

    def test_two_independent_supporters_required(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from unittest.mock import patch
        from scripts import audit_sources33 as study
        from scripts.select_sources33 import save
        audits = {"H": {"key_errors": [{"id": "E1", "message": "force issue", "correction": "keep torque"}]}}
        vote = ["E1", "torque", "why"]
        keys = [("H", "T01.E"+str(i)) for i in range(4)]
        claims = {t: [] for _, t in keys}
        with TemporaryDirectory() as folder:
            packets = Path(folder)/"in"
            reviews = Path(folder)/"out"
            for j in range(3):
                save(packets/f"check{j}.json", {"H": sorted(claims)} if j == 0 else {})
                answers = {"H": {k: vote if i in (1, 3) else "no" for i, k in enumerate(claims)}}
                save(reviews/f"check{j}.json", answers if j == 0 else {})
            a = {keys[0]: vote, keys[1]: vote, keys[2]: vote}
            b = {keys[0]: vote}
            with patch.object(study,"PACK",packets), patch.object(study,"REVIEW",reviews):
                result, _ = study.reconcile(a, b, set(keys), audits, claims)
                self.assertEqual(set(result), set(keys[:2]))
