"""Offline checks only. The full replay uses archived decisions when available."""
import json
import unittest
from collections import Counter
from pathlib import Path

import numpy as np

from scripts import score_review33 as scoring


class ReviewComparison(unittest.TestCase):
    def test_bootstrap_preserves_paper_clusters_and_counts_diagnoses(self):
        draws = np.array([[0, 0], [0, 1], [1, 1]] * 100)
        result = scoring.paper_delta(np.array([1, -1]), np.array([1, 4]), draws)
        self.assertEqual(result, dict(delta=0., ci=[-.25, 1.], by_paper=[1, -1]))

    def test_gates_keep_extra_inference_separate_from_reproduction(self):
        main = dict(methods={"joint": dict(scores=dict(strict=222),
                                           changes=dict(improved=10, worsened=5),
                                           relative=dict(max_error=.015, max_contrast_error=.02))},
                    effects={"joint-checks": dict(ci=[.01, .08]), "joint-judge2": dict(ci=[-.029, .01])},
                    positive_delta=-.03)
        accepted = dict.fromkeys(("joint", "checks", "judge1", "judge2"), True)
        result = scoring.gates(main, accepted)
        self.assertTrue(result["supports_review"] and result["reproduces_on_dev"])
        self.assertFalse(result["expand"])  # A tie with calibration does not beat it.
        main["methods"]["joint"]["scores"]["strict"] = 223
        self.assertTrue(scoring.gates(main, accepted)["expand"])
        main["effects"]["joint-checks"]["ci"][0] = 0.
        main["effects"]["joint-judge2"]["ci"][0] = -.03
        result = scoring.gates(main, accepted)
        self.assertFalse(result["supports_review"] or result["reproduces_on_dev"] or result["expand"])

    def test_no_draft_recovery_is_separate_and_unclear_loses_credit(self):
        def decision(*ids):
            value = dict(disposition="same_root" if ids else "other_claim", root_ids=list(ids))
            return dict(location_status="located", effective_decision=value, raw_decision=value)
        fail = scoring.base.fallback("invalid")
        ref = dict(a=decision("E1"), b=decision(), c=decision("E2"), d=decision("E2"))
        old = dict(a=decision("E1", "E2"), b=decision(), c=fail, d=decision("E1"))
        result = scoring.transitions(ref.keys(), old, dict(ref, b=fail), ref)
        self.assertEqual(result["by_need"]["no_draft"]["correct"], 1)
        self.assertEqual(result["by_need"]["exact"]["unusable"], 1)
        self.assertEqual(result["by_need"]["swap"]["correct"], 1)
        self.assertEqual((result["improved"], result["worsened"]), (2, 1))


SOURCE = scoring.isolated33.SOURCE
CLAIMS = scoring.review.attribution.run.ROOT
CALIBRATION = Path("results/local_judge33_evidence_20261216_paths/calibration/ratings.json")


@unittest.skipUnless(all(path.exists() for path in
                         (SOURCE/"values.json", scoring.isolated33.ROOT/"complete_ratings.json",
                          CLAIMS/"answers.json", CLAIMS/"attribution/main.json", CALIBRATION)),
                     "Local fixed-33 archives unavailable")
class ArchiveReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows, cls.panel, _ = scoring.base.verify(SOURCE)
        cls.refs = scoring.load_references(cls.rows, cls.panel)
        cls.detailed = scoring.read(SOURCE/"values.json")["detailed"]

    def test_history_counts_and_thresholds(self):
        from scripts import consensus_claims33
        old = dict(consensus=consensus_claims33.consensus(self.rows, self.panel, scoring.read(CLAIMS/"answers.json")),
                   attribution=scoring.read(CLAIMS/"attribution/main.json"),
                   calibrated=scoring.read(CALIBRATION)["calibrated_paths"])
        for name, ds in old.items():
            totals = Counter(self.panel["jobs"][k]["i"] for k, value in ds.items()
                             if scoring.stats.outcome(self.refs["judge1"][k], value).startswith("exact_"))
            self.assertEqual([totals[i] for i in range(1, 34)], scoring.HISTORY[name])
        prior = scoring.read("experiments/claims33/consensus.json")["main"]["by_reference"]["judge1"]["relative"]
        for key, value in scoring.CONSENSUS_LIMITS.items():
            self.assertEqual(value, prior[key])

    def test_same_detailed_decisions_have_zero_effect(self):
        methods = dict.fromkeys(scoring.review.CONDITIONS, self.detailed)
        summary = scoring.score(self.rows, self.panel, methods, self.detailed, self.refs)
        json.dumps(summary, allow_nan=False)
        self.assertFalse(summary["gates"]["supports_review"])
        self.assertEqual((summary["diagnoses"], summary["published"]), (297, 327))
        self.assertEqual(summary["without_paper_23"]["diagnoses"], 269)
        main = summary["comparisons"]["judge1"]
        changes = main["methods"]["joint"]["changes"]
        self.assertEqual(changes["retained"], 181)
        self.assertEqual(changes["still_wrong"], 110)
        self.assertEqual(changes["by_need"]["no_draft"]["total"], 6)
        self.assertEqual(main["effects"]["joint-calibrated"]["delta"], -41/297)
        for comparison in summary["comparisons"].values():
            self.assertEqual(comparison["effects"]["joint-checks"]["ci"], [0., 0.])
            self.assertEqual(comparison["effects"]["interaction"]["ci"], [0., 0.])

    def test_missing_draft_cannot_have_two_distinct_replies(self):
        methods = dict.fromkeys(scoring.review.CONDITIONS, self.detailed)
        methods["masked"] = self.refs["judge1"]
        with self.assertRaisesRegex((ValueError, RuntimeError), "Different responses"):
            scoring.score(self.rows, self.panel, methods, self.detailed, self.refs)
