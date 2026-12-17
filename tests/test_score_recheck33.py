"""Offline scoring checks. No request generation or change to frozen files."""
import json
import unittest

import numpy as np

from scripts import score_recheck33 as scoring


def decision(*roots):
    return dict(location_status="located",
                effective_decision=dict(disposition="same_root" if roots else "other_claim",
                                        root_ids=list(roots)))


class RecheckScoring(unittest.TestCase):
    def test_partial_pair_correction_is_not_an_exact_diagnosis(self):
        prior = dict(a=decision("E1"), b=decision("E1"), c=decision("E1"), d=decision())
        final = dict(a=decision("E2"), b=decision(), c=decision("E1", "E2"), d=decision("E1"))
        ref = dict(a=decision("E2"), b=decision("E1"), c=decision("E1", "E2", "E3"), d=decision())
        changes = scoring.adjustments(prior, final, ref)
        self.assertEqual(changes["pairs"]["add"], dict(corrected=2, harmed=1))
        self.assertEqual(changes["pairs"]["remove"], dict(corrected=1, harmed=1))
        self.assertEqual(changes["diagnoses"]["add"], dict(improved=0, worse=1, still_wrong=1))
        self.assertEqual(changes["diagnoses"]["swap"]["improved"], 1)
        self.assertEqual(changes["diagnoses"]["remove"]["worse"], 1)

    def test_paired_resampling_and_leave_one_paper_out(self):
        draws = np.array([[0, 0], [0, 1], [1, 1]] * 100)
        values = scoring.paired(np.array([1, -1, 0, 0]), np.array([0, 1, 1, 1]), np.array([1, 3]), draws)
        self.assertEqual(values["net"], 0)
        self.assertEqual(values["ci"], [-1/3, 1.])
        self.assertEqual(values["leave_one_out_net"], [-1, 1])
        self.assertEqual(values["leave_one_out_delta"], [-1/3, 1.])

    def test_endpoints_and_separate_replication_requirement(self):
        summary = dict(methods={"main": dict(positive_delta=-.03,
                                              relative=dict(max_error=.015, max_contrast_error=.02))},
                       effects={"main-prior": dict(ci=[.001, .01]), "main-judge2": dict(ci=[-.029, .01])})
        passed = dict.fromkeys(("main", "prior", "judge1", "judge2"), True)
        self.assertTrue(scoring.gates(summary, passed)["passes"])
        summary["effects"]["main-judge2"]["ci"][0] = -.03
        result = scoring.gates(summary, passed)
        self.assertTrue(result["supports_review"])
        self.assertFalse(result["reproduces_on_dev"])
        summary["effects"]["main-prior"]["ci"][0] = 0.
        self.assertFalse(scoring.gates(summary, passed)["supports_review"])


CLAIMS = scoring.old.review.attribution.run.ROOT
REFS = CLAIMS.parent / "local_judge33_review_20261217" / "references.json"


@unittest.skipUnless(all(p.exists() for p in (CLAIMS/"labels.json", CLAIMS/"panel.json",
                                              CLAIMS/"attribution/main.json", REFS)), "Need local archives")
class ArchiveCheck(unittest.TestCase):
    def test_replay_and_repeated_diagnosis_failure(self):
        read = scoring.old.read
        rows, panel, prior = (read(CLAIMS/p) for p in ("labels.json", "panel.json", "attribution/main.json"))
        refs = read(REFS)
        # Pick one original agreement published in two arms. A single new failure
        # combines with the existing upstream failure to take each arm over 5%.
        linked = {k for g in panel["groups"] if g["arm"] == "linked" for k in g["keys"]}
        failure = next(k for g in panel["groups"] if g["arm"] == "rules" for k in g["keys"]
                       if k in linked and scoring.stats.outcome(refs["judge1"][k], prior[k]).startswith("exact_"))
        result = scoring.score(rows, panel, prior, dict(main=prior, control=prior), refs,
                               dict(main={failure}, control=set()))
        json.dumps(result, allow_nan=False)
        self.assertEqual((result["diagnoses"], result["submissions"], result["published"]), (297, 264, 327))
        self.assertFalse(result["accepted"]["main"])
        self.assertTrue(result["accepted"]["control"])
        self.assertFalse(result["gates"]["primary"]["acceptance"])
        self.assertEqual(result["release"]["main_strict"]["groups_for_review"], ["linked", "rules"])
        self.assertEqual(sum(g["affected"] for g in result["affected"]["main"]["by_group"].values()), 2)
        primary = result["comparisons"]["judge1"]
        self.assertEqual(primary["effects"]["main-prior"]["ci"], [0., 0.])
        self.assertEqual(primary["effects"]["main-control"]["net"], 0)
        self.assertEqual(primary["effects"]["main_strict-prior"]["net"], -1)
        main = primary["methods"]["main"]
        self.assertEqual(main["scores"]["strict"], 220)
        historic = read("experiments/claims33/attribution.json")["comparison"]["reports"]["main"]
        self.assertEqual(result["totals"]["main"], historic["totals"])
        self.assertEqual(main["scores"], historic["comparisons"]["judge1"]["scores"])
        self.assertEqual(main["relative"]["arms"], historic["comparisons"]["judge1"]["relative"]["arms"])
