"""Check first-pass sealing, input visibility and paired decisions offline."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import audit_recheck33 as audit, run_recheck33 as run


def report(finding):
    return dict(reading="claim", check="test", finding=finding)


class RecheckSchedule(unittest.TestCase):
    def setUp(self):
        row = dict(prediction="alpha\nbeta", roots=[
            dict(root_id=r, quote=q, claim="argument", correct_relation="rule",
                 reason="reason", premises="conditions") for r, q in (("X", "alpha"), ("Y", "beta"))])
        panel = dict(jobs=dict(a=dict(i=1, diagnosis=dict(message="argument", quote="alpha")),
                               b=dict(i=1, diagnosis=dict(message="no support", quote="beta"))))
        project = run.run.policy.project
        vote = dict(a=project(row, {"X", "Y"}, "vote"), b=run.run.base.fallback("original tie"))
        prior = dict(a=project(row, {"X"}, "old"), b=vote["b"])
        prior_reports = dict(a={"X": dict(attribution="supported", ground="old alpha"),
                                "Y": dict(attribution="missing", ground="old beta")}, b={})
        nearby = dict(a={"X": "another claim", "Y": "another concern"}, b={})
        self.packet = [[row], panel, vote, prior, prior_reports, nearby, {}]
        opposite = dict(a=dict(X=report("unsupported"), Y=report("identified")), b={})
        self.frozen = dict(first=run.order(run.schedule(self.packet)),
                           potential=run.order(run.schedule(self.packet, opposite)))

    def test_only_challenged_pairs_recur_and_failed_reading_preserves_old_decision(self):
        with TemporaryDirectory() as path:
            out = Path(path)

            def replies(stage, jobs):
                if stage == "first":
                    self.assertEqual(len(jobs), 2)
                    for _, _, rid, msgs, *_ in jobs:
                        self.assertNotIn("old ", msgs[1]["content"])
                        yield report("identified" if rid == "Y" else "uncertain")
                    return
                self.assertEqual(run.read(out/"disputes.json")["pairs"], 1)
                self.assertEqual([j[1:3] for j in jobs], [("main", "Y"), ("control", "Y")])
                main, masked = (json.loads(t[3][1]["content"]) for t in jobs)
                self.assertEqual(main.pop("earlier_summary"), "old beta")
                self.assertIsNone(masked.pop("earlier_summary"))
                self.assertEqual(main, masked)
                yield report("identified")
                yield None

            reviews, (answers, fails) = run.collect(out, self.packet, self.frozen, replies)
            self.assertEqual(answers["control"], self.packet[3])
            self.assertEqual(answers["main"]["b"], self.packet[3]["b"])
            self.assertEqual(audit.scoring.stats.targets(answers["main"]["a"]), {"X", "Y"})
            self.assertEqual(fails, {"main": [], "control": ["a"]})
            flow = audit.funnel(self.packet[4], run.read(out/"first.json"), reviews, answers, self.packet[2])
            self.assertEqual(flow["first"]["disputed_error"], 1)
            self.assertEqual(flow["main"]["reversed_error"], 1)
            self.assertEqual(flow["control"]["retained_error"], 1)

    def test_no_challenges_no_second_requests(self):
        def replies(stage, jobs):
            if stage == "second":
                self.assertEqual(jobs, [])
            return [report("uncertain") for _ in jobs]

        with TemporaryDirectory() as path:
            _, (arms, failures) = run.collect(Path(path), self.packet, self.frozen, replies)
        self.assertTrue(all(a == self.packet[3] for a in arms.values()))
        self.assertEqual(failures, dict(main=[], control=[]))
