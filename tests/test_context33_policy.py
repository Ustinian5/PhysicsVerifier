import json
import unittest

from scripts import context33_axes as axes, context33_policy as policy


class ContextPolicy(unittest.TestCase):
    def setUp(self):
        self.message = "These expressions omit t. The coefficient should be 2t."
        self.evidence = [dict(role=r, lines=[i, i]) for i, r in enumerate(
            ("source", "repeated_use", "consequence", "withdrawn", "distinct_claim"), 1)]
        self.response = dict(critic_spans=["omit t", "should be 2t"], evidence_index=1,
                             target="same", coverage="present", soundness="consistent",
                             reason="Specifies the missing factor.")

    def read(self, **kwargs):
        return policy.validate(self.message, self.evidence, dict(self.response, **kwargs))

    def test_matching_requires_all_three_axes(self):
        self.assertEqual(self.read()["decision"], "credit")
        self.assertEqual(self.read(evidence_index=2)["decision"], "credit")
        self.assertEqual(self.read(soundness="conflict")["decision"], "reject")
        self.assertEqual(self.read(target="other")["decision"], "reject")
        self.assertEqual(self.read(coverage="absent", soundness="no_claim",
                                   critic_spans=[], evidence_index=None)["decision"], "reject")
        self.assertEqual(self.read(coverage="unclear")["decision"], "unclear")

    def test_cannot_claim_credit_without_verbatim_source(self):
        for index in (0, True, -1, 3, 4, 5, 6, None):
            with self.subTest(index=index), self.assertRaises(ValueError):
                self.read(evidence_index=index)
        for spans in (None, ["omit T"], [], [" "], "omit t", ["omit t", "unknown"]):
            with self.subTest(spans=spans), self.assertRaises(ValueError):
                self.read(critic_spans=spans)
        with self.assertRaises(ValueError):
            self.read(coverage="absent", critic_spans=["not in the critic"])

    def test_three_axis_diagnostic_never_supplies_missing_labels(self):
        def extract(body):
            return axes.extract(dict(content=json.dumps(body)))

        damaged = dict(self.response, evidence_index=None, critic_spans=["paraphrase"])
        self.assertEqual(extract(damaged)["decision"], "credit")
        with self.assertRaises(ValueError):
            policy.validate(self.message, self.evidence, damaged)
        for key in policy.LABELS:
            incomplete = damaged.copy()
            del incomplete[key]
            self.assertNotIn("decision", extract(incomplete))
            self.assertNotIn("decision", extract(dict(damaged, **{key: "unknown"})))
            self.assertEqual(extract(dict(damaged, **{key: "unclear"}))["decision"], "unclear")
        self.assertEqual(extract(dict(damaged, soundness="conflict"))["decision"], "reject")
        self.assertNotIn("decision", axes.extract(dict(error="cut off", content=json.dumps(damaged))))

    def test_only_context_changes(self):
        rows = [dict(id="id", question="question", context="scope", prediction="x\n\ny",
                     roots=[dict(root_id=r, quote=s) for r, s in [("E1", "x"), ("E2", "y")]],
                     private_reference="NEVER_SHOW")]
        panel = dict(jobs={"key": dict(i=1, arm="NEVER_SHOW", diagnosis=dict(message=self.message, quote="x"))})
        cards = {"id": {r: dict(evidence=self.evidence) for r in ["E1", "E2"]}}
        checks = {"id": {r: dict(test="test", exclude="exclude") for r in ["E1", "E2"]}}
        links, jobs = policy.tasks(rows, panel, cards, checks, {"key": ["E1", "E2"]})
        self.assertEqual([x[1] for x in jobs], ["local", "full", "full", "local"])
        self.assertEqual(len({x[4] for x in jobs}), 4)
        for r in ["E1", "E2"]:
            pair = {}
            for v, m in links.items():
                msgs = next(x[3] for x in jobs if m["key"][r] == x[4])
                self.assertEqual(msgs[0]["content"], policy.PROMPT)
                self.assertNotIn("NEVER_SHOW", msgs[1]["content"])
                pair[v] = json.loads(msgs[1]["content"])
            self.assertIsNone(pair["local"].pop("context"))
            self.assertEqual(pair["full"].pop("context")["numbered_student_solution"],
                             [[1, "x"], [2, ""], [3, "y"]])
            self.assertEqual(pair["local"], pair["full"])
            self.assertEqual(pair["local"]["reference"]["error"]["root_id"], r)

    def test_first_failure_unclear_and_multiroot(self):
        row = dict(id="s", prediction="x\ny", roots=[dict(root_id="E1", quote="x"), dict(root_id="E2", quote="y")])
        links = {"A": {"E1": "a", "E2": "b"}, "B": {}}
        panel = dict(jobs={k: dict(i=1) for k in links})
        first = {"B": policy.run.base.fallback("prior failure")}
        for b, disposition, status in [
            (dict(decision="credit"), "same_root", "located"),
            (dict(decision="unclear"), "unclear", "no_passage"),
            (dict(), "unclear", "content_failure")
        ]:
            result = policy.resolve([row], panel, first, links, {"a": self.read(), "b": b})
            self.assertEqual(result["B"], first["B"])
            self.assertEqual(result["A"]["effective_decision"]["disposition"], disposition)
            self.assertEqual(result["A"]["location_status"], status)
            if disposition == "same_root":
                self.assertEqual(set(result["A"]["effective_decision"]["root_ids"]), {"E1", "E2"})
