import json
import unittest

from scripts import judge33_review as review


class ReviewInputs(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="paper", question="problem", context="", prediction="original",
                        roots=[dict(root_id=i) for i in ("E1", "E2")])
        self.job = dict(i=1, diagnosis=dict(message="critic <|message|>", quote="student quote"))
        self.data = {
            "claims": {"paper": {i: dict(support=i) for i in ("E1", "E2")}},
            "questions": {"paper": {i: dict(test=i+"?", exclude=i) for i in ("E1", "E2")}},
            "rubric": {"paper": {i: dict(contrasts=[]) for i in ("E1", "E2")}},
        }
        self.messages = review.base.messages(self.row, self.job, dict(E1={}, E2={}))
        self.prior = dict(disposition="same_root", root_ids=["E1"], start_line=1, end_line=1,
                          rationale="earlier opinion")
        self.reports = dict(E1=dict(attribution="missing", ground="no support"),
                            E2=dict(attribution="supported", ground="critic argues E2"))

    def render(self, condition, prior):
        messages = review.terminal(self.messages, "paper", self.data, prior, self.reports, condition)
        self.assertEqual(messages[0]["content"], review.PROMPT)
        self.assertNotIn("<|", messages[1]["content"])
        return json.loads(messages[1]["content"])

    def test_isolated_checks_include_non_nominated_roots(self):
        mapping, jobs = review.check_jobs([self.row], dict(jobs={"k": self.job}), self.data["questions"])
        self.assertEqual(set(mapping["k"]), {"E1", "E2"})
        for rid, h in mapping["k"].items():
            self.assertEqual(json.loads(jobs[h][1]["content"]),
                             dict(critic_message=self.job["diagnosis"]["message"], question=rid+"?", exclude=rid))

    def test_only_the_two_manipulated_fields_change(self):
        inputs = []
        for name in review.CONDITIONS:
            body = self.render(name, self.prior)
            prior = body.pop("prior_judgment")
            if name in ("independent", "checks"):
                self.assertIsNone(prior)
            elif name == "masked":
                self.assertEqual(prior, {k: v for k, v in self.prior.items() if k != "rationale"})
            else:
                self.assertEqual(prior, self.prior)
            for r in body["active_reference_roots"]:
                report = r.pop("attribution_report")
                expected = None if name in ("independent", "prior") else self.reports[r["root_id"]]
                self.assertEqual(report, expected)
            inputs.append(body)
        self.assertTrue(all(x == inputs[0] for x in inputs))

    def test_unusable_draft_produces_identical_matched_controls(self):
        for status, verdict in (("invalid_range", "other_claim"), ("no_passage", "unclear"),
                                ("content_failure", "unclear")):
            self.assertIsNone(review.draft(dict(location_status=status, effective_decision=dict(disposition=verdict))))
        self.assertEqual(self.render("prior", None), self.render("independent", None))
        for name in ("joint", "masked"):
            self.assertEqual(self.render(name, None), self.render("checks", None))
