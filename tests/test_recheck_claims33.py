"""Synthetic fixtures only. No access to the judge archives or model services."""
import itertools
import json
import unittest

from scripts import recheck_claims33 as review


def reading(label):
    return None if label is None else dict(reading="critic", check="comparison", finding=label)


class RecheckRules(unittest.TestCase):
    def setUp(self):
        self.row = dict(prediction="alpha\nbeta", roots=[
            dict(root_id=rid, quote=quote, claim="claim", correct_relation="relation",
                 premises="hypotheses", reason="reason", hidden="forbidden")
            for rid, quote in (("E1", "alpha"), ("E2", "beta"))])
        self.project = lambda ids: review.original.policy.project(self.row, set(ids), "fixture")
        self.report = dict(attribution="supported", ground="old reading")

    def test_information_boundary(self):
        args = (dict(message="critical <|text|>", quote="excerpt", arm="forbidden"), self.row["roots"][0])
        first = review.messages(*args)
        control = review.messages(*args, nearby="neighbor")
        main = review.messages(*args, nearby="neighbor", earlier_summary="old reading")
        self.assertNotIn("earlier_summary", first[1]["content"])
        for pair in (first, control, main):
            for text in ("forbidden", "<|", "E1", "attribution"):
                self.assertNotIn(text, pair[1]["content"])
        self.assertEqual(main[0], control[0])
        one, two = [json.loads(m[1]["content"]) for m in (main, control)]
        self.assertEqual(one.pop("earlier_summary"), "old reading")
        self.assertIsNone(two.pop("earlier_summary"))
        self.assertEqual(one, two)
        with self.assertRaises(ValueError):
            review.messages(*args, earlier_summary="leak")

    def test_keep_unless_two_definite_opposing_readings(self):
        labels = ["identified", "different", "unsupported", "incompatible", "uncertain", None]
        for status, a, b in itertools.product(("supported", "missing", "opposite"), labels, labels):
            accepted = status == "supported"
            prior = self.project(["E1"] if accepted else [])
            reports = {"E1": dict(self.report, attribution=status)}
            first = {"E1": reading(a)}
            challenge = a in (review.REJECT if accepted else {"identified"})
            self.assertEqual(review.challenges(reports, first), {"E1"} if challenge else set())
            second = {"E1": reading(b)} if challenge else {}
            result = review.resolve(self.row, self.project(["E1"]), prior, reports, first, second)
            flip = challenge and b in (review.REJECT if accepted else {"identified"})
            self.assertEqual(bool(review.original.stats.targets(result)), accepted != flip)
            if not flip:
                self.assertIs(result, prior)

    def test_two_roots_can_swap_but_never_expand(self):
        prior = self.project(["E1"])
        reports = {"E1": self.report, "E2": dict(self.report, attribution="missing")}
        decisions = dict(E1=reading("unsupported"), E2=reading("identified"))
        vote = self.project(["E1", "E2"])
        result = review.resolve(self.row, vote, prior, reports, decisions, decisions)
        self.assertEqual(review.original.stats.targets(result), {"E2"})
        for args in [(prior, prior, reports, decisions, decisions), (vote, prior, reports, decisions, {}),
                     (vote, prior, reports, {}, {}), (vote, prior, reports, decisions, dict(decisions, E3=None))]:
            with self.assertRaises(ValueError):
                review.resolve(self.row, *args)

    def test_upstream_failure_is_unchanged(self):
        for initial in (self.project([]), review.original.base.fallback("fixture")):
            self.assertIs(review.resolve(self.row, initial, initial, {}, {}, {}), initial)
        for invalid in (dict(reading="", check="ok", finding="identified"), reading("invalid"),
                        dict(reading("identified"), extra="root")):
            with self.assertRaises(ValueError):
                review.validate(invalid)
