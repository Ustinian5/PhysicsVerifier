"""Protocol checks use invented identifiers and strings only."""
import json
import unittest
from dataclasses import replace

from scripts.distill_sources24 import Assessment, MODE, candidate, compare, messages, paired_requests, parse, size


class DesignTests(unittest.TestCase):
    def test_only_one_instruction_varies(self):
        record = 'Example "message"\nAnother line\nproposed correction'
        left, right = (messages(k, record) for k in ("B", "C"))
        self.assertEqual(left[1], right[1])
        self.assertEqual(json.loads(right[1]["content"]), {"record": record})
        self.assertEqual(left[0]["content"].replace(MODE["B"], ""),
                         right[0]["content"].replace(MODE["C"], ""))
        with self.assertRaises(ValueError):
            messages("C", {"record": record, "target": "secret"})

    def test_no_note_leak_or_automatic_truncation(self):
        note = "private note"
        card = "x" * 321
        self.assertEqual(parse(json.dumps(dict(card=card, note=note))), (card, note))
        self.assertEqual(parse(json.dumps(dict(card=None, note=note))), (None, note))
        for text in ('{"card":"", "note":"n"}', '{"card":"x", "note":"n", "card":"y"}',
                     '{"card":null}', '{"card":"x", "note":"n","score":9}'):
            with self.assertRaises(ValueError):
                parse(text)

    def test_alternating_requests_do_not_share_records(self):
        schedule = list(paired_requests({"id_1":"first", "id_2":"second"}))
        self.assertEqual([arm for _, arm, _ in schedule], list("BCCB"))
        for key, _, req in schedule:
            self.assertNotIn(key, json.dumps(req))
            self.assertEqual(len(req["messages"]), 2)
            self.assertNotIn("second" if key == "id_1" else "first", req["messages"][1]["content"])

    def setUp(self):
        self.records = {"s": "z"*100, "q": "w"*100}
        self.cards = {"s": "x"*40, "q": "y"*40}
        self.orig = Assessment(links=frozenset({("s","u","t")}),
                               preserved=frozenset({("s","u"), ("q","v")}),
                               covered=frozenset({"t"}), risk=frozenset({"s"}),
                               guarded=frozenset(), wrong_additions=frozenset(), failed=frozenset())

    def assess(self, change, misses=frozenset({"t"})):
        return compare(self.orig, change, misses, self.records, self.cards)

    def test_replacement_and_new_hints_are_not_retention(self):
        change = replace(self.orig, links=frozenset({("q","v","t"), ("q","v","new")}),
                         covered=frozenset({"t","new"}))
        result = self.assess(change)
        self.assertEqual(result["added_coverage"], ["new"])
        self.assertEqual(result["lost_coverage"], [])
        self.assertEqual(result["lost"], ["t"])
        self.assertFalse(result["eligible"])

    def test_empty_or_irrelevant_is_not_an_improvement(self):
        self.cards["s"] = None
        change = replace(self.orig, links=frozenset(), preserved=frozenset({("q","v")}),
                         risk=frozenset(), covered=frozenset())
        result = self.assess(change)
        self.assertEqual(result["uncredited"], ["s"])
        self.assertEqual(result["risk_fixed"], [])
        self.assertGreater(result["effective"], result["visible"])
        with self.assertRaises(ValueError):
            size(self.records, {"s": None}, set())

    def test_gate_and_source_safeguards(self):
        change = replace(self.orig, risk=frozenset(), guarded=frozenset({"s"}))
        self.assertEqual(self.assess(change)["risk_fixed"], ["s"])
        self.assertTrue(self.assess(change)["eligible"])
        self.assertFalse(self.assess(change, set())["eligible"])
        self.assertFalse(self.assess(replace(change, risk=frozenset({"q"})))["eligible"])
        self.assertFalse(self.assess(replace(change, wrong_additions=frozenset({"q"})))["eligible"])
        self.assertFalse(self.assess(replace(change, failed=frozenset({"q"})))["eligible"])

    def test_exact_retention_boundary_and_duplicate_support(self):
        targets = frozenset("0123456789")
        keys = frozenset(("s","u",t) for t in targets)
        self.orig = replace(self.orig, links=keys | {("q","v","0")}, covered=targets)
        for count, passes in [(9, True), (8, False)]:
            trial = replace(self.orig, links=frozenset(k for k in keys if int(k[2]) < count))
            result = self.assess(trial, targets)
            self.assertEqual(len(result["kept"]), count)
            self.assertEqual(result["eligible"], passes)

    def test_no_winner_from_an_unresolved_tradeoff(self):
        b = self.assess(self.orig)
        c = self.assess(replace(self.orig, risk=frozenset(), guarded=frozenset({"s"})))
        self.assertEqual(candidate(b, c), "C")
        self.assertEqual(candidate(b, b), "B")
        self.assertEqual(candidate(b, dict(c, failures=["s"])), "undecided")
        self.assertEqual(candidate(dict(b, eligible=False), dict(c, eligible=False)), "A")
        keys = list("0123456789")
        self.assertEqual(candidate(dict(b, base=keys, kept=keys),
                                   dict(c, base=keys, kept=keys[:-1])), "undecided")
