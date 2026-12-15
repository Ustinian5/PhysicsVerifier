"""Pure-data checks for the paired fixed33 release and its reversed-order comparison."""
import unittest

from scripts import bench33_v2 as study
from rule_framework.verified_resume import digest


def demo():
    row = dict(id="q", question="Problem", context="", prediction="第一步\nF=ma\n下一步")
    error = dict(quote="F=ma", claim="an error", root_id="E1", premises="p",
                 correct_relation="relation", reason="r", status="confirmed")
    unresolved = dict(error, quote="第一步", root_id="E2", status="unresolved")
    result = dict(errors=[error, unresolved])
    return row, result


class ReleaseTests(unittest.TestCase):
    def test_no_reference_or_unresolved_leak_into_active(self):
        row, result = demo()
        out = study.project(row, result)
        self.assertEqual([r["root_id"] for r in out["roots"]], ["E1"])
        self.assertEqual(set(out["roots"][0]), set(study.FIELDS))
        self.assertEqual([g["error_id"] for g in out["unresolved"]], ["q/E2"])
        self.assertNotIn("root_id", study.masked(out)[0])
        self.assertEqual(out["gt"][0]["start_char"], 4)
        self.assertEqual(out["gt"][0]["end_char"], 8)

    def test_repeated_and_missing_quotes(self):
        row, result = demo()
        for text in ("F=maF=ma", "other"):
            with self.assertRaises(ValueError):
                study.project(dict(row, prediction=text), result)

    def test_restore_integrity(self):
        row, result = demo()
        labels = [study.project(row, result)]
        details = [dict(id="q", annotation=dict(result=result))]
        pack = study.compact(labels, details)
        self.assertEqual(study.restore([row], pack, digest(labels), digest(details)), labels)
        self.assertNotIn("quote", pack[0]["annotation"]["result"]["errors"][0])
        with self.assertRaises(ValueError):
            study.restore([dict(row, question="X")], pack, digest(labels), digest(details))
        pack[0]["annotation"]["result"]["errors"][0]["evidence_span"][1] -= 1
        with self.assertRaises(ValueError):
            study.restore([row], pack, digest(labels), digest(details))

    def test_reverse_and_coverage(self):
        row, result = demo()
        paper = study.project(row, result)
        empty = dict(roots=[])
        for i in range(1, 34):
            choices = []
            for order in ("first", "second"):
                is_left = study.mixed(order, i)
                choices.append(is_left)
                a, b = (paper, empty) if is_left else (empty, paper)
                body = {"A": study.masked(a), "B": study.masked(b)}
                group = dict(A=[1] if is_left else [], B=[] if is_left else [1],
                             choice="A" if is_left else "B", kind="coverage", why="verified")
                v = dict(groups=[group], request_sha256=digest(body), shared_omissions=[])
                out = study.unmask(v, i, order, a, b, body)
                self.assertEqual(out["groups"][0]["new"], ["E1"])
                self.assertEqual(out["direction"], "new")
                for changed in ([], [group, group]):
                    with self.assertRaises(ValueError):
                        study.unmask(dict(v, groups=changed), i, order, a, b, body)
            self.assertNotEqual(*choices)

    def test_conservative_verdict(self):
        self.assertEqual(study.direction("new", "new"), "new")
        self.assertEqual(study.direction("old", "new"), "mixed_or_opposed")
        self.assertEqual(study.direction("mixed", "mixed"), "mixed")
        self.assertEqual(study.direction("new", "equal"), "unconfirmed")
        self.assertEqual(study.direction("new", "uncertain"), "unconfirmed")

    def test_no_double_count_or_alignment_by_id(self):
        a = dict(groups=[dict(old=["E1"], new=[], prefer="new"),
                         dict(old=["E2", "E3"], new=["E1"], prefer="old"),
                         dict(old=[], new=["E2"], prefer="new")])
        b = dict(groups=[dict(old=["E1"], new=[], prefer="new"),
                         dict(old=["E3", "E2"], new=["E1"], prefer="old"),
                         dict(old=[], new=["E2"], prefer="?")])
        self.assertEqual(study.concordant(a, b), {"removed_invalid": 1, "regrouped_for_old": 1})
