"""Diagnostics must not reinterpret an unreviewed candidate as a failed author."""
from unittest import TestCase

from scripts import source_signal48 as signal
from scripts.physics_relation_cues import features, similarity
from scripts.select_sources33 import words


class TestSignal(TestCase):
    def test_explicit_opposite_conditions_with_same_bm25_terms(self):
        slide = "A wheel of radius R rolls with slipping. Find its angular speed."
        stick = slide.replace("with slipping", "without slipping")
        self.assertEqual(words(slide), words(stick))
        a, b = features(slide), features(stick)
        self.assertEqual(similarity(a,b), 0)
        self.assertEqual(similarity(a,b), similarity(b,a))
        self.assertGreater(similarity(b,b),0)
        self.assertEqual(similarity(features(""),a),0)

    def test_zero_match_and_percentile_ties(self):
        self.assertEqual(signal.midranks(dict(a=1,b=1,c=0,d=2)),dict(a=4,b=4,c=0,d=7))
        self.assertEqual(signal.midranks(dict(a=0,b=0)),dict(a=0,b=0))
        with self.assertRaises(ValueError):
            signal.midranks(dict(a=float("nan")))

    def test_second_best_over_distinct_target_papers(self):
        a = dict(t1=dict(i=5,j=2,k=0),t2=dict(i=0,j=3,k=0))
        b = dict(t1=dict(i=0,j=0,k=0),t2=dict(i=1,j=2,k=3))
        scores = signal.signals(a,b)
        self.assertEqual(scores["i"],dict(lexical=0,physical=0,mean=1))
        self.assertEqual(scores["j"],dict(lexical=3,physical=0,mean=3))
        self.assertEqual(scores["k"],dict(lexical=0,physical=0,mean=0))

    def test_boundary_does_not_favour_an_existing_label(self):
        scores = dict(a=4,b=2,c=2,d=2,e=1)
        row = signal.fixed_screen(scores,{"a","b","c"},2)
        self.assertEqual((row["low"],row["high"],row["expected"]),(1,2,1.6667))
        self.assertEqual(signal.discrimination(dict(a=0,b=0),{"a"})["concordance"],.5)
        self.assertIsNone(signal.discrimination(scores,set())["concordance"])

    def test_first_use_differs_from_unique_contribution(self):
        hits = dict(a={"x"},b={"x"},c={"y"},d=set(),e=set())
        states = {k:dict(rules=["r"] if k!="e" else []) for k in hits}
        rows = signal.classify(list(hits),states,hits)
        self.assertEqual([v["status"] for v in rows.values()],["new","repeat","new","unmatched","empty"])
        self.assertEqual(rows["a"]["irreplaceable"],[])
        self.assertEqual(rows["c"]["irreplaceable"],["y"])

    def test_frozen_inputs_and_coverage(self):
        result = signal.report()
        self.assertEqual(result,signal.read(signal.ROOT/"results.json"))
        self.assertEqual([result[k] for k in ("multiple_strong","multiple_bm25","shared")],[27,24,6])
        self.assertEqual(result["tests"]["lexical"]["outside_48"]["n"],114)
        self.assertEqual(result["tests"]["lexical"]["outside_48"]["positive"],11)
        self.assertEqual(result["unreviewed_families"], dict(
            candidates=106, families=99, multiple_candidates=10, multiple_families=10))
        main = result["decisions"]["majority"]
        self.assertEqual((main["pairs_observed"],main["matched_on_nominated"]),(45,27))
        counts = main["sources"]["all"]["by_strong_count"]
        self.assertEqual([(counts[b]["n"],counts[b]["valid"]) for b in signal.BANDS],
                         [(16,4),(16,6),(16,12)])
        for name, stats in main["effectiveness_in_48"].items():
            self.assertEqual((stats["n"],stats["positive"]),(48,22))
            self.assertEqual(result["tests"][name]["all_candidates"]["n"],162)
