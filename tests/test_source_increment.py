"""Boundary checks for incremental coverage and anonymized rule-to-need grading."""
from collections import Counter
from unittest import TestCase

from scripts import source_increment as inc, library_support as library


class Increment(TestCase):
    def test_per_paper_maximum(self):
        hits = {"T1.1":2,"T1.2":2,"T2.1":2,"T3.1":1}
        self.assertEqual(inc.gaps(hits,{}),(2,4))
        self.assertEqual(inc.gaps(hits,{"T1.1":2,"T1.2":1}),(2,3))
        self.assertEqual(inc.gaps(hits,hits),(2,0))

    def test_shared_root_and_lost_support(self):
        codes = list("abc")
        targets = {"a":{"x","y"},"b":{"y","z"},"c":set()}
        signals = {"a":[2,0],"b":[2,1],"c":[2,0]}
        result = inc.predict(codes,targets,signals)
        self.assertEqual(result["lost_without_zero"],["x"])
        self.assertEqual(result["no_gap_useful"],1)
        self.assertEqual(inc.discrimination(codes,signals,targets)["rate"],.75)
        signals["c"] = [3,0]
        self.assertIsNone(inc.discrimination(codes,signals,targets)["rate"])

    def test_distinct(self):
        self.assertAlmostEqual(inc.expected_distinct(Counter("aab"),2),1.6667)
        self.assertEqual(inc.expected_distinct(Counter(),0),0)
        self.assertEqual(inc.expected_distinct(Counter("aab"),3),2)

    def test_same_rule_required(self):
        votes = [{("a","t"):2,("a","v"):1},{("b","t"):2,("a","v"):2},{("c","t"):2}]
        covered = library.exposures(["a","b","c"],votes)
        self.assertEqual(covered["t"],0)
        self.assertEqual(covered["v"],1)
        self.assertEqual(library.exposures(["b"],votes)["v"],0)

    def test_fixed_prefix_recount(self):
        result = inc.summarize()
        self.assertEqual(result,inc.read(inc.ROOT/"results.json"))
        rows = result["policies"]["majority"]
        for n in ("12","24"):
            self.assertEqual(rows[n]["paired"]["gap"],0)
            self.assertEqual(len(rows[n]["paired"]["lost_without_zero"]),4)
        self.assertEqual(rows["48"]["prior"],41)
        self.assertEqual(rows["48"]["groups"]["strong"]["added"],3)

    def test_strict_and_reader_stability(self):
        def fixture(higher, tied, lower):
            return {"same_b":{"higher":higher,"tied":tied,"lower":lower}}
        row = {key:{"outcomes":{"majority":fixture(6,4,1)}} for key in (*library.JOBS,"median")}
        self.assertTrue(library.useful(row))
        row["median"]["outcomes"]["unanimous"] = fixture(1,4,2)
        self.assertFalse(library.useful(row))
        row["median"]["outcomes"]["unanimous"] = fixture(2,4,1)
        row["median"]["outcomes"]["majority"] = fixture(2,5,1)
        self.assertFalse(library.useful(row))
        row["median"]["outcomes"]["majority"] = fixture(3,3,1)
        row["j1"]["outcomes"]["majority"] = fixture(1,2,3)
        self.assertFalse(library.useful(row))

    def test_rule_support_release(self):
        result = library.score()
        self.assertEqual(result,inc.read(inc.ROOT/"library_results.json"))
        self.assertFalse(result["proceed"])
        for n,predicted,kept in (("12",24,17),("24",30,21)):
            row = result["budgets"][n]["median"]
            coverage = row["coverage"]
            self.assertEqual(coverage["predicted"],predicted)
            self.assertEqual(len(coverage["kept"]),kept)
            self.assertEqual(sum(len(coverage[k]) for k in ("kept","partial","absent")),predicted)
            self.assertEqual(row["outcomes"]["majority"]["paired"]["lost_without_zero"],
                             ["T26.E1","T30.E7"])


class ExtensionDesign(TestCase):
    def test_breadth_and_alternation(self):
        from scripts.extend_source_mix import extensions
        # A and E are variants. B and G are variants. Three needs on one paper count once.
        families = dict(zip("ABCDEFGH","abcdafbh"))
        hits = {c:{} for c in families}
        hits["C"] = {"T1.1":2,"T1.2":2,"T1.3":2}
        hits["G"] = {"T1.1":2,"T2.1":2}
        hits["H"] = {"T1.2":2,"T2.1":2,"T3.1":1}
        hits["E"] = {"T1.1":2,"T2.1":2,"T3.1":2}
        baseline = list("ABCDF")
        plan = extensions(baseline,families,hits,initial=1,count=4)
        self.assertEqual(plan["base"],["A"])
        self.assertEqual(plan["additions"]["original"],list("BCDF"))
        self.assertEqual(plan["additions"]["breadth"],list("GHCD"))
        self.assertEqual(plan["additions"]["alternate"],list("BHCD"))
        self.assertEqual(plan["additions"]["reverse"],list("GCHD"))
        self.assertEqual(plan["strength"]["C"],1)
        self.assertNotIn("E",plan["lists"]["breadth"])

    def test_missing_and_repeated(self):
        from scripts.extend_source_mix import extensions
        for families,hits in ((dict(A=1,B=2,C=3),dict(A={},B={})),
                              (dict(A=1,B=2,C=1),dict(A={},B={},C={}))):
            with self.assertRaises(ValueError):
                extensions(list("ABC"),families,hits,initial=1,count=2)
