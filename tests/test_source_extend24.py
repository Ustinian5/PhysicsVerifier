"""Replay the 12 + 12 comparison and guard the common starting set."""
from unittest import TestCase

from scripts import source_extend24 as ext


class ExtensionReplay(TestCase):
    def test_enrollment(self):
        p = ext.frozen()
        self.assertEqual((len(p["base"]),len(p["chosen"])),(12,36))
        self.assertNotIn("C131",p["chosen"])
        a = p["additions"]
        self.assertFalse(set(a["original"]) & set(a["breadth"]))
        self.assertEqual(a["alternate"][::2], a["original"][:6])
        self.assertEqual(a["alternate"][1::2], a["breadth"][:6])
        self.assertEqual(set(a["alternate"]),set(a["reverse"]))
        self.assertEqual([p["strength"][c] for c in a["breadth"]], [3]*3+[2]*9)

    def test_dedup_and_reference(self):
        hits = {"base":{"T1.E1"},"a":{"T1.E1","T1.E2"},"b":{"T1.E2"},"c":set()}
        r = ext.measure(["base"],{"more":["a","b","c"]},hits)["more"]
        self.assertEqual((r["effective"],r["contribute"],r["added"],r["new_papers"]),(2,2,1,[]))
        self.assertEqual(r["new_roots"],["T1.E2"])
        without_base = ext.measure([],{"more":["a","b","c"]},hits)["more"]
        self.assertEqual((without_base["added"],without_base["new_papers"]),(2,["T1"]))

    def test_replay(self):
        r = ext.score()
        self.assertEqual(r,ext.read(ext.ROOT/"results.json"))
        self.assertEqual(len(r["sources"]),36)
        self.assertEqual(sum(len(v["rules"]) for v in r["sources"].values()),61)
        p = r["policies"]["majority"]
        self.assertEqual(len(p["base"]["roots"]),31)
        self.assertEqual(p["base"]["effective"],9)
        for row in r["policies"].values():
            self.assertEqual(row["arms"]["alternate"],row["arms"]["reverse"])
            self.assertEqual(len(row["drop_one"]),36)
        for k,expected in {"original":(5,3,3),"breadth":(8,6,1),"alternate":(7,3,1)}.items():
            row = p["arms"][k]
            self.assertEqual((row["effective"],row["added"],len(row["new_papers"])),expected)
            self.assertEqual(row["total_effective"],9+row["effective"])
            self.assertEqual(row["total"],31+row["added"])
        self.assertTrue(all(z["alternate_minus_breadth"]["added"] < 0 for z in p["drop_one"].values()))
