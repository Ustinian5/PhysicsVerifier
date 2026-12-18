"""Checks for blind presentation, unique votes and sensitivity analysis."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts import review_distill24 as study
from scripts.distill_sources24 import Assessment


class ReviewTests(unittest.TestCase):
    def test_same_body_once_and_no_vote_for_abstention(self):
        cards = {a:{"s":t} for a,t in zip("ABC",("x","x",None))}
        self.assertEqual(study.shuffled("job","s",cards),{"a":["A","B"]})
        self.assertEqual(study.blind("job","s",cards),{"a":"x"})

    def test_frozen_artifact(self):
        with TemporaryDirectory() as d:
            p = Path(d) / "ballot.json"
            study.save(p,{"v":["yes"]})
            study.save(p,{"v":["yes"]})
            with self.assertRaises(ValueError):
                study.save(p,{"v":["no"]})

    def test_packets_partition_each_pair_three_times(self):
        pairs = {(s, f"t{i}") for s,count in (("s1",45),("s2",5),("s3",16)) for i in range(count)}
        jobs = study.target_jobs(pairs)
        self.assertEqual(len(jobs),9)
        for i in "123":
            cases = [(s,t) for j in range(3) for s,ts in jobs["match"+i+str(j)].items() for t in ts]
            self.assertCountEqual(cases,pairs)

    def test_deleting_an_entire_family_preserves_alternative_support(self):
        first,second,other = "S01.E1","S01.E2","S02.E1"
        x,y,z = "T01.E1","T02.E1","T02.E2"
        cards = {a:{s:("a"*100 if a=="A" else "b"*30) for s in [first,second,other]} for a in "ABC"}
        links = frozenset({(first,"u",x),(second,"v",y),(other,"u",x)})
        orig = Assessment(links,frozenset((s,u) for s,u,_ in links),frozenset([x,y]),
                          frozenset(),frozenset(),frozenset(),frozenset())
        full = dict(A=orig,B=replace(orig,wrong_additions=frozenset({first})),
                    C=replace(orig,links=frozenset({(other,"u",x)}),covered=frozenset({x,z})))
        supports = {a:{(s,t) for s,_,t in value.links} for a,value in full.items()}
        supports["C"].add((other,z))
        args = (full, supports, dict(keys=[x,y,z],missed=[x,y]), cards)
        initial = study.evaluate(*args)
        self.assertEqual(initial["candidate"],"A")
        self.assertEqual(initial["comparison"]["C"]["lost"],[y])
        self.assertEqual(initial["comparison"]["C"]["added_coverage"],[z])
        removed = study.evaluate(*args,"S01")
        self.assertEqual((removed["base"],removed["candidate"]),(1,"B"))
        self.assertEqual(study.evaluate(*args,"T02")["candidate"],"C")
        self.assertEqual(study.evaluate(*args,"T01")["C"]["kept"],0)


if __name__ == "__main__":
    unittest.main()
