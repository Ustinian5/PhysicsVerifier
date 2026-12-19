"""Independent pool, offline model adapters, and prior expert-library reproduction."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from rule_framework import compact_library as lib
from rule_framework.verified_resume import read, sha
from scripts import build_small_library as build, compact_library_trial as trial
from scripts.select_sources33 import save

DEV = "Water exits a cylindrical reservoir through a narrow opening. Derive the head dependence."
RESERVED = "Estimate the induced voltage in a copper loop as a magnet approaches the coil along its axis."
NEEDS = {"T01":["Compare pressure heads","Apply volume conservation"]}
CATALOG = {"domains":[dict(id="mechanics",name="Mechanics",summary="Motion",
                           topics=[dict(id="energy",name="Energy",summary="Conservation")])]}
CONFIG = dict(size=2, seed=91, batches=1, selector={"model":"selector-a"}, author={"model":"author-b"})


def scope():
    return dict(development={"T01":DEV}, reserved={"test":RESERVED}, exclude=[], merge={},
                sources={"a":"Calculate the range of a projectile launched from a cliff.",
                         "b":"A vibrating string supports stationary waves. Determine its tension.",
                         "c":"Estimate the energy of a compressed spring."},
                families=dict(a="fa",b="fb",c="fc"))


def rating(x=2):
    return dict(hits={"T01.1":x}, why="Conservation step", risk=[])


def sample(sid, question):
    return dict(id=sid, question=question, prediction="student_line\nstep two",
                official_reference=dict(context="origin_background", label=["private_label"],
                                        unit=["J"], marking=[dict(desc="private_criterion", pt=1)]))


def reply(run, name, value, wrong=False):
    spec = read(run/"requests"/(name+".json"))
    save(run/"replies"/(name+".json"),
         dict(request=spec["request"], profile=CONFIG["author"] if wrong else spec["profile"],
              answer=value, usage=dict(input=100, cached=70, output=10)))


def valid():
    error = dict(id="E1", type="units", message="Wrong unit", correction="Use joules",
                 line_start=1, line_end=1, rule_status="included", reason="Transferable")
    rule = dict(source_error_ids=["E1"], error_type="units", title="Energy", trigger="Energy balance",
                check_logic="Check that each term has the dimensions of energy.")
    return dict(topic_key="T1",semantic_audit=dict(status="error_found",summary="Units",
                key_errors=[error], uncertain=[]),experience_rules=[rule])


class Construction(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.run_dir = Path(work.name)
        save(self.run_dir/"input/config.json", CONFIG)
        save(self.run_dir/"input/scope.json", scope())

    def prepare(self):
        run = self.run_dir
        self.assertEqual(build.advance(run)["pending"],["needs"])
        reply(run, "needs", json.dumps(NEEDS))
        self.assertEqual(build.advance(run)["pending"],["match0"])
        reply(run, "match0", dict(C001=rating(), C002=rating(), C003=rating(1)))
        order = build.advance(run)["selected"]
        self.assertEqual(set(order),{"a","b"})
        return {s:sample(s,scope()["sources"][s]) for s in order}

    def test_offline_two_roles_and_replay(self):
        run = self.run_dir
        samples = self.prepare()
        save(run/"input/samples.json", samples)
        save(run/"input/taxonomy.json", CATALOG)
        self.assertEqual(build.advance(run)["pending"],["review0001","review0002"])
        early = (run/"requests/match0.json").read_text()
        self.assertNotIn(RESERVED, early)
        self.assertNotIn("private_label", early)
        author = read(run/"requests/review0001.json")
        content = author["messages"][1]["content"]
        self.assertTrue(all(t in content for t in ("private_label","private_criterion","origin_background",
                                                    "student_line","Energy")))
        self.assertTrue(all(t not in content for t in (DEV,RESERVED)))
        reply(run, "review0001", valid())
        self.assertEqual(build.advance(run)["pending"],["review0002"])
        self.assertFalse((run/"library.json").exists())
        reply(run,"review0002","{malformed")
        final = build.advance(run)
        self.assertEqual(final["total_tokens"],440)
        self.assertEqual(final["states"],dict(error_found=1,invalid_output=1))
        self.assertEqual(final["rules"],1)
        self.assertEqual(list(read(run/"library.json").values()),[
            "Energy\nEnergy balance\nCheck that each term has the dimensions of energy."])
        self.assertEqual(build.advance(run),final)
        (run/"replies/review0001.json").write_text((run/"replies/review0001.json").read_text()+" ")
        with self.assertRaisesRegex(ValueError,"Frozen"):
            build.advance(run)

    def test_wrong_model(self):
        build.advance(self.run_dir)
        reply(self.run_dir,"needs",NEEDS,wrong=True)
        with self.assertRaisesRegex(ValueError,"profile"):
            build.advance(self.run_dir)

    def test_no_heldout_material_in_author_input(self):
        run = self.run_dir
        samples = self.prepare()
        samples["b"]["official_reference"]["marking"][0]["desc"] = RESERVED
        save(run/"input/samples.json",samples)
        save(run/"input/taxonomy.json",CATALOG)
        with self.assertRaises(ValueError):
            build.advance(run)
        self.assertFalse(list((run/"requests").glob("review*.json")))
        _, guard = build.isolation(scope())
        row = sample("a",scope()["sources"]["a"])
        row["prediction"] = "More context. "+DEV
        with self.assertRaises(ValueError):
            build.verify_payload(guard,build.review_messages(row,CATALOG))

    def test_family_quarantine_and_unknown_inputs(self):
        s = scope()
        s["sources"]["c"] = RESERVED
        s["merge"] = {"fc":"fb"}
        p = build.public_pool(s)
        self.assertEqual(p["excluded"],["b","c"])
        s["exclude"] = ["not-present"]
        with self.assertRaises(ValueError):
            build.public_pool(s)
        with self.assertRaises(ValueError):
            build.public_pool(dict(scope(), scores={}))

    def test_premerged_shortlist_and_no_risk_backfill(self):
        s = scope()
        s["sources"] = {str(i):"Stationary pendulum "+str(i) for i in range(7)}
        s["families"] = {k:"family"+k for k in s["sources"]}
        s["merge"] = {"family0":"family1"}
        p = build.public_pool(s)
        self.assertEqual(len(set(p["families"].values())),6)
        rows = {k:rating() for k in p["candidates"]}
        rows["C002"]["risk"] = ["T01"]
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            build.choose(p,NEEDS,rows,size=6,seed=1)
        choice = build.choose(p,NEEDS,rows,size=5,seed=1)
        self.assertNotIn(p["candidates"]["C002"],choice["ids"])

    def test_duplicate_collapse_keeps_both_origins(self):
        rows = [dict(id=k,source=k,text=v,errors=["E1"]) for k,v in zip("abc",("x","x","X"))]
        out = lib.publish(rows)
        self.assertEqual(len(out["library"]),2)
        a,b,c = out["manifest"]["trace"]
        self.assertEqual(a["published_id"],b["published_id"])
        self.assertNotEqual(a["published_id"],c["published_id"])

    def test_equivalence_is_direct_only(self):
        rows = [dict(id=k,source=k,text=k,errors=["E1"]) for k in "abc"]
        ballots = {}
        for seed in "xyz":
            visible,keys = lib.packet(rows,seed)
            reverse = {v:k for k,v in keys.items()}
            ballots[seed] = dict(choices={k:[next(iter(v)),"ok"] for k,v in visible.items()},
                                 equivalent=[[reverse[a],reverse[b],"ok"] for a,b in ("ab","bc")])
        out = lib.publish(rows,"equivalent",ballots)
        self.assertEqual(set(out["library"].values()),{"a","c"})

    def test_frozen_library(self):
        scored = trial.score()
        self.assertEqual(scored,read(trial.ROOT/"results.json"))
        for n,expected in ((12,(31,15,21)),(24,(34,19,28))):
            methods = scored["sizes"][str(n)]["policies"]["majority"]["methods"]
            self.assertEqual(tuple(methods[k]["roots"] for k in ("original","first","choice")),expected)
            self.assertEqual(methods["equivalent"]["rules"],methods["original"]["rules"])
        trial.export(12,self.run_dir)
        for name in ("library.json","provenance.json"):
            self.assertEqual(sha(self.run_dir/name),sha(trial.ROOT/"example"/name))
