import unittest

from scripts import budget_order33 as rank, budget_sources33 as exp, score_budget33 as score


class BudgetTest(unittest.TestCase):
    def test_rank_round_robin(self):
        families = {"a":1,"b":1,"c":2,"d":3}
        scores = {"1":dict(a=5,b=5,c=0,d=1),"2":dict(a=6,b=7,c=4,d=2)}
        self.assertEqual(rank.near_list(["1","2"],families,scores),["a","c","d"])

    def test_marginal_term_weight(self):
        x = dict(queries={"1":["w","u"],"2":["w"],"3":[]},
                 values={"a":{"w":2},"b":{"w":1.5},"c":{"u":1}},
                 families=dict(a=1,b=2,c=3))
        order,gains = rank.complement(x,rank.lexical(x),["a","b","c"])
        self.assertEqual(order,["a","c","b"])
        self.assertEqual(gains,[1.66666667,0.33333333,0])

    def test_cannot_skip_expensive_source(self):
        fees = {k:dict(input=n,output=1) for k,n in zip("abc",(4,7,1))}
        p = exp.prefix("abc",fees,12,7)
        self.assertEqual((p["n"],p["spent"],p["next_code"],p["remaining"]),(1,12,"b",0))
        self.assertEqual(exp.prefix("abc",fees,16,7)["n"],1)
        self.assertEqual(exp.prefix("abc",fees,7,7)["n"],0)
        with self.assertRaises(ValueError):
            exp.prefix("abc",fees,6,7)
        with self.assertRaises(KeyError):
            exp.prefix("z",fees,10)

    def test_interval_and_atomic_additions(self):
        fees = {k:dict(input=n,output=1) for k,n in zip("abc",(4,2,1))}
        links = dict(a={"r"},b={"r","s"},c={"t"})
        s = score.interval(dict(A="abc",B="ba"),fees,links,7,12,{"A":2})
        self.assertEqual(s["area"],dict(A=7,B=10))
        self.assertEqual(s["curve"][-1]["roots"],dict(A=3,B=2))
        gap = score.compare("acb","b",links)
        self.assertEqual((gap["same_n_delta"],gap["more_n_delta"],gap["delta"]),(-1,2,1))

    def test_status_and_unique_roots(self):
        links = {"1":set(),"2":set(),"3":{"T01.E1"},"4":{"T01.E1"}}
        data = {c:dict(rules=[] if c=="1" else [c],characters=0) for c in links}
        row = score.describe(list(links),links,data,{"T01.E1"})
        self.assertEqual(row["categories"],dict(no_rules=1,unmatched=1,novel=1,repeat=1))
        self.assertEqual((row["effective"],row["roots"],row["missed"],row["papers"]),(2,1,1,1))

    def test_raw_budget(self):
        ranks,aliases,record,fees = score.budget()
        families = exp.read(rank.ROOT/"features.json")["families"]
        self.assertEqual(len(set(aliases.values())),162)
        self.assertEqual((len(record["used"]),len(record["new"]),record["extra"]),(79,36,["C041"]))
        for k,seq in ranks.items():
            self.assertEqual(len(seq),len({families[c] for c in seq}))
        for mode,settings in record["plans"].items():
            for plan in settings.values():
                for k,seq in score.selected(ranks,plan).items():
                    used = sum(exp.total(fees[c]) for c in seq)
                    if mode=="total" and k=="A":
                        used += exp.FIXED
                    self.assertLessEqual(used,plan["cap"])
                    self.assertGreater(used+exp.total(fees[ranks[k][len(seq)]]),plan["cap"])

    def test_release_recount(self):
        result = score.score()
        self.assertEqual(result,exp.read(exp.ROOT/"results.json"))
        for policy,expected in (("majority",[[31,27,26],[34,33,33]]),
                                ("first_two",[[29,25,23],[32,30,30]]),
                                ("unanimous",[[26,23,22],[28,26,27]])):
            summary = result["policies"][policy]
            for cap,counts in zip(exp.LIMITS,expected):
                arms = summary["total"][str(cap)]["arms"]
                self.assertEqual([arms[k]["roots"] for k in "ABC"],counts)
        majority = result["policies"]["majority"]
        for step in majority["interval"]["curve"]:
            self.assertGreaterEqual(step["roots"]["A"],max(step["roots"][k] for k in "BC"))
        self.assertEqual(result["robustness"]["BA"]["remove"]["C038"],0)
        self.assertEqual(result["robustness"]["CA"]["remove"]["C069"],4)
        self.assertTrue(all(item["preferred"] is None for item in result["robustness"].values()))
