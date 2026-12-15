"""从已发布的逐卷裁判记录复算单次首检阶段总表，无需模型或私有原件。"""

import hashlib
import json
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def load(name, expected=None):
    data = (EXPERIMENTS / f"{name}_results.json").read_bytes()
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"{name} 与下游记录的版本不一致")
    return json.loads(data)


def joined_rows(judge):
    multi = load("multi_position33")
    single = load("location_no_rules33", multi["parent_sha256"])
    guided = load("expert_application33", single["parent_sha256"])
    direct = load("expert_direct33")
    sources = {"freeze": "freeze.json", "publication": "published_checks.json",
               "machine": "readout.json", "codex": "offline_verification/readout.json"}
    if guided["parent_sha256"] != {k: direct["sha256"][v] for k, v in sources.items()}:
        raise ValueError("原始首检或裁判记录不一致")
    correction = multi["correction"]
    rows = []
    seen = set()
    for d, g, s, m in zip(direct["rows"], guided["rows"], single["rows"], multi["rows"], strict=True):
        key = m["id"]
        if key in seen or any((r["id"], r["i"]) != (key, m["i"]) for r in (d, g, s)):
            raise ValueError(f"题号或题目不一致 {key}")
        seen.add(key)
        field = "audit_hits" if judge == "codex" else "primary_hits"
        for arm, source in (("P", "pure"), ("R", "treeexpert")):
            if (d[source]["published"] != g[judge][arm]["published"]
                    or set(d[source][field]) != set(g[judge][arm]["hits"])):
                raise ValueError(f"直投判分复用不一致 {key}")
        fixed = m["i"] == correction["paper"]
        if fixed and g["rule"] != correction["omitted"]:
            raise ValueError("修正卷的原规则不符")
        if (g[judge]["L"] != s[judge]["L"] or s[judge]["N"] != m[judge]["N"]
                or (not fixed and s[judge]["L"] != m[judge]["L"])):
            raise ValueError(f"单位置判分复用不一致 {key}")
        if not g["target"] == s["target"] == m["original"] or m["original"] not in m["targets"]:
            raise ValueError(f"原目标未保留 {key}")
        # R 和 G 的第 27 卷未修正，只在七组共同子集上读取这两臂。
        arms = dict(m[judge], P=g[judge]["P"])
        if not fixed:
            arms.update(R=g[judge]["R"], G=g[judge]["G"])
        scope = set(d["scope"])
        if not set(m["targets"]) <= scope or any(not set(v["hits"]) <= scope for v in arms.values()):
            raise ValueError(f"未登记的根因 {key}")
        rows.append((m, len(scope), arms))
    return rows


def report(rows, arms):
    total = sum(n for _, n, _ in rows)
    print(f"{len(rows)} 卷 / {total} 个根因     命中/发布  精确率  召回率  整卷F1  原目标/新增/其余")
    hits, scores = {}, {}
    for arm in arms:
        found = {(m["id"], h) for m, _, a in rows for h in a[arm]["hits"]}
        n = len(found)
        published = sum(a[arm]["published"] for _, _, a in rows)
        original = sum((m["id"], m["original"]) in found for m, _, _ in rows)
        covered = sum((m["id"], h) in found for m, _, _ in rows for h in m["targets"])
        hits[arm] = found
        scores[arm] = 200 * n / (total + published)
        print(f"{arm:>22} {n:2}/{published}    {100*n/published:5.2f}   {100*n/total:5.2f}   "
              f"{scores[arm]:5.2f}    {original}/{covered-original}/{n-covered}")
    for x, y in ("VP", "VU", "VL", "LN", "UN", "RP", "GL"):
        if x in arms and y in arms:
            print(f"{x}-{y} {scores[x]-scores[y]:+.2f} 点  "
                  f"补 {len(hits[x]-hits[y])} 丢 {len(hits[y]-hits[x])}")


if __name__ == "__main__":
    for judge in ("codex", "machine"):
        print("Codex 主裁" if judge == "codex" else "120B 盲裁")
        rows = joined_rows(judge)
        report(rows, "PNLUV")
        report([r for r in rows if "R" in r[2]], "PRNLGUV")
