"""Offline review for original 120B skills and the two tree-prompt rule banks."""
import json
from pathlib import Path
from scripts import prepare_fixed33_solver as f, run_fixed33_tree as runner
from scripts.author_tree_prompt_comparison import PROMPT_SHA
from scripts.run_tree_prompt_expansion import FIELDS

vr, require = f.vr, f.require
D = Path("results/fixed33_tree")
BASE = Path("results/solver_fixed33_1209")
# Catalog index, expert historical source prefix and output ordinal, offline scope of use.
MATCH = [
(719,None,"电感二次能量每自由度均分，只用单分量结论"),
(180,None,"环上切向加速度的角加速度项"),
(175,"a44ef9.0","底点相对地面的滑移与摩擦方向"),
(53,"f0c5ba.1","飞行时间与叶片反冲的速度合成，不能忽略叶片动能"),
(94,"c215d4.0","静止阈值与分段恒力平移振动中心"),
(39,"a44ef9.1","固定面无滑移的速度约束"),
(94,"979b1b.1","静摩擦合力上限，不能分别取分量上限"),
(773,None,"将传播光程差换为相位差，另求传播时差"),
(551,None,"跨绕组安培回路计数，另求磁链和力矩"),
(709,None,"两侧均按穿孔速度加权，出流均能题面已给，须用于入流"),
(94,"979b1b.1","弓弦粘滑转换时的摩擦条件"),
(175,"d6538d.1","脱离前球心连线定长，相对运动需保留基座反冲"),
(None,None,"缺压电本构与电极耦合"),
(65,"3ecd94.0","磁场碰撞间弧线的弦长与端点"),
(94,"c215d4.0","分段滑动摩擦与停止条件，恒力平移各段平衡位置"),
(175,"d6538d.1","最低点前相对半径固定，中心可平移"),
(None,None,"缺修正有效势驻点及两正根约束"),
(175,"0db0b8.0","同角速度下两地速度差，按各自所在位置取共转速度"),
(551,None,"回路所围的有向穿面电流"),
(610,None,"电子云位移的均匀极化球退极化场"),
(804,None,"取同一观测时刻的带电粒子间隔，不能把不同事件的空间差当长度"),
(94,"979b1b.1","光滑墙与粗糙地面分开列条件"),
(27,"c215d4.1","相对距离分段极值与每次碰撞后的新初值"),
(43,None,"仅在单次近遇近似下估算引力弹弓的速度改变量"),
(277,None,"高偏心率近日点取近抛物逃逸极限"),
(175,"073351.0","接触点切向速度相同，法向另列恢复条件"),
(None,None,"缺恒固有加速度与固有时变换"),
(53,None,"用竖直速度方程约束到达横梁时的速度，另做优化"),
(94,"979b1b.1","分别检查每个接触面的静摩擦上限"),
(175,"d6538d.1","杆两端相对运动定长，另计各自磁力"),
(674,"4c0815.0","隔板尚未抬起时上腔定容，下腔被压缩"),
(175,"d6538d.1","绳绷紧时两端相对运动定长"),
(56,"093bde.0","两外电荷所受库仑合力提供向心力"),
]


def author_inputs():
    root = f.BLIND / "expert_skill_trial/authoring/production"
    template = vr.read(next(root.glob("*/request.json")))["request"]
    jobs = {}
    for code, item in vr.read(f.OUT / "original/authors.json").items():
        body = item["response"]
        require(template["messages"][0]["content"] == body["instructions"]
                and template["reasoning_effort"] == body["reasoning"]["effort"]
                and template["max_tokens"] == body["max_output_tokens"], "Mixed author prompts")
        jobs[code] = dict(chat=dict(template, messages=[template["messages"][0], *body["input"]]))
    require(set(jobs) == {"01", "02", "13", "17"}, "Wrong supplements")
    path = D / "authors.json"
    if not path.exists():
        path.write_text(json.dumps(dict(jobs=jobs), ensure_ascii=False))
    require(vr.read(path) == dict(jobs=jobs), "Author request drift")


def prepare():
    author_inputs()
    require(vr.sha(BASE/"plan.json") == "0cfe5a86851d130048c6e4565c9d8ae9baff9b0751c9d8a670dba0d37e2f1f83",
            "Baseline changed")
    prior = vr.read(BASE / "plan.json")
    audit = vr.read(f.OUT / "audit.json")
    require(len(MATCH) == len(prior["rows"]) == 33 and
            vr.digest([q["skills"] for q in audit["rows"]]) == f.DELIVERIES, "Panel drift")
    tree = D / "qwen30b_step_verifier"
    bundle = vr.read(tree / "corrected/pipeline/tree_bundle.json")
    cat = vr.read(tree / "aligned_old99/final_revision_balanced/catalog.json")
    require(vr.sha(tree / "corrected/pipeline/tree_bundle.json") ==
            "bb15a0709d4ff96cc625a35bc4c8c48a40018cb7a4f8574f0742dd08f3c7276c" and
            vr.sha(tree / "aligned_old99/final_revision_balanced/catalog.json") ==
            "76ab53f2b97831d267dae24a3fdf3287d33f57ff900f7e1bc74a5dd607dbaf2b", "Catalog drift")
    leaves = [x for u in cat["domains"] for t in u["topics"] for x in t["rules"]]
    experts = {}
    for root in sorted((D / "solver_tree_prompt_20261208").glob("*/verified.json")):
        info = vr.read(root)
        lock = root.parent / "freeze.json"
        require(vr.sha(lock) == info["freeze"] and info["prompt_sha256"] == PROMPT_SHA
                and info["model"] == "gpt-6.2-astra", "Expert release drift")
        for sid, job in vr.read(lock)["jobs"].items():
            result = vr.read(root.parent / "rules" / (sid + ".json"))
            require(result["request_hash"] == vr.digest(job["request"]), "Wrong expert source")
            normalized = root.parent / "normalized" / (sid + ".json")
            if normalized.exists():
                require(vr.read(normalized)["receipt"] == result["receipt"], "Normalization drift")
                result = vr.read(normalized)
            cards = (result["value"] or {}).get("experience_rules", [])
            require(len(cards) == info["sources"][sid]["rules"], "Rule count drift")
            experts.setdefault(sid, cards)
    require(len(leaves)==895 and len(experts)==32, "Wrong tree release")
    build = {x["id"]:x for x in vr.read(f.ROOT / "corrected/source_screen/split.json")["build"]}
    excluded = vr.read(f.BLIND / "gold_principle_trial/source_isolation_exclusions.json")
    guard = f.trial.FamilyScreen([dict(id=q["id"],question=q["messages"][1]["content"]) for q in prior["rows"]])
    skills = {}
    for job, pair in vr.read(f.BLIND / "expert_skill_trial/banks.json").items():
        for card in pair["expert"]["skills"]:
            key = f.card_id(card)
            if key in audit["authors"]:
                root = f.BLIND / "expert_skill_trial/authoring/production" / job
                prod = pair["production"]
                require(vr.sha(root/"request.json") == prod["request"] and
                        vr.sha(root/"raw.json") == prod["raw"] and
                        runner.t.sources.skills(vr.read(root/"raw.json")["choices"][0]["message"]["content"])
                        == prod["skills"], "Historical 120B skill drift")
                skills[key], = prod["skills"]
    missing, rows, review = set(), [], []
    for (idx, ref, note), q, orig in zip(MATCH,prior["rows"],audit["rows"],strict=True):
        row = {k:q[k] for k in ("id","messages","index")}
        require(row["index"] == orig["index"], "Index drift")
        log = dict(index=q["index"], scope=note, skills=orig["skills"])
        for arm in runner.ARMS[1:]:
            if arm == "rule120b":
                if idx is None:
                    continue
                leaf = leaves[idx]
                sid, = {z["sample_id"] for z in bundle["provenance"][leaf["rule_id"]]}
                if sid not in experts:
                    missing.add(sid)
                log["leaf"] = leaf["rule_id"]
            else:
                if ref is None:
                    continue
                prefix, position = ref.split(".")
                sid, = [k for k in experts if k.startswith(prefix)]
                leaf = experts[sid][int(position)]
            require(sid in build and sid not in excluded and not guard.matches(build[sid]), "Isolation " + sid)
            row[arm] = "\n".join(leaf[k] for k in FIELDS)
            log[arm] = dict(source=sid, digest=vr.digest(row[arm]))
        rows.append(row)
        review.append(log)
    vr.atomic(D/"review.json", dict(rows=review, missing=sorted(missing)))
    print("missing histories",len(missing),"covered", [sum(k in q for q in rows) for k in runner.ARMS[1:]])
    jobs = vr.read(D/"authors.json")["jobs"]
    for code, spec in vr.read(f.OUT / "original/authors.json").items():
        path = D/"author/cards"/(code+".json")
        if not path.exists():
            return
        saved = vr.read(path)
        body = jobs[code]["chat"]
        require(saved["request"] == vr.digest(body) and saved["receipt"] == vr.sha(D/"author/raw"/path.name)
                and body["messages"] == [dict(role="system", content=spec["response"]["instructions"]),
                                         *spec["response"]["input"]], "Skill receipt drift")
        skills[spec["original"]], = saved["skills"]
    require(set(skills)==set(audit["authors"]), "Incomplete skill pairs")
    for row, orig in zip(rows,audit["rows"],strict=True):
        row["skill120b"] = "\n\n".join(skills[k]["title"]+"\n"+skills[k]["text"] for k in orig["skills"])
    shards = {str(i):[] for i in range(4)}
    for q in sorted(rows,key=lambda q:-sum(k in q for k in runner.ARMS)):
        group = min(shards,key=lambda g:sum(sum(k in rows[j-1] for k in runner.ARMS) for j in shards[g]))
        shards[group].append(q["index"])
    plan = dict(rows=rows,shards=shards,prior=vr.sha(BASE/"plan.json"),review=vr.sha(D/"review.json"),
                **{k:prior[k] for k in ("seeds","judge","rubric")})
    runner.old.save(D/"plan.json",plan)
    print(vr.sha(D/"plan.json"))


if __name__ == "__main__":
    prepare()
