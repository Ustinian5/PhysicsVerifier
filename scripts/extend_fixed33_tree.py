"""Append only uncovered fixed-33 tree arms. Never change prior answers or expose targets to authors."""
import json
import os
import signal
import sys
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from scripts import author_tree_prompt_comparison as author
from scripts import run_fixed33_tree as first

old, vr, require = first.old, first.vr, first.require
t, s = first.t, first.s
ROOT = first.OUT / "full33"
LOCAL = Path("results/fixed33_tree/full33")
ARMS = ("rule120b", "treeexpert")
PARENT = "673231156aafa2989aa676fc27e6d937bdc439942a7516df8560d9877e54fd57"


def freeze(out, extra):
    prior = vr.read(first.OUT / "plan.json")
    review = vr.read(first.OUT / "review.json")
    require(vr.sha(first.OUT/"plan.json") == PARENT and
            vr.sha(first.OUT/"review.json") == prior["review"], "Parent changed")
    wanted = {q["rule120b"]["source"] for q in review["rows"]
              if "treeexpert" not in q and "rule120b" in q}
    if extra:
        wanted.clear()
    for prefix in extra or ("f457f7", "c0502d"):
        file, = (author.CONSTRUCTION/"experiences").glob(prefix+"*.json")
        wanted.add(file.stem)
    require(len(wanted)==(len(extra) if extra else 12), "Unexpected writer scope")
    jobs = {}
    for sid in sorted(wanted):
        refs = vr.read(author.CONSTRUCTION/"experiences"/(sid+".json"))["evidence"]
        path = author.CONSTRUCTION/refs[0]["file"]
        original = vr.read(path)
        req = original["request"]
        system, user = req["messages"]
        require(vr.sha(path)==refs[0]["sha256"] and path.parts[-3]=="extract_experience"
                and original["status"]=="received" and original["response"]["model"]==req["model"]
                and req["model"].endswith("/gpt-oss-120b") and req["max_tokens"]==16384
                and req["reasoning_effort"]=="medium" and json.loads(user["content"])["sample_id"]==sid
                and sha256(system["content"].encode()).hexdigest()==author.PROMPT_SHA, "Bad tree history")
        body = dict(model=author.MODEL,instructions=system["content"],input=[user],
                    reasoning={"effort":"medium"},tools=[],max_output_tokens=16384,store=False,stream=True)
        jobs[sid] = dict(tree_receipt=refs[0], request=body,request_hash=vr.digest(body))
    taxonomy = vr.read(author.HISTORICAL/"corrected/pipeline/tree_bundle.json")["taxonomy"]
    old.save(out/"freeze.json",dict(version=author.VERSION, jobs=jobs, taxonomy=taxonomy,
             rows=[dict(index=q["index"]) for q in review["rows"] if "treeexpert" not in q],
             prompt_sha256=author.PROMPT_SHA))
    print(vr.sha(out/"freeze.json"))


def write(folder):
    out = folder.parents[2]
    pipe = folder/"credentials"
    os.mkfifo(pipe,0o600)
    def timeout(*args):
        raise TimeoutError("Credentials not received")
    signal.signal(signal.SIGALRM,timeout)
    signal.alarm(240)
    try:
        with pipe.open() as stream:
            settings = json.load(stream)
    finally:
        signal.alarm(0)
        pipe.unlink(missing_ok=True)
    if folder.name == "1" and out==ROOT:
        with patch.object(author,"dotenv_values",return_value=settings):
            author.author(ROOT,None,folder)
    else:
        resume_writer(settings,folder)
    author.verify(out)


def resume_writer(settings, folder):
    """Preserve every unsuccessful attempt, replay only terminal rejections or empty responses."""
    from concurrent.futures import ThreadPoolExecutor
    out = folder.parents[2]
    freeze = vr.read(out/"freeze.json")
    require(settings["OPENAI_BASE_URL"].rstrip("/")==author.earlier.URL,"Writer endpoint drift")

    def run(item):
        sid, spec = item
        path = out/"raw"/sid
        if (out/"rules"/(sid+".json")).exists():
            return
        for trial in range(3):
            for rec in path.glob("*.json"):
                if rec.name=="request.json":
                    continue
                data = vr.read(rec)
                events = rec.with_suffix(".events.jsonl")
                require(data["request_hash"]==spec["request_hash"],"Writer checkpoint drift")
                if (data.get("response") or {}).get("status") in ("completed","incomplete"):
                    continue
                empty = events.exists() and not any(json.loads(line).get("delta")
                        or json.loads(line).get("type") in ("response.completed","response.output_text.done")
                        for line in events.read_text().splitlines())
                failed = (data.get("response") or {}).get("status")=="failed" and events.exists() and not any(
                    str(json.loads(line).get("delta","")).strip() for line in events.read_text().splitlines())
                require(data.get("http_status") in (401,402,403,429,502,503,504) or empty or failed,
                        "Ambiguous author response, review before resubmission")
                archive = folder/"rejected"/sid/str(trial)
                archive.mkdir(parents=True,exist_ok=True)
                rec.rename(archive/rec.name)
                if events.exists():
                    events.rename(archive/events.name)
            try:
                slot = "BACKUP" if trial == 1 and settings.get("BACKUP") else "OPENAI_API_KEY"
                author.issue(out,sid,spec,{slot:settings[slot]},freeze["taxonomy"])
                return
            except (ValueError,RuntimeError) as exc:
                print(sid[:8],type(exc).__name__,flush=True)
                if trial==2:
                    raise
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(run,freeze["jobs"].items()))
    old.save(out/"complete.json",{sid:vr.sha(out/"rules"/(sid+".json")) for sid in freeze["jobs"]})


EXTRA = {13:402, 17:859, 27:867}
SCOPE = {13:"均匀电场不保证驻波的轴向应变均匀，先核对位移场与自由端条件",
         17:"两轨道根式须无量纲，半径须为长度，可排查质量或光速幂次",
         27:"固有时间前因子须为时间，反双曲函数自变量须无量纲"}
MATCH = {
    1: ("8d9b54", 0, "电感能量 LI²/2 对应单变量高斯权重，用配分函数导数核对均方电流。"),
    2: ("283707", 0, "环上物质点绕固定圆心转动，取切向加速度，区分径向分量。"),
    8: ("6fbb67", 0, "仅用半波光程差对应 π 相位差核对换算，传播时差仍须另求。"),
    9: ("1c197d", 0, "长螺线管理想化下取跨绕组安培回路，明确哪一段可取恒定切向场。"),
    10: ("805080", 0, "入流与出流均为通量加权，分别使用各自温度。"),
    13: ("2e2b47", 0, "沿杆轴用两个自由端的边界条件确定驻波系数，不能照搬弦的端点取值。"),
    17: ("093bde", 0, "仅用定半径不等于径向合力消失，修正势项与两正根条件仍需推导。"),
    19: ("1c197d", 0, "先对每根长直导线分别利用柱对称性，不能对双线总场直接提出环积分。"),
    20: ("8335c6", 1, "取位移方向为球坐标极轴，把径向和极角分量换回固定轴核对退极化场方向。"),
    21: ("45527c", 0, "比较纵向相邻带电粒子在观测系同时的间距，进而确定线密度。"),
    24: ("33f8fc", 0, "单次近遇按相对来速与黑洞速度的夹角估计能量变化，另求截面与相遇率。"),
    25: ("b9349a", 1, "高偏心率近抛物极限下近日点用临界逃逸速率，彗星为试验粒子。"),
    27: ("c0502d", 0, "区分固有时和坐标时下的速度导数。"),
    28: ("2449b5", 0, "用飞行时间对定点抛射初速平方求极小值。"),
}


def shard_plan(plan, shard):
    indices = plan["shards"][str(shard)]
    omit = "treeexpert" if shard==0 else "rule120b"
    return dict(plan,rows=[{k:v for k,v in q.items() if k!=omit} for q in plan["rows"]
                           if q["index"] in indices])


def prepare(early=False):
    from scripts import prepare_fixed33_solver as fixed
    parent = LOCAL.parent
    prior = vr.read(parent/"plan.json")
    require(vr.sha(parent/"plan.json")==PARENT, "Frozen input drift")
    build = {q["id"]:q for q in vr.read(fixed.ROOT/"corrected/source_screen/split.json")["build"]}
    guard = fixed.trial.FamilyScreen([dict(id=q["id"], question=q["messages"][1]["content"])
                                      for q in prior["rows"]])
    excluded = vr.read(fixed.BLIND/"gold_principle_trial/source_isolation_exclusions.json")
    tree = parent/"qwen30b_step_verifier"
    catalog = tree/"aligned_old99/final_revision_balanced/catalog.json"
    bundle = tree/"corrected/pipeline/tree_bundle.json"
    require(vr.sha(catalog)=="76ab53f2b97831d267dae24a3fdf3287d33f57ff900f7e1bc74a5dd607dbaf2b"
            and vr.sha(bundle)=="bb15a0709d4ff96cc625a35bc4c8c48a40018cb7a4f8574f0742dd08f3c7276c",
            "Tree changed")
    leaves = [c for d in vr.read(catalog)["domains"] for topic in d["topics"] for c in topic["rules"]]
    provenance = vr.read(bundle)["provenance"]
    expert = {}
    for root in [] if early else [*sorted((parent/"solver_tree_prompt_20261208").glob("*/verified.json")),LOCAL/"verified.json", *sorted(LOCAL.glob("supp*/verified.json"))]:
        receipt = vr.read(root)
        freeze_path = root.parent/"freeze.json"
        require(vr.sha(freeze_path)==receipt["freeze"] and receipt["model"]==author.MODEL
                and receipt["prompt_sha256"]==author.PROMPT_SHA, "Wrong writer")
        for sid, spec in vr.read(freeze_path)["jobs"].items():
            raw = root.parent/"rules"/(sid+".json")
            saved = vr.read(raw)
            require(vr.digest(spec["request"])==saved["request_hash"], "Author input drift")
            norm = root.parent/"normalized"/raw.name
            if norm.exists():
                require(vr.read(norm)["receipt"]==saved["receipt"], "Normalized receipt mismatch")
                saved = vr.read(norm)
            for index, leaf in enumerate((saved["value"] or {}).get("experience_rules",[])):
                expert.setdefault((sid,index),leaf)
    rows, audit = [], []
    for q in prior["rows"]:
        i = q["index"]
        if q.get("treeexpert") or (early and i not in EXTRA):
            continue
        row = {k:q[k] for k in ("index","messages","id")}
        sources, note = {}, SCOPE.get(i,"")
        if not early:
            prefix, ordinal, use = MATCH[i]
            note += " " + use
            sid, = {key for key,n in expert if key.startswith(prefix) and n==ordinal}
            sources["treeexpert"] = (sid,expert[sid,ordinal])
        if not q.get("rule120b"):
            leaf = leaves[EXTRA[i]]
            source, = {e["sample_id"] for e in provenance[leaf["rule_id"]]}
            sources["rule120b"] = (source,leaf)
        log = dict(index=i,note=note)
        for arm,(source,rule) in sources.items():
            require(source in build and source not in excluded and not guard.matches(build[source]),
                    "Ineligible history")
            row[arm] = "\n".join(rule[k] for k in ("title","trigger","check_logic"))
            log[arm] = dict(source=source, digest=vr.digest(row[arm]))
        rows.append(row)
        audit.append(log)
    if early:
        plan = dict(rows=rows,shards={"0":list(EXTRA)},
                    **{k:prior[k] for k in ("seeds","judge","rubric")})
        require(len(old.jobs(plan,ARMS))==9, "Wrong early panel")
        old.save(LOCAL/"early.json",plan)
        print(vr.sha(LOCAL/"early.json"))
        return
    require(len(rows)==len(MATCH)==14, "Unexpected coverage")
    ordered = [q["index"] for q in sorted(rows,key=lambda q:-len(q["messages"][1]["content"]))]
    shards = {"0":list(EXTRA), **{str(i+1):ordered[i::3] for i in range(3)}}
    old.save(LOCAL/"review.json",audit)
    plan = dict(rows=rows,shards=shards,review=vr.sha(LOCAL/"review.json"),
                **{k:prior[k] for k in ("seeds","judge","rubric")})
    tasks = old.jobs(plan,ARMS)
    require(old.jobs(shard_plan(plan,0),ARMS)==old.jobs(vr.read(LOCAL/"early.json"),ARMS), "Early drift")
    require(len(tasks)==51 and set(tasks).isdisjoint(old.jobs(prior,first.ARMS)), "Duplicate request")
    old.save(LOCAL/"plan.json",plan)
    print(vr.sha(LOCAL/"plan.json"),shards)


def score(plan):
    base = vr.read(old.OUT/"plan.json")
    partial = vr.read(first.OUT/"plan.json")
    require(vr.sha(first.OUT/"plan.json")==PARENT and
            partial["prior"]==vr.sha(old.OUT/"plan.json") and
            vr.sha(ROOT/"review.json")==plan["review"] and
            all(plan[k]==base[k]==partial[k] for k in ("judge","rubric","seeds")),
            "Parent audit failed")
    for source in (old.OUT,first.OUT):
        require(vr.sha(source/"grades.json")==vr.read(source/"result.json")["grades"],
                "Prior grades changed")
    pure = old.jobs(base,("pure",))
    require(old.jobs(partial,("pure",))==pure and
            all(pure[k]==v for k,v in old.jobs(plan,("pure",)).items()),"Questions changed")
    answers = first.replay(old.OUT,base,old.ARMS)
    before = first.replay(first.OUT,partial,first.ARMS)
    added = first.replay(ROOT,plan,ARMS)
    require(not (before.keys() & added.keys()) and len(added)==51, "Duplicate or missing answers")
    answers.update(before)
    answers.update(added)
    arms = ("pure","skill120b","skillexpert","rule120b","treeexpert")
    ids = list(range(1,34))
    values = {arm:[[answers[f"{i}-{seed}-{arm}"] for seed in plan["seeds"]] for i in ids]
              for arm in arms}
    require(len(pure)==99 and len(before)==246 and len(plan["seeds"])==3, "Panel drift")
    counts = {k:list(map(sum,v)) for k,v in values.items()}
    stats = {k:t.paired(values["pure"],values[k]) for k in arms[1:]}
    stats["treeexpert_vs_rule120b"] = t.paired(values["rule120b"],values["treeexpert"])
    stats["skillexpert_vs_skill120b"] = t.paired(values["skill120b"],values["skillexpert"])
    old.save(ROOT/"result.json",dict(plan=vr.sha(ROOT/"plan.json"),prior=PARENT,
             grades=vr.sha(ROOT/"grades.json"),parent_grades=vr.sha(first.OUT/"grades.json"),
             baseline_grades=vr.sha(old.OUT/"grades.json"), indices=ids, total=99,
             correct={k:sum(v) for k,v in counts.items()}, counts=counts, paired=stats))


def main():
    if sys.argv[1:] in (["prepare"],["early"]):
        prepare(sys.argv[1]=="early")
        return
    s.check_host()
    if sys.argv[1] == "freeze":
        batch = sys.argv[2] if len(sys.argv)>2 else ""
        require(batch in ("","supp1","supp2","supp3"),"Unexpected batch")
        freeze(ROOT/batch,sys.argv[3:])
        return
    stage, fingerprint, attempt, mode, gpu = sys.argv[1:]
    out = ROOT if not stage.startswith("supp") else ROOT/stage
    if stage.startswith("supp"):
        stage = "author"
    path = out/("freeze.json" if stage=="author" else "early.json" if stage=="shard0" else "plan.json")
    require(vr.sha(path)==fingerprint and mode in ("run","confirm"), "Release mismatch")
    sig = vr.digest([stage,fingerprint,gpu,vr.sha(Path(__file__)),
                     vr.sha(ROOT/"grades.json") if stage=="score" else None])
    directory = out/stage
    def action(folder):
        plan = vr.read(path)
        if stage=="author":
            write(folder)
        elif stage=="score":
            score(plan)
        else:
            with patch.multiple(t,OUT=ROOT,ARMS=ARMS,shard_plan=shard_plan), patch.object(s,"jobs",old.jobs):
                if stage=="collect":
                    t.collect(plan)
                else:
                    require(stage in ("shard0","shard1","shard2","shard3"),"Wrong stage")
                    t.solve(folder,directory,plan,int(stage[-1]),int(gpu))
    s.detached(directory,int(attempt),sig,action,mode=="confirm",check_host=s.check_host)


if __name__ == "__main__":
    main()
