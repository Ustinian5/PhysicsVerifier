"""In-source replay only. Never use these construction rows for transfer evaluation."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

from scripts import run_fixed33_rag as rag
from scripts.run_tree_prompt_expansion import FIELDS

vr, require, old, s, t = rag.vr, rag.require, rag.old, rag.s, rag.t
fixed, full = rag.fixed, rag.full
LOCAL = Path("results/solver_original_1210")
ROOT = rag.ROOT.parent / LOCAL.name
ARMS = (
    "pure",
    "rag120b",
    "ragexpert",
    "skill120b",
    "skillexpert",
    "rule120b",
    "treeexpert",
)
PANEL = [
    "080c96",
    "113bfb",
    "1413d7",
    "1c197d",
    "415e0e",
    "5cc36f",
    "62956d",
    "77c682",
    "ce1e35",
]
EXTRA = [p for p in PANEL if p not in ("1c197d", "ce1e35")]
REFERENCE = "Official exam reference answer for the current problem"


def expert_rules(path, sid, question):
    lock = path / "freeze.json"
    receipt = vr.read(path / "verified.json")
    spec = vr.read(lock)["jobs"][sid]
    record = vr.read(path / "rules" / (sid + ".json"))
    require(
        vr.sha(lock) == receipt["freeze"]
        and receipt["model"] == full.author.MODEL
        and receipt["prompt_sha256"] == full.author.PROMPT_SHA
        and record["request_hash"] == vr.digest(spec["request"])
        and json.loads(spec["request"]["input"][0]["content"])["question"] == question,
        sid,
    )
    norm = path / "normalized" / (sid + ".json")
    if norm.exists():
        require(vr.read(norm)["receipt"] == record["receipt"], sid)
        record = vr.read(norm)
    cards = record["value"]["experience_rules"]
    require(len(cards) == receipt["sources"][sid]["rules"] > 0, sid)
    return rules(cards)


def rules(cards):
    require(cards, "Empty rule set")
    return "\n\n".join("\n".join(card[k] for k in FIELDS) for card in cards)


def notes(audit):
    return json.dumps(
        {"historical_library_case": {"historical_review": audit}}, ensure_ascii=False
    )


def skills(sid, question, tree):
    bank = fixed.BLIND / "expert_skill_trial"
    routes = vr.read(bank / "routes.json")
    pairs = vr.read(bank / "banks.json")
    packets = []
    supplements = vr.read(fixed.OUT / "original/authors.json")
    prompt = supplements["01"]["response"]["instructions"]
    for job in sorted({v["job"] for v in routes.values() if v["source"] == sid}):
        pair = pairs[job]
        root = bank / "authoring/production" / job
        prod = pair["production"]
        messages = vr.read(root / "request.json")["request"]["messages"]
        require(
            vr.sha(root / "request.json") == prod["request"]
            and vr.sha(root / "raw.json") == prod["raw"]
            and messages[0]["content"] == prompt
            and pair["expert"]["model"] == full.author.MODEL,
            job,
        )
        packets.append((job, messages[1], prod, pair["expert"]))
    for code, spec in supplements.items():
        if spec["source"] != sid:
            continue
        body = spec["response"]
        chat = vr.read(tree / "authors.json")["jobs"][code]["chat"]
        name = code + ".json"
        prod = vr.read(tree / "author/cards" / name)
        expert = vr.read(fixed.OUT / "original/cards" / name)
        require(
            body["instructions"] == prompt
            and chat["messages"]
            == [{"role": "system", "content": prompt}, *body["input"]]
            and prod["request"] == vr.digest(chat)
            and expert["request"] == vr.digest(body)
            and prod["receipt"] == vr.sha(tree / "author/raw" / name)
            and any(
                vr.sha(p) == expert["receipt"]
                for p in (fixed.OUT / "original/raw" / code).glob("*.json")
            ),
            code,
        )
        packets.append((code, body["input"][0], prod, expert))
    require(
        packets
        and all(
            json.loads(m["content"])["historical_record"]["historical_submission"][
                "question"
            ]
            == question
            for _, m, _, _ in packets
        ),
        sid,
    )

    def render(index):
        cards = [p[index]["skills"] for p in packets]
        require(all(len(c) == 1 for c in cards), sid)
        return "\n\n".join(
            c["title"] + "\n" + c["text"] for group in cards for c in group
        )

    return render(2), render(3), [p[0] for p in packets]


def register():
    tree = full.LOCAL.parent
    base = tree / "qwen30b_step_verifier"
    catalog = base / "aligned_old99/final_revision_balanced/catalog.json"
    bundle = base / "corrected/pipeline/tree_bundle.json"
    require(
        vr.sha(catalog)
        == "76ab53f2b97831d267dae24a3fdf3287d33f57ff900f7e1bc74a5dd607dbaf2b"
        and vr.sha(bundle)
        == "bb15a0709d4ff96cc625a35bc4c8c48a40018cb7a4f8574f0742dd08f3c7276c",
        "Tree drift",
    )
    provenance = vr.read(bundle)["provenance"]
    leaves = [
        l for d in vr.read(catalog)["domains"] for u in d["topics"] for l in u["rules"]
    ]
    build = {
        q["id"]: q
        for q in vr.read(fixed.ROOT / "corrected/source_screen/split.json")["build"]
    }
    excluded = vr.read(
        fixed.BLIND / "gold_principle_trial/source_isolation_exclusions.json"
    )
    archive = fixed.BLIND / "single_pass_expert_rag"
    panel, judge, review = [], [], {}
    for i, prefix in enumerate(PANEL, 1):
        (sid,) = [k for k in build if k.startswith(prefix)]
        require(
            sid not in excluded
            and (
                not panel
                or not t.FamilyScreen([build[q["id"]] for q in panel]).matches(
                    build[sid]
                )
            ),
            sid,
        )
        name = sid + ".json"
        src = archive / "historical_inputs" / name
        body = (
            vr.read(src)
            if src.exists()
            else vr.read(rag.LOCAL / "authors.json")[sid]["request"]
        )
        payload = json.loads(body["input"][0]["content"])
        q = payload["question"]
        require(
            payload["sample_id"] == sid
            and build[sid]["question"] == q
            and vr.digest(body["instructions"]) == rag.PROMPT,
            sid,
        )
        row = {"index": i, "id": sid, "messages": t.solver_messages(payload)}
        judge.append({"index": i, "question": q, "reference": payload[REFERENCE]})
        row["skill120b"], row["skillexpert"], jobs = skills(sid, q, tree)
        orig = [
            l
            for l in leaves
            if {p["sample_id"] for p in provenance[l["rule_id"]]} == {sid}
        ]
        row["rule120b"] = rules(orig)
        if prefix not in EXTRA:
            path = (
                full.LOCAL
                if prefix == "1c197d"
                else tree / "solver_tree_prompt_20261208/expansion"
            )
            row["treeexpert"] = expert_rules(path, sid, q)
        if (rag.LOCAL / "experiences" / name).exists():
            audits = rag.reviews(sid)
            for arm in rag.ARMS:
                row[arm] = notes(audits[arm])
            receipt = vr.sha(rag.LOCAL / "experiences" / name)
        else:
            binding = vr.read(archive / "historical_request_keys.json")[sid]
            require(binding["key"] == vr.digest(body), sid)
            receipt = binding["receipt"]
            if prefix == "1413d7":
                rec = vr.read(
                    archive / "author_api/backup" / binding["key"] / "response.json"
                )
                response = rec.get("response", rec)
                require(
                    vr.digest(response)
                    == vr.read(archive / "author_reviews" / name)["first_response"],
                    sid,
                )
                audit = rag.normalize(response, body)
            else:
                rec = vr.read(archive / "archived_source_reviews.json")[sid]
                original = vr.read(fixed.BLIND / "expert_rag_paired/sources" / name)
                require(
                    rec["first_request"] == binding["key"]
                    and rec["origin"]["trace"] == original["traces"]
                    and rag.visible(rec["review"])
                    == rag.visible(original["expert_audit"]),
                    sid,
                )
                audit = rag.visible(rec["review"])
            row["ragexpert"] = notes(audit)
        review[sid] = {
            "jobs": jobs,
            "leaves": [v["rule_id"] for v in orig],
            "receipt": receipt,
            "request": vr.digest(body),
        }
        panel.append(row)
    old.save(LOCAL / "judge.json", judge)
    old.save(
        LOCAL / "registration.json",
        {
            "rows": panel,
            "review": review,
            "judge": vr.sha(LOCAL / "judge.json"),
            "rubric": vr.sha(Path("experiments/solver_transfer/original_rubric.md")),
            "seeds": list(t.SEEDS),
        },
    )
    print(vr.sha(LOCAL / "registration.json"))


def fill_rag(reg):
    construction = (
        full.author.HISTORICAL
        / "english_blind_verifier/full_reference_units/construction"
    )
    for row in reg["rows"]:
        sid = row["id"]
        binding = reg["review"][sid]
        exp = construction / "experiences" / (sid + ".json")
        require(vr.sha(exp) == binding["receipt"], sid)
        (proof,) = vr.read(exp)["evidence"]
        path = construction / proof["file"]
        item = vr.read(path)
        req = item["request"]
        system, user = req["messages"]
        body = {
            "model": full.author.MODEL,
            "instructions": system["content"],
            "input": [user],
            "reasoning": {"effort": "medium"},
            "tools": [],
            "max_output_tokens": 16384,
            "store": False,
            "stream": True,
        }
        require(
            vr.sha(path) == proof["sha256"]
            and vr.digest(body) == binding["request"]
            and req["model"].endswith("/gpt-oss-120b")
            and item["response"]["model"] == req["model"]
            and req["max_tokens"] == 16384
            and req["reasoning_effort"] == "medium",
            sid,
        )
        audit = rag.visible(
            t.sources.parse_json(item["response"]["choices"][0]["message"]["content"])[
                "semantic_audit"
            ]
        )
        require(
            audit == rag.visible(vr.read(exp)["value"]["semantic_audit"])
            and row.setdefault("rag120b", notes(audit)) == notes(audit),
            sid,
        )


def plan_for(reg, root):
    for row in reg["rows"]:
        if "treeexpert" not in row:
            row["treeexpert"] = expert_rules(
                root, row["id"], row["messages"][1]["content"]
            )
    order = [q["index"] for q in sorted(reg["rows"], key=lambda q: -len(json.dumps(q)))]
    plan = dict(
        rows=reg["rows"],
        shards={str(i): order[i::3] for i in range(3)},
        registration=vr.sha(root / "registration.json"),
        **{k: reg[k] for k in ("seeds", "judge", "rubric")},
    )
    require(
        len(old.jobs(plan, ARMS)) == 189 and len(set(order)) == 9, "Incomplete panel"
    )
    return plan


def score(plan, root):
    require(
        vr.sha(root / "registration.json") == plan["registration"],
        "Registration changed",
    )
    answers = rag.first.replay(root, plan, ARMS)
    require(len(answers) == 189, "Incomplete replay")
    values = {
        arm: [
            [answers[f"{i}-{seed}-{arm}"] for seed in plan["seeds"]]
            for i in range(1, 10)
        ]
        for arm in ARMS
    }
    stats = {arm: t.paired(values["pure"], values[arm]) for arm in ARMS[1:]}
    prev = 0
    for j, (p, arm) in enumerate(
        sorted((v["exact_two_sided_p"], k) for k, v in stats.items())
    ):
        prev = max(prev, min(1, (len(stats) - j) * p))
        stats[arm]["holm_p"] = prev
    counts = {k: list(map(sum, v)) for k, v in values.items()}
    old.save(
        root / "result.json",
        {
            "plan": vr.sha(root / "plan.json"),
            "grades": vr.sha(root / "grades.json"),
            "counts": counts,
            "correct": {k: sum(v) for k, v in counts.items()},
            "total": 27,
            "vs_pure": stats,
        },
    )


def main():
    if sys.argv[1:] == ["register"]:
        register()
        return
    stage, key, attempt, mode, gpu = sys.argv[1:]
    with patch.object(rag, "LOCAL", LOCAL), patch.object(rag, "ROOT", ROOT):
        rag.configure_node()
        root = rag.ROOT
    s.check_host()
    path = root / ("registration.json" if stage == "author" else "plan.json")
    require(mode in ("run", "confirm") and vr.sha(path) == key, "Wrong input")
    sig = vr.digest(
        [
            stage,
            key,
            gpu,
            vr.sha(Path(__file__)),
            vr.sha(root / "grades.json") if stage == "score" else None,
        ]
    )
    dest = root / stage

    def action(folder):
        data = vr.read(path)
        if stage == "author":
            require(
                root == ROOT and [q["id"][:6] for q in data["rows"]] == PANEL,
                "Unexpected sources",
            )
            fill_rag(data)
            full.freeze(root, EXTRA)
            jobs = vr.read(root / "freeze.json")["jobs"]
            require(
                set(jobs) == {q["id"] for q in data["rows"] if "treeexpert" not in q},
                "Author scope",
            )
            for row in data["rows"]:
                if row["id"] in jobs:
                    payload = json.loads(
                        jobs[row["id"]]["request"]["input"][0]["content"]
                    )
                    require(
                        payload["question"] == row["messages"][1]["content"], row["id"]
                    )
            full.write(folder)
            old.save(root / "plan.json", plan_for(data, root))
        elif stage == "score":
            score(data, root)
        else:
            with (
                patch.multiple(t, OUT=root, ARMS=ARMS),
                patch.object(s, "jobs", old.jobs),
            ):
                if stage == "collect":
                    t.collect(data)
                else:
                    require(
                        stage in {"shard" + k for k in data["shards"]},
                        "Unexpected stage",
                    )
                    t.solve(folder, dest, data, int(stage[-1]), int(gpu))

    s.detached(
        dest, int(attempt), sig, action, mode == "confirm", check_host=s.check_host
    )


if __name__ == "__main__":
    main()
