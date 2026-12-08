"""Match the actual Astra authoring packets, replaying existing controls unchanged."""

import json
import sys
from pathlib import Path

import httpx

from scripts import run_solver_transfer as solver
from scripts.run_qwen30b_step_checks import validate_effective_input
from scripts.score_solver_transfer import paired
from scripts.timed_retrieval_runtime import b, detached, require, vr

HARD = "d8d0214cd6940c5f72bf6ae3a31e61393818eea492e1cc840a6fbdb4ed0872ce"
ROOT = solver.host.HOT / "results"
OLD = ROOT / "solver_transfer_1207_hard"
OUT = ROOT / "solver_matched_1208"
FROZEN = "187e377cce12837b0fe73c7284ff860db02ddef6e65856e77ccaff7534c22089"


def prepare():
    root = Path("results")
    orig = root / OLD.name / "plan.json"
    require(vr.sha(orig) == HARD, "Wrong hard cohort")
    blind = root / "qwen30b_step_verifier/english_blind_verifier"
    trial = blind / "expert_skill_trial"
    bank = vr.read(trial / "banks.json")
    t = trial / "authoring"
    experts = {
        (r["instructions"], vr.digest(json.loads(r["input"][0]["content"]))): r
        for p in (t / "api/primary").glob("*/request.json")
        if (r := vr.read(p))
    }
    paired_bank = {}
    for i, (job, pair) in enumerate(bank.items()):
        prod = vr.read(t / "production" / job / "request.json")["request"]
        sysmsg, user = prod["messages"]
        packet = vr.read(trial / "writer_inputs" / (job + ".json"))
        require(json.loads(user["content"]) == packet, "Packet changed")
        expert = experts[sysmsg["content"], vr.digest(packet)]
        require(
            expert["input"] == [user]
            and expert["reasoning"]["effort"] == prod["reasoning_effort"]
            and expert["max_output_tokens"] == prod["max_tokens"],
            "Mismatched authoring",
        )
        require(
            pair["expert"]["request"] == vr.digest(expert)
            and pair["production"]["request"]
            == vr.sha(t / "production" / job / "request.json"),
            "Broken author link",
        )
        paired_bank["e" + str(i)] = pair
    require(len(paired_bank) == len(experts) == 22, "Incomplete paired release")
    source = {}
    for tag, d in zip(
        "hmsa",
        [
            "independent-history1",
            "independent-marking1",
            "source-supplements",
            "additional-sources",
        ],
    ):
        area = blind / "skill_transfer_study_20261205" / d
        i = 0
        for f in sorted((area / "cards").glob("*.json")):
            data = vr.read(f)
            for card in data["skills"]:
                source[tag + str(i)] = (data, card, area / "requests" / f.name)
                i += 1
    packets = {}
    jobs = {}
    for row in vr.read(orig)["rows"]:
        key = row["card"]
        if key in paired_bank:
            pair = paired_bank[key]
            (expert_card,) = pair["expert"]["skills"]
            (counterpart,) = pair["production"]["skills"]
            jobs[key] = {"existing": counterpart}
        else:
            receipt, expert_card, path = source[key]
            request = vr.read(path)
            require(
                receipt["model"] == request["model"] == "gpt-6.2-astra"
                and receipt["request"] in (vr.digest(request), vr.sha(path)),
                "Source drift",
            )
            body = {
                **prod,
                "messages": [
                    {"role": "system", "content": request["instructions"]},
                    *request["input"],
                ],
                "reasoning_effort": request["reasoning"]["effort"],
                "max_tokens": request["max_output_tokens"],
            }
            label = vr.digest(body)
            packets[label] = body
            jobs[key] = {"packet": label, "error": expert_card["source_error"]}
        require(
            expert_card["title"] + "\n" + expert_card["text"] == row["expert"],
            "Expert card drift",
        )
    dest = root / OUT.name
    dest.mkdir(exist_ok=True)
    vr.atomic(dest / "writers.json", {"jobs": jobs, "packets": packets, "hard": HARD})
    print(vr.sha(dest / "writers.json"), len(packets), len(jobs))


def author(folder):
    from transformers import AutoTokenizer

    raw = OUT / "writer_raw"
    raw.mkdir(exist_ok=True)
    todo = {
        k: v
        for k, v in vr.read(OUT / "writers.json")["packets"].items()
        if not (raw / (k + ".json")).exists()
    }
    if not todo:
        return
    snapshot = solver.host.resources()
    gpu, _ = solver.host.idle_card(
        dict(snapshot, gpus=[g for g in snapshot["gpus"] if int(g[0]) in (4, 5, 6, 7)])
    )
    with (
        b.node.service(folder, int(gpu), OUT / "STOP", FROZEN) as url,
        httpx.Client(trust_env=False, timeout=1200) as client,
    ):
        tokenizer = AutoTokenizer.from_pretrained(
            solver.host.HOT / "models/gpt-oss-120b", local_files_only=True
        )
        for key, body in todo.items():
            path = folder / (key + ".json")
            vr.atomic(path, {"request": body})
            result = client.post(url + "/chat/completions", json=body)
            if result.is_error:
                (folder / (key + ".error")).write_text(result.text)
            result.raise_for_status()
            res = result.json()
            vr.atomic(path, {"request": body, "response": res})
            require(res["model"] == body["model"], "Unexpected model")
            validate_effective_input(res, tokenizer, b.node.CHECK_DATE)
            text = tokenizer.decode(res["prompt_token_ids"], skip_special_tokens=False)
            require(
                all(m["content"] in text for m in body["messages"]), "Incomplete input"
            )
            path.rename(raw / path.name)
            print(key, res["choices"][0]["finish_reason"], flush=True)


def assemble(directory):
    registry = vr.read(directory / "writers.json")
    plan = vr.read(directory.parent / OLD.name / "plan.json")
    matched = []
    missing = []
    for row in plan["rows"]:
        spec = registry["jobs"][row["card"]]
        if "existing" in spec:
            skill = spec["existing"]
        else:
            key = spec["packet"]
            record = vr.read(directory / "writer_raw" / (key + ".json"))
            require(
                record["request"] == registry["packets"][key], "Writer input mismatch"
            )
            response = record["response"]["choices"][0]
            require(response["finish_reason"] == "stop", "Incomplete writer response")
            skills = json.loads(response["message"]["content"])["skills"]
            same = [s for s in skills if s["source_error"] == spec["error"]]
            if len(same) != 1:
                missing.append(row["index"])
                continue
            skill = same[0]
        require(
            all(
                isinstance(skill[k], str) and skill[k].strip()
                for k in ("title", "text")
            ),
            "Empty skill",
        )
        item = {
            k: row[k]
            for k in (
                "index",
                "family",
                "id",
                "messages",
                "reference",
                "card",
                "expert",
            )
        }
        item["skill"] = skill["title"] + "\n" + skill["text"]
        matched.append(item)
    return {
        "seeds": plan["seeds"],
        "scoring": plan["scoring"],
        "rows": matched,
        "unpaired": missing,
        "source": FROZEN,
    }


ARMS = ("pure", "skill", "expert")


def solve(folder):
    plan = assemble(OUT)
    require(
        vr.sha(OUT / "plan.json") == MATCH and vr.read(OUT / "plan.json") == plan,
        "Unfrozen skills",
    )
    (OUT / "raw").mkdir(exist_ok=True)
    for key, request in solver.jobs(plan, ARMS).items():
        if key.endswith("-skill"):
            continue
        src = OLD / "raw" / (key + ".json")
        require(vr.read(src)["request"] == request, "Control drift")
        dest = OUT / "raw" / src.name
        if not dest.exists():
            dest.symlink_to(src)
        require(dest.resolve() == src.resolve(), "Wrong control link")
    solver.generate(folder, OUT, ARMS)


def score(folder):
    from scripts import score_solver_transfer as scoring

    require(
        vr.sha(OUT / "plan.json") == MATCH
        and vr.read(OUT / "plan.json") == assemble(OUT),
        "Plan changed",
    )
    require(
        vr.sha(OLD / "grades.json")
        == "19894c62439cada6479e56834c3b08db75c2f192a45afc9e417c699302695e2f",
        "Old grades changed",
    )
    old_grades = vr.read(OLD / "grades.json")["marks"]
    frozen = {
        k: old_grades[i]["correct"] for i, k in vr.read(OLD / "mapping.json").items()
    }
    grades = vr.read(OUT / "grades.json")["marks"]
    for i, key in vr.read(OUT / "mapping.json").items():
        if key in frozen:
            require(
                grades[i]["correct"] == frozen[key],
                "Blind grade conflicts with original control",
            )
    scoring.score(folder, OUT, ARMS, MATCH)
    result = vr.read(OUT / "result.json")
    by = result["by_arm"]
    result["expert_vs_skill"] = paired(by["skill"], by["expert"])
    result["unpaired"] = vr.read(OUT / "plan.json")["unpaired"]
    vr.atomic(OUT / "result.json", result)


MATCH = "8dbf770d9a4608b9972ab1aa46ec0b20b78c972874192eee2b07861b0d8f4a83"


def main():
    if sys.argv[1:] == ["assemble"]:
        dest = Path("results") / OUT.name
        plan = assemble(dest)
        vr.atomic(dest / "plan.json", plan)
        print(vr.sha(dest / "plan.json"), plan["unpaired"])
        return
    if sys.argv[1:] == ["prepare"]:
        return prepare()
    stage, mode, attempt = sys.argv[1:]
    require(
        vr.sha(OUT / "writers.json") == FROZEN and vr.sha(OLD / "plan.json") == HARD,
        "Input drift",
    )
    signature = vr.digest(
        [
            stage,
            FROZEN,
            MATCH,
            vr.sha(Path(__file__)),
            vr.sha(OUT / "grades.json") if stage == "score" else None,
        ]
    )
    detached(
        OUT,
        int(attempt),
        signature,
        {"author": author, "solve": solve, "score": score}[stage],
        mode == "confirm",
        check_host=solver.check_host,
    )


if __name__ == "__main__":
    main()
