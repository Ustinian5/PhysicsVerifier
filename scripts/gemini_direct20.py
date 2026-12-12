"""One fresh direct Gemini check per nonempty B1 packet. Run on node14.

Run from the repository root with the node14 knowledge_use_20261212 worker
and matched_materials_20261208 directories on PYTHONPATH, then scripts and
the repository. freeze validates the B1 archive. Issue run ATTEMPT detached
with the project credential on stdin and confirm ATTEMPT on a new connection.
"""
import copy
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rule_framework import verifier_english as english
from rule_framework.current_120b_tree import current_catalog

MODEL = "gemini-3.8-flash"
NAME = "gemini_direct20_20261213"
ARMS = ("flat_skills", "rule_tree")
FIELD = "Reference material"
SERVER = "https://yeysai.com"
BUNDLE = "8b474a57fcc3c3cfba965d07e7637ec15239bca6e0c8fe8ba0f4ae66fc034dc9"
B1_RESULT = "df4ff9ad3c478b81af54011c6ec637cebc360d4e7708ae3718b13193aafed68e"
CATALOG = "7b5b7056cd03ac1e3d7bd8223660cf5242a41386c3ad36d7919b35d744651a98"
PANEL_SHA = "09b020f0026e162704c6bc7aa1bc3f80e9f0077df733e981d3024d2a2432cb38"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def build_direct(pure, check):
    """Copy only the ordered array into the original one-turn question."""
    a, b = pure["messages"], check["messages"]
    for body in (pure, check):
        require(body["model"] == MODEL and body["temperature"] == 0 and
                body["top_p"] == 1 and body["stream"] is False, "Gemini configuration")
    require(pure["max_tokens"] == 16384 and 0 < check["max_tokens"] <= 16384, "Output budget")
    require([m["role"] for m in a] == ["system", "user"] and
            [m["role"] for m in b] == ["system", "user", "assistant", "user"], "Unexpected turns")
    require(a[0]["content"] == english.STEP_DIRECT and b[0]["content"] == english.STEP_CHECK,
            "Different checker prompts")
    target = json.loads(a[1]["content"])
    row, pos = json.JSONDecoder().raw_decode(b[1]["content"])
    require(set(target) == {"question", "prediction", "context"} and row == target, "Different target")
    require(b[1]["content"][pos:].strip() == english.QUERY, "Different PREPARE")
    packet, pos = json.JSONDecoder().raw_decode(b[-1]["content"])
    require(set(packet) == {"stage", FIELD} and packet["stage"] == "CHECK" and
            b[-1]["content"][pos:].strip() == "Check the complete current solution.", "Different CHECK")
    items = packet[FIELD]
    require(len(items) == 6 and all(set(v) == {"id", "title", "text"} for v in items)
            and len({v["id"] for v in items}) == 6, "Incomplete or altered reference packet")
    out = copy.deepcopy(pure)
    extra = json.dumps(items, ensure_ascii=False).replace("<|", "\\u003c|")
    out["messages"][1]["content"] = a[1]["content"].rstrip()[:-1] + ', "Reference material": ' + extra + '}'
    require(json.loads(out["messages"][1]["content"]) == dict(target, **{FIELD: items}), "Serialization")
    return out


def freeze(w):
    c, base, parent = w.c, w.base, w.out
    root = base / NAME
    w.n.verify()
    require(current_catalog().stem == CATALOG and c.read(parent / "B1_receipt.json")["bundle"] == BUNDLE,
            "Unexpected source release")
    ref = parent / "B1"
    receipt = c.read(ref / "readout_receipt.json")
    require(receipt["result.json"] == B1_RESULT and
            all(c.sha(ref / p) == receipt[p] for p in ("result.json", "gemini.json", "api_judging/scored.json")),
            "Source scores changed")
    selection = Path("experiments/manual_retrieval_alignment/selection.json")
    require(c.sha(selection) == PANEL_SHA, "Different 20-question selection")
    ids = [v["id"] for v in c.read(selection)["flat_skills"]["rows"]]
    families, bench = c.read(parent / "families.json"), c.read(parent / "benchmark.json")
    require(ids == c.read(parent / "stage2.json")["manual20"] and
            len({families[x] for x in ids}) == len(ids) == 20 and
            sum(len(bench[x]["gt"]) for x in ids) == 35, "Different cohort")
    source = c.read(parent / "B1_sources.json")
    missing = sorted(set(ids) & set(source["failed"]))
    require(missing == ["cl_163_85244"], "Missing packet list changed")
    raw = {r["key"]: r for r in c.read(ref / "gemini.json")}
    frozen = {(r["sid"], r["arm"]): r for r in w.tasks("B1")}
    delivery = {}
    for arm in ARMS:
        folder = base / ("aligned_step_" + arm + "_1212")
        receipt_arm = c.read(folder / "alignment_result.json")
        require(c.sha(folder / "plan.json") == receipt_arm["plan"] and
                c.sha(folder / "delivery_plan.json") == receipt_arm["delivery"] and
                CATALOG in str(c.read(folder / "plan.json")), "Source manifest")
        delivery[arm] = c.read(folder / "delivery_plan.json")["records"]
    proof = {}

    def previous(sid, arm):
        r = frozen[sid, arm]
        old = w.api / "B1" / r["key"]
        body = c.read(old / "request.json")
        original = source["provenance"][sid + "/" + arm]
        require(c.sha(original["file"]) == original["request"] and
                c.read(original["file"])["request"]["messages"] == body["messages"], "Upstream request")
        require(body == w.body(r, "gemini_flash") and c.sha(old / "raw.json") == raw[r["key"]]["raw"],
                "Gemini B1 receipt")
        response = c.read(old / "raw.json")
        require(response["model"] == MODEL and c.decode(response)["diagnostics"] == raw[r["key"]]["diagnostics"],
                "Different archived model or diagnostics")
        proof[r["key"]] = dict(request=c.sha(old / "request.json"), raw=raw[r["key"]]["raw"])
        return body

    tasks = []
    for i, sid in enumerate(ids):
        pure = previous(sid, "pure")
        require(pure["messages"] == english.direct_messages(bench[sid], english.STEP_DIRECT), "Pure text drift")
        if sid in missing:
            require(all((sid, a) not in frozen for a in ARMS), "Unexpected fallback")
            continue
        for arm in (ARMS if i % 2 == 0 else ARMS[::-1]):
            req = build_direct(pure, previous(sid, arm))
            items = json.loads(req["messages"][1]["content"])[FIELD]
            item_ids = [v["id"] for v in items]
            require(item_ids == delivery[arm]["formal/" + sid]["ids"], "Delivery sequence changed")
            key = arm + "_" + sid
            c.write(root / "checks" / key / "request.json", req)
            tasks.append(dict(key=key, arm=arm, sid=sid, ids=item_ids, request=c.digest(req)))
    require(len(tasks) == 38, "Wrong arm count")
    plan = dict(name=NAME, model=MODEL, node=os.uname().nodename, code=c.sha(__file__),
                parent_plan=c.sha(parent / "plan.json"), parent_result=B1_RESULT, panel=PANEL_SHA,
                bundle=BUNDLE, catalog=CATALOG, ids=ids, fallback=missing, tasks=tasks,
                original=proof, baseline="Frozen B1 Gemini pure. Empty retrieval falls back to that same response.",
                input_change="Add the original six items to the STEP_DIRECT user object. No query history.",
                judge="B1 independent_step_match_120b_lines_v1. Blind to arms, exact canonical reuse.",
                primary="20 families, all published micro F1. Holm over two comparisons against pure.",
                sensitivity="19 delivered, plus paired B1 CHECK on those questions. No outcome-based exclusions.",
                decoding="Parent decoder. Failed content contributes zero diagnoses, no resampling.")
    c.write(root / "pilot.json", plan)
    print(c.sha(root / "pilot.json"), len(tasks), "requests validated", flush=True)


def issue(w, root, plan, attempt, token):
    import httpx

    c = w.c
    require(token and c.sha(__file__) == plan["code"] and c.sha(w.out / "plan.json") == plan["parent_plan"],
            "Missing credential or changed runner")
    state = dict(total=len(plan["tasks"]), pid=os.getpid(), model=MODEL, credential="BACKUP")

    def save(status):
        c.atomic(attempt / "progress.json", dict(state, state=status, unix=time.time()))

    def validate(folder):
        obj = c.read(folder / "raw.json")
        require(obj["model"] == MODEL and obj["choices"] and obj["usage"]["prompt_tokens"] > 0,
                "Unexpected model or completion")
        return c.decode(obj)["status"] == "ok"

    todo, valid = [], 0
    for row in plan["tasks"]:
        folder = root / "checks" / row["key"]
        require(c.digest(c.read(folder / "request.json")) == row["request"], "Request changed")
        if (folder / "raw.json").exists():
            valid += validate(folder)
        else:
            require(not (folder / "sent.json").exists(), "Unresolved submission, no automatic retry")
            todo.append(row)
    state.update(completed=state["total"] - len(todo), valid=valid)
    save("verified")
    with httpx.Client(timeout=1200, trust_env=False, follow_redirects=False) as client:
        auth = {"Authorization": "Bearer " + token}

        def post(row):
            folder = root / "checks" / row["key"]
            body = c.read(folder / "request.json")
            require(c.digest(body) == row["request"] and not (root / "STOP").exists(), "Stopped or changed")
            start = time.time()
            c.write(folder / "sent.json", dict(time=start, request=row["request"]))
            r = client.post(SERVER + "/v1/chat/completions", headers=auth, json=body)
            c.write(folder / "transport.json", dict(http=r.status_code, seconds=time.time() - start))
            require(r.status_code == 200, "Gateway HTTP " + str(r.status_code))
            c.write(folder / "raw.json", r.json())
            return validate(folder)

        with ThreadPoolExecutor(2) as pool:
            for i in range(0, len(todo), 2):
                require(state["completed"] < 10 or state["valid"] >= 8, "Check content failures")
                wave = todo[i:i+2]
                save("checking")
                valid += sum(pool.map(post, wave))
                state.update(completed=state["completed"] + len(wave), valid=valid)
                save("received")
    require(state["completed"] == 38, "Incomplete experiment")
    c.write(root / "generation.json", dict(plan=c.sha(root / "pilot.json"),
            responses={v["key"]: c.sha(root / "checks" / v["key"] / "raw.json") for v in plan["tasks"]}))
    save("complete")


def main(action, attempt_id="1"):
    import worker as w  # node14's frozen knowledge_use_20261212 runtime

    require(not sys.flags.optimize and os.uname().nodename == "node14", "Use node14 without -O")
    os.umask(0o077)
    if action == "freeze":
        return freeze(w)
    c, root = w.c, w.base / NAME
    plan = c.read(root / "pilot.json")
    attempt = root / "api" / str(int(attempt_id))
    signature = c.sha(root / "pilot.json")
    if action == "confirm":
        return c.detached(attempt, signature, True)
    require(action == "run", "Use freeze, run or confirm")
    with c.lock(root / "api.lock"):
        try:
            token = sys.stdin.readline().strip()
            c.detached(attempt, signature)
            issue(w, root, plan, attempt, token)
        except BaseException as exc:
            c.atomic(attempt / "exit.json", dict(code=1, error=type(exc).__name__, unix=time.time()))
            raise
        c.atomic(attempt / "exit.json", dict(code=0, unix=time.time()))


if __name__ == "__main__":
    main(*sys.argv[1:])
