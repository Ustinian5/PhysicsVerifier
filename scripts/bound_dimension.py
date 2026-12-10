"""Matched calls: two scopes x two notes, each with the same complete focus panel."""
import json
from collections import defaultdict
from pathlib import Path

PROMPT = Path("experiments/dimension_execution/bound.txt")
SCOPES = {
    "select": "Choose the slots you consider relevant for a dimensional audit. Omit unselected slots.",
    "all": "Account for every focus slot exactly once, using SKIP only for slots with no dimensional claim.",
}


def build(jobs):
    out = {}
    for key, msgs in jobs.items():
        if not key.startswith("block-"):
            continue
        d = json.loads(msgs[1]["content"])
        passages = dict(d["student_passages"])
        d["focus"] = {f"S{j:02d}":dict(id=i, text=passages[i])
                      for j,i in enumerate(d.pop("assigned_ids"),1)}
        for scope, instruction in SCOPES.items():
            out[key.replace("block",scope,1)] = [
                dict(role="system",content=PROMPT.read_text().format(scope=instruction)),
                dict(role="user",content=json.dumps(d,ensure_ascii=False))]
    return out


def rows(msgs, data):
    focus = json.loads(msgs[1]["content"])["focus"]
    choice = data["choices"][0]
    lines = defaultdict(list)
    if choice["finish_reason"]=="stop":
        for line in (choice["message"]["content"] or "").splitlines():
            parts = [s.strip() for s in line.split("\t")]
            if parts[0] in focus:
                lines[parts[0]].append(parts)
    valid = {}
    for slot, records in lines.items():
        if len(records)!=1 or len(records[0])!=4:
            continue
        _,v,t,e = records[0]
        if v in ("BAD","OK","UNCLEAR","SKIP") and e and t and (t!="-" or v=="SKIP"):
            valid[focus[slot]["id"]] = dict(verdict=v,task=t,evidence=e)
    return valid
