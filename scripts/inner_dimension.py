"""Enumerate operator occurrences without using gold locations or physical answers."""
import json
import re
from pathlib import Path
from collections import defaultdict

PROMPT = Path("experiments/dimension_execution/inner.txt")
OP = re.compile(
    r"\\(?:pm|mp|approx|equiv|sim|leq?|geq?|neq|sin|cos|tan|arcsin|arccos|arctan|"
    r"exp|log|ln|sqrt|sinh|cosh|tanh)\b|[=<>±∓≈≤≥+−-]|\^(?=\s*\{?\s*[A-Za-z\\])"
    r"|\b(?:dimensions?|dimensionless|units?|normalized|normalised)\b|\$\s*:",
    re.I,
)


def slots(text, index):
    result = {}
    for m in OP.finditer(text):
        before = text[:m.start()].rstrip()
        if m[0] in ("-","−","+") and (not before or before[-1] in "$({[^=_"):
            continue
        excerpt = text[max(0,m.start()-21):m.start()]+"⟦"+m[0]+"⟧"+text[m.end():m.end()+21]
        result[f"S{index:02d}C{len(result)+1:02d}"] = excerpt
    if not result:
        result[f"S{index:02d}C01"] = "passage"
    return result


def build(jobs):
    out = {}
    for key,msgs in jobs.items():
        if not key.startswith("block-"):
            continue
        d = json.loads(msgs[1]["content"])
        p = dict(d["student_passages"])
        d["focus"] = {f"S{j:02d}":dict(id=i,text=p[i],slots=slots(p[i],j))
                      for j,i in enumerate(d.pop("assigned_ids"),1)}
        out[key.replace("block","inner",1)] = [
            dict(role="system",content=PROMPT.read_text().strip()),
            dict(role="user",content=json.dumps(d,ensure_ascii=False))]
    return out


def rows(msgs,data):
    focus = json.loads(msgs[1]["content"])["focus"]
    choice = data["choices"][0]
    parsed = defaultdict(list)
    if choice["finish_reason"]=="stop":
        for line in (choice["message"]["content"] or "").splitlines():
            match = re.fullmatch(r"(S\d+C\d+)\s+(BAD|OK|UNCLEAR|SKIP)\s+(.+)",line.strip())
            if match:
                code,v,e = match.groups()
                parsed[code].append(dict(verdict=v,evidence=e))
    return {item["id"]:{code:parsed[code][0] for code in item["slots"] if len(parsed[code])==1}
            for item in focus.values()}


FROZEN = "fd5ad603334ed6f8f5a18a6d5222df9db10f8ab0a1065fe55c887b1d5069faae"
