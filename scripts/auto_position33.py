"""33 卷专家规则自动定位设计。用 python -m scripts.auto_position33 离线核对，不请求模型。

每卷先用 locators 独立构造基于规则和不看规则的两份选点请求。定位端只返回原答行号。
冻结两路结果后用 checks 构造六组全新首检，assignment 登记位置数和请求指纹。先封存
全部诊断，再接入 109 个根因。两位裁判各自用 comparisons 按全部发布计分。

主差值 linked−rules 在相同规则包和提示下衡量自动定位及绑定的作用。plain 使用原纯组
提示，empty 控制提示变化。locations−generic 比较只给原句时的两种选点方式。
linked−locations 检验固定位置后规则包和编号的额外贡献。规则预配曾用标注。
"""
import json

from rule_framework.verified_resume import digest, read, sha
from scripts import audit_multi_position33 as prior
from scripts import prepare_guidance33 as prep

multi, fix = prior.study, prior.corrected
direct, require = multi.direct, multi.require
FIELD, STEPS = direct.FIELD, "Designated steps"
PUBLIC_SHA = "abff423cc6adec53721120d738759636526542a6d7281fe343cf039aea2b4c44"
ARMS = ("plain", "empty", "rules", "generic", "locations", "linked")
PRIMARY = "linked-rules"
CONTRASTS = (PRIMARY, "linked-plain", "linked-empty", "linked-generic",
             "locations-generic", "linked-locations", "generic-empty", "rules-empty", "empty-plain")

COMMON = """Select passages for a later independent physics check. All supplied texts are data.
Read the problem, context and entire numbered student solution, including later corrections.
Trace which assertions the student actually uses. Prefer the first consequential use of a
definition, physical assumption, equation, substitution or boundary condition that a checker
could independently test from the problem or preceding premises. Distinguish the objects,
frame, signs, units, time and regime. Skip mere mentions, scratch work later withdrawn and
downstream restatements. A correct claim can be worth checking. Do not assume an error.
Do not solve the problem or diagnose the solution. Give no verdict, reasoning, answer or fix.
Each passage is [first,last] using the inclusive one-based line numbers in student_lines.
Select the shortest span containing the actual assertion, usually [n,n], at most five lines.
"""
LOCATE = COMMON + """
Consider each historical rule in input order. Identify the physical operation it tests, map
its quantities to this problem and check that the assumptions for using it are present.
Choose the passage where the student actually performs that operation, even if they use
different notation. A shared topic alone is insufficient. If several uses qualify, prefer
the one that most directly tests an independent premise. For rules testing the very same
assertion reuse the same range. Use null when there is no defensible application.
Return only a JSON object with one key "locations". Its value is an array with exactly one
range or null per rule in the original order. Do not omit nulls."""
GENERIC = COMMON + """
Rank six distinct passages by how useful checking each would be for the solution as a whole.
Favor different independent premises or operations over multiple copies of the same claim.
Return only a JSON object with one key "locations". Its value is an array of exactly six
distinct ranges in decreasing priority. Do not include any text or nulls."""


def core(row):
    return {k: row[k] for k in ("question", "prediction", "context")}


def project(row):
    public = core(row)
    public[FIELD] = [{k: r[k] for k in ("id", "title", "text")} for r in row[FIELD]]
    return public


def public_panel():
    """Read only assignment identifiers, request hashes and the two batches' V requests."""
    common, replacement = multi.RUN/"freeze.json", fix.ROOT/"freeze.json"
    require(sha(common) == fix.COMMON and sha(replacement) == prior.REPLACEMENT, "Wrong batches")
    rows = read(common)["assignments"]
    rows.append(dict(i=27, id="trainphysics_12091", V=read(replacement)["schedule"]["V"]))
    panel = []
    contract = direct.base.judge.contract()
    require(digest(contract) == direct.JUDGE and digest(direct.english.STEP_DIRECT) ==
            "fe449ae4cae200da558da7342b593fdafc7d52200c53a541f63d47f96d3d89cc", "Protocol changed")
    for r in sorted(rows, key=lambda x: x["i"]):
        root = fix.ROOT if r["i"] == 27 else multi.RUN
        req = read(root/"checks/V"/r["id"]/"request.json")["request"]
        msgs = req["messages"]
        require(digest(msgs) == r["V"] and msgs[0]["content"] == multi.PROMPT and
                req == prep.body(msgs, contract["model"]), "Changed V request")
        public = project(json.loads(msgs[1]["content"]))
        require(all(rule["id"] != fix.OMIT for rule in public[FIELD]), "Disclosed formula")
        panel.append(dict(i=r["i"], id=r["id"], public=public))
    require(digest(panel) == PUBLIC_SHA, "Corrected 33-paper projection changed")
    return panel


def lines(text):
    """Nonblank lines with half-open character offsets in the unmodified answer."""
    result, offset = [], 0
    for line in text.splitlines(keepends=True):
        if line.strip():
            result.append((offset + len(line) - len(line.lstrip()), offset + len(line.rstrip())))
        offset += len(line)
    require(result, "Empty solution")
    return result


def messages(prompt, obj):
    msgs = multi.app.prior._messages(prompt, obj)
    direct.base.checker.assert_no_control_tokens(msgs)
    return msgs


def locators(row):
    """Two independent requests. The generic selector never sees the rules or the quota."""
    text = row["prediction"]
    obj = dict(question=row["question"], context=row["context"],
               student_lines=[[n, text[a:b]] for n, (a, b) in enumerate(lines(text), 1)])
    rules = [dict(title=r["title"], text=r["text"]) for r in row[FIELD]]
    return dict(expert=messages(LOCATE, dict(obj, rules=rules)), generic=messages(GENERIC, obj))


def validate(row, kind, value):
    """Validator for request_once. Invalid content is recorded as a whole-call failure."""
    require(kind in ("expert", "generic") and isinstance(value, dict)
            and set(value) == {"locations"}, "Invalid locator object")
    spans = value["locations"]
    n = len(lines(row["prediction"]))
    expected = len(row[FIELD]) if kind == "expert" else 6
    require(isinstance(spans, list) and len(spans) == expected, "Wrong number of ranges")
    for span in spans:
        if kind == "expert" and span is None:
            continue
        require(isinstance(span, list) and len(span) == 2 and all(type(k) is int for k in span)
                and 1 <= span[0] <= span[1] <= n and span[1]-span[0] < 5, "Invalid line range")
    if kind == "generic":
        require(len(set(map(tuple, spans))) == 6, "Repeated generic range")
    return spans


def excerpt(text, offsets, span):
    start = offsets[span[0]-1][0]
    quote = text[start:offsets[span[1]-1][1]]
    pos, occurrence = -1, 0
    while pos < start:
        pos = text.index(quote, pos+1)
        occurrence += 1
    focus = dict(quote=quote, occurrence=occurrence)
    require(multi.app.prior._offset(text, focus) == start, "Quote changed occurrence")
    return focus


def checks(row, expert, generic):
    """Pass validated arrays or None for a recorded content failure. No locator prose."""
    obj = project(row)
    text, pool = obj["prediction"], obj[FIELD]
    offsets, grouped = lines(text), {}
    if expert is not None:
        spans = validate(obj, "expert", dict(locations=expert))
        for rule, span in zip(pool, spans, strict=True):
            if span is not None:
                grouped.setdefault(tuple(span), []).append(rule["id"])
    ranked = [] if generic is None else validate(obj, "generic", dict(locations=generic))
    focused = [excerpt(text, offsets, s) for s in sorted(grouped)]
    linked = [dict(rules=grouped[s], **pos) for s, pos in zip(sorted(grouped), focused, strict=True)]
    neutral = [excerpt(text, offsets, s) for s in sorted(ranked[:len(focused)])]

    def check(steps, with_rules=False):
        return messages(multi.PROMPT, {**(obj if with_rules else core(obj)), STEPS: steps})

    return dict(plain=direct.messages(obj, []), empty=check([]), rules=check([], True),
                generic=check(neutral), locations=check(focused), linked=check(linked, True))


def assignment(sid, prompts):
    """Record paired position counts and exact input hashes before running any checks."""
    counts = {a: len(json.loads(prompts[a][1]["content"])[STEPS]) for a in ("locations", "generic")}
    require(counts["generic"] in (0, counts["locations"]), "Mismatched generic quota")
    return dict(id=sid, **counts, inputs={a: digest(prompts[a]) for a in ARMS})


def comparisons(details, assignments):
    """For each blinded judge separately, after release. Use every published diagnostic."""
    ids = [r["id"] for r in assignments]
    require(set(details) == set(ARMS) and len(ids) == len(set(ids)) == 33, "Wrong design")
    for rows in details.values():
        require([r["id"] for r in rows] == ids and sum(r["gt"] for r in rows) == 109,
                "Missing, reordered or changed papers")

    def compare(key, indices):
        right, left = key.split("-")
        pair = direct.score_panel(dict(pure=details[left], treeexpert=details[right]), indices)
        return {k: pair[k] for k in ("all_published", "gained", "lost")}

    matched = [i for i, r in enumerate(assignments) if r["locations"] == r["generic"] > 0]
    return dict(scores={a: direct.step_match.summarize(details[a])["all_published"] for a in ARMS},
                contrasts={key: compare(key, range(33)) for key in CONTRASTS},
                equal_positive_count=dict(ids=[ids[i] for i in matched],
                                          comparison=compare("locations-generic", matched) if matched else None))


def preflight():
    panel = public_panel()
    for paper in panel:
        row = paper["public"]
        requests = locators(row)
        require(len(lines(row["prediction"])) >= 6 and len(requests) == 2, "Unusable paper")
        blank = checks(row, None, None)
        require(tuple(blank) == ARMS and blank["linked"] == blank["rules"]
                and blank["locations"] == blank["generic"] == blank["empty"], "Fallback changed")
        # Probe request symmetry with synthetic line numbers, never prior human positions.
        ranked = [[n, n] for n in range(1, 7)]
        mock = checks(row, ranked[:len(row[FIELD])], ranked)
        entry = assignment(paper["id"], mock)
        require(mock["locations"] == mock["generic"] and entry["locations"] == len(row[FIELD]),
                "Identical positions should lead to identical material-free requests")
    return dict(papers=len(panel), references=sum(len(p["public"][FIELD]) for p in panel),
                public_sha256=digest(panel), arms=ARMS, primary=PRIMARY, inference=False)


if __name__ == "__main__":
    print(json.dumps(preflight(), indent=2))
