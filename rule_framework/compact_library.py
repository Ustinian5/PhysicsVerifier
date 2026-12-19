"""Publish original checks without exposing authors, source errors or assessment data."""
from collections import Counter

from rule_framework.verified_resume import digest

MODES = ("original", "equivalent", "first", "choice")


def check(condition, message):
    if not condition:
        raise ValueError(message)


def groups(rows):
    """Input order is frozen source order then author order, never blind ID order."""
    by_source, seen = {}, set()
    for row in rows:
        check(isinstance(row["text"], str) and row["text"].strip(), "Empty check")
        check(row["id"] not in seen, "Repeated rule ID")
        seen.add(row["id"])
        by_source.setdefault(row["source"], []).append(row["id"])
    check(all(len(v) <= 2 for v in by_source.values()), "Expected at most two checks per review")
    return by_source


def packet(rows, seed):
    """All orderings and labels depend on identifiers and seed alone."""
    members = groups(rows)
    texts = {r["id"]: r["text"] for r in rows}
    order = sorted(texts, key=lambda r: digest([seed, "rule", r]))
    labels = {r: f"K{i:02}" for i, r in enumerate(order, 1)}
    sources = sorted(members, key=lambda s: digest([seed, "source", s]))
    data = {}
    for i, s in enumerate(sources, 1):
        data[f"G{i:02}"] = {labels[r]: texts[r] for r in sorted(members[s], key=labels.get)}
    return data, {v: k for k, v in labels.items()}


def choices(rows, ballots):
    """Return one majority pick per productive source and unanimous direct equivalences."""
    check(len(ballots) == 3, "Three independent readers required")
    votes, same = Counter(), Counter()
    for seed, review in ballots.items():
        visible, codes = packet(rows, seed)
        check(set(review) == {"choices", "equivalent"} and set(review["choices"]) == set(visible)
              and isinstance(review["equivalent"], list), "Incomplete review")
        for group, decision in review["choices"].items():
            check(isinstance(decision, list) and len(decision) == 2 and decision[0] in visible[group]
                  and isinstance(decision[1], str) and decision[1].strip(), "Invalid source choice")
            votes[codes[decision[0]]] += 1
        seen = set()
        for pair in review["equivalent"]:
            check(isinstance(pair, list) and len(pair) == 3 and isinstance(pair[2], str)
                  and pair[2].strip() and all(k in codes for k in pair[:2]), "Invalid comparison")
            edge = frozenset(codes[k] for k in pair[:2])
            check(len(edge) == 2 and edge not in seen, "Self-pair or repeated equivalence")
            seen.add(edge)
            same[edge] += 1
    return {r for r, count in votes.items() if count >= 2}, {p for p, n in same.items() if n == 3}


def publish(rows, mode="original", ballots=None):
    """Keep checks atomic. The manifest is private. Only the library is a model input."""
    check(mode in MODES, "Unknown retention method")
    members = groups(rows)
    keep = {r["id"] for r in rows}
    same = set()
    if mode == "first":
        keep = {items[0] for items in members.values()}
    if mode in ("choice", "equivalent"):
        chosen, equal = choices(rows, ballots or {})
        if mode == "choice":
            keep = chosen
        else:
            same = equal
    index, retained, trace = {}, {}, []
    for row in rows:
        rid, text = row["id"], row["text"]
        target, action = None, "limit"
        if rid in keep:
            if text in index:
                target, action = index[text], "duplicate"
            else:
                target = next((k for k in retained if frozenset((k, rid)) in same), None)
                if target is None:
                    target, action = rid, "publish"
                    retained[rid] = text
                else:
                    action = "equivalent"
                index[text] = target
        trace.append(dict(rule=rid, source=row["source"], errors=row["errors"],
                          action=action, representative=target))
    labels = {k: "L" + digest(v)[:16] for k, v in retained.items()}
    library = {labels[k]: v for k, v in retained.items()}
    check(len(library) == len(retained), "Ambiguous content ID")
    for item in trace:
        item["published_id"] = labels.get(item["representative"])
    return dict(library=library, manifest=dict(method=mode, input_hash=digest(rows), trace=trace,
                count=len(library), characters=sum(map(len, library.values())), library_hash=digest(library)))
