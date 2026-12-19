"""Plan equal-size extensions from a fixed source order and public question matches only."""
from scripts.mix_sources33 import interleave, check


def extensions(original, families, hits, *, initial=12, count=12):
    """Use candidate codes as keys and stable tie breakers. Inputs already exclude unsafe families.

    A hit is keyed by paper.requirement and has grade 1 (partial) or 2 (strong).
    Neither grades from source reviews nor target outcomes enter the interface.
    """
    check(initial > 0 and count > 0 and count % 2 == 0 and len(original) >= initial+count,
          "Insufficient baseline or unequal quotas")
    check(families.keys() == hits.keys() and set(original) <= families.keys(),
          "All eligible sources must be rated")
    check(all(isinstance(c, str) and c and all(
        key.partition(".")[0] and key.partition(".")[2] and type(value) is int and value in (1,2)
        for key,value in row.items()) for c,row in hits.items()), "Expected sparse public ratings")
    check(len({families[c] for c in original}) == len(original), "Repeated baseline family")
    base = list(original[:initial])
    used = {families[c] for c in base}
    strength = {c:len({k.split(".",1)[0] for k,v in row.items() if v == 2})
                for c,row in hits.items()}
    ranked = []
    for c in sorted(hits, key=lambda c:(-strength[c],c)):
        if families[c] not in used:
            used.add(families[c])
            ranked.append(c)
    check(len(ranked) >= count, "Insufficient distinct source families")
    lists = dict(original=list(original[initial:]), breadth=ranked)
    additions = {k:v[:count] for k,v in lists.items()}
    trace = {}
    for key,order in (("alternate",("original","breadth")),("reverse",("breadth","original"))):
        additions[key], trace[key] = interleave(lists, families, order, count)
    for arm in additions.values():
        check(len({families[c] for c in base+arm}) == initial+count, "Repeated family across stages")
    return dict(base=base, additions=additions, lists=lists, trace=trace, strength=strength)
