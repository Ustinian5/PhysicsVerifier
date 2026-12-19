"""Build the BM25 and complementary rankings from an isolated public-stem export."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import math

from rule_framework.verified_resume import read, sha, digest
from scripts import select_sources33 as pick, mix_sources33 as mix
from scripts.select_sources33 import require, save

ROOT = Path("experiments/source_budget33")
WORK = Path("results/source_budget33_20261219")
LIMITS = (4347626,6091653)
FIXED = 2695209
A = Path("experiments/expert_mix48/selection.json")
AHASH = "eb48ab1d12fa42d78e7ef50a6a4a58e32933086eedea3987a6c2724e52ab4b1a"
FAMILIES = Path("experiments/source_signal48/signals.json")
FHASH = "f81195a33029718964d189138fe5807a5c351be2ec9bb68f380ed537760aa40c"


def export():
    src,tgt = pick.stems()
    mask = pick.screen(src,tgt)
    original = read(pick.RELEASE / "design.json")
    require(mask == read(pick.WORK/"family_mask.json") and digest(mask)==original["mask"]
            and digest(tgt)==original["targets"], "Different screen or target")
    pool = mask["kept"]
    ids = pick.shortlist(pick.rank(src,tgt,pool),pool)
    require(len(ids)==166 and digest(ids)==original["shortlist"] and sha(FAMILIES)==FHASH,
            "Shortlist changed")
    families = read(FAMILIES)["families"]
    require(len(families)==162 and len(set(families.values()))==147 and families.keys()<=ids.keys(),
            "Family drift")
    save(WORK/"public.json",dict(corpus={s:src[s] for s in pool},targets=tgt,order=original["stem_order"],
                                 candidates={c:ids[c] for c in families},families=families,mask=digest(mask)))


def features(data):
    """Sparse per-term values use the same 1870-document IDF and lengths as the old retrieval."""
    docs = {s:Counter(pick.words(stem)) for s,stem in data["corpus"].items()}
    df = Counter(w for d in docs.values() for w in d)
    avg = sum(sum(d.values()) for d in docs.values()) / len(docs)
    idf = {w:math.log(1+(len(docs)-n+.5)/(n+.5)) for w,n in df.items()}
    queries = {t:set(pick.words(x)) for t,x in data["targets"].items()}
    vocab = {w:str(i) for i,w in enumerate(sorted(set.union(*queries.values())))}
    values = {}
    for c,s in data["candidates"].items():
        d = docs[s]
        k = 1.2*(.25+.75*sum(d.values())/avg)
        values[c] = {vocab[w]:idf[w]*d[w]*2.2/(d[w]+k) for w in sorted(d.keys() & vocab.keys())}
    return dict(queries={t:sorted(vocab[w] for w in q) for t,q in queries.items()},
                values=values, families=data["families"], candidates=data["candidates"],
                order=data["order"], public=digest(data), mask=data["mask"])


def lexical(x):
    return {t:{c:round(math.fsum(v.get(w,0) for w in q),8) for c,v in x["values"].items()}
            for t,q in x["queries"].items()}


def near_list(order,family,scores):
    used, ranked = set(), []
    for i in range(len(set(family.values()))):
        t = order[i%len(order)]
        c = min((c for c in family if family[c] not in used),key=lambda c:(-scores[t][c],c))
        ranked.append(c)
        used.add(family[c])
    return ranked


def complement(x,scores,near):
    vals, family, queries = x["values"], x["families"], x["queries"]
    best = Counter()
    for v in vals.values():
        best |= Counter(v)
    z = {t:math.fsum(best[w] for w in q) for t,q in queries.items()}
    # Each source-term has the same BM25 weight for all queries containing that term.
    weight = {w:math.fsum(1/z[t] for t,q in queries.items() if w in q and z[t]) for w in best}
    norm = {c:max((math.fsum(v.get(w,0) for w in q)/z[t] for t,q in queries.items() if z[t]),default=0)
            for c,v in vals.items()}
    high = {c:max(s[c] for s in scores.values()) for c in vals}
    used, ranked, covered, gains = set(), [], Counter(), []
    for _ in near:
        delta = {c:round(math.fsum(max(0,b-covered[w])*weight[w] for w,b in v.items()),8)
                 for c,v in vals.items() if family[c] not in used}
        choice = min(delta,key=lambda c:(-delta[c],-norm[c],-high[c],c))
        if not delta[choice]:
            choice = next(c for c in near if family[c] not in used)
        gains.append(delta[choice])
        ranked.append(choice)
        used.add(family[choice])
        covered |= Counter(vals[choice])
    return ranked,gains


def rank(x, timing=None):
    families,ids = x["families"],x["candidates"]
    require(sorted(ids,key=ids.get)==sorted(ids) and len(set(ids.values()))==len(ids),
            "Tie order differs from source IDs")
    start = perf_counter()
    score = lexical(x)
    near = near_list(x["order"],families,score)
    after_b = perf_counter()
    joint,gains = complement(x,score,near)
    combo,slots = mix.interleave(dict(near=near,joint=joint),families,mix.ORDER,len(near))
    after_c = perf_counter()
    require(sha(A)==AHASH,"Original mixed ranking changed")
    reverse = {s:c for c,s in ids.items()}
    mixed = [reverse[s] for s in read(A)["ids"]]
    if timing is not None:
        timing.update(A=perf_counter()-after_c,B=after_b-start,C=after_c-start)
    return dict(order=dict(A=mixed,B=near,C=combo),joint=joint,gains=gains,slots=slots,
                features=digest(x), reference=AHASH)


def frozen():
    require(sha(ROOT/"protocol.md")==PLAN and sha(ROOT/"selection.json")==LOCK,
            "Enrollment changed")
    x = read(ROOT/"features.json")
    plan = read(ROOT/"selection.json")
    require(plan==dict(rank(x),protocol=PLAN,limits=list(LIMITS),fixed=FIXED), "Ranking drift")
    return plan["order"],x["candidates"]


def prepare():
    x = features(read(WORK/"public.json"))
    save(ROOT/"features.json",x)
    require(sha(ROOT/"protocol.md")==PLAN,"Protocol drift")
    plan = dict(rank(x),protocol=PLAN,limits=list(LIMITS),fixed=FIXED)
    save(ROOT/"selection.json",plan)
    return plan


PLAN = "0dae10c0722d5f321b1f3f6bb7ae0e74d707fa85d7f2d1b22088372b9739f200"
LOCK = "5b8e5cf1031f20e4dc0132be64e11343bdb8dbda2967d74a049e9fea4f52052d"
