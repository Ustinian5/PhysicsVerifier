"""Exact sensitivity to tied source choices in the fixed 12+12 comparison."""
import argparse
import csv
import io
from collections import Counter
from itertools import combinations
from math import comb, lcm
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import source_extend24 as ext
from scripts.select_sources33 import require, save

ROOT = Path("experiments/source_ties24")
OLD = "00ba59bceaca1c00aec320b9bc77276531c224838294e510b1970737be871ce3"
# Each upper nine-set carries the same mass. C158 is consumed by the original list.
UNIT = lcm(comb(8,3),comb(9,3))


def layout(plan, families):
    base = plan["base"]
    strong = plan["lists"]["breadth"]
    top = [c for c in strong if plan["strength"][c] > 2]
    tied = [c for c in strong if plan["strength"][c] == 2]
    original = plan["additions"]["original"]
    fixed = plan["additions"]["alternate"]
    require(len(base) == len(original) == len(fixed) == 12 and len(top) == 3 and len(tied) == 15
            and strong[:18] == top + tied and plan["additions"]["breadth"] == top+tied[:9],
            "Wrong tie block")
    common = original[:6] + top
    require(fixed[::2] == original[:6] and fixed[1::2] == top+tied[:3],
            "Different prior alternation")
    pool = set(base+original+strong[:18])
    require(len(pool) == len({families[c] for c in pool}) == 40 and
            set(original) & set(strong[:18]) == {"C158","C133"} and
            set(common) & set(tied) == {original[0]} == {"C158"} and "C131" in tied,
            "Changed cross-list overlap")
    return dict(base=base,original=original,fixed=fixed,top=top,tied=tied,
                joint_prefix=common,skip=original[0])


def comparison(a,b):
    """Compare effective sources and distinct new errors. Counts have common denominators."""
    x = (a[0] > b[0]) - (a[0] < b[0])
    y = (a[1] > b[1]) - (a[1] < b[1])
    return (x,y)


def table(freq):
    n = sum(freq.values())
    def axis(index):
        return {key:sum(w for pair,w in freq.items() if pair[index] == s)
                for key,s in (("win",1),("tie",0),("loss",-1))}
    return dict(mass=n, effective=axis(0), added=axis(1), both_strict=freq[1,1],
                neither_worse=sum(v for (i,j),v in freq.items() if min(i,j)>=0),
                combinations={f"{i},{j}":v for (i,j),v in sorted(freq.items())})


def distribution(freq):
    n = sum(freq.values())
    m = 0
    for value,num in sorted(freq.items()):
        m += num
        if 2*m >= n:
            median = value
            break
    return dict(minimum=min(freq), maximum=max(freq),median=median,
                mean=sum(k*v for k,v in freq.items())/n,
                counts={str(k):v for k,v in sorted(freq.items())})


def paired_choices(nine, skip):
    """Distinct triples and their multiplicity for a uniformly ordered tie block."""
    available = tuple(c for c in nine if c != skip)
    require(len(nine) == len(set(nine)) == 9, "Nine distinct sources required")
    weight, rem = divmod(UNIT, comb(len(available),3))
    require(not rem,"Nonintegral weights")
    return combinations(available,3), weight
