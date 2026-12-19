"""Replay the original three public matching packets with compact annotations."""
from pathlib import Path

from rule_framework.verified_resume import digest, read, sha
from scripts import select_sources33 as pick, source_signal48 as diag
from scripts.select_sources33 import require, save

ROOT = Path("experiments/compact_match33")
WORK = Path("results/compact_match33_20261219")
BASE = diag.graded.ROOT
PRIOR = "823f52379ffc9de8675c33879d738dbb4f342f96792474d43d8521f9817616b8"
MODEL = "gpt-6.3-astra"
EFFORT = "max"


def prepare():
    design = read(pick.RELEASE / "design.json")
    old = diag.original.old.locked()
    src, tgt = pick.stems()
    needs, targets = pick.PUBLIC/"needs.json", pick.PUBLIC/"targets.json"
    require(read(targets) == tgt and digest(tgt) == design["targets"]
            and read(needs) == old["needs"] and digest(old["needs"]) == design["needs"]
            and sum(map(len,old["needs"].values())) == 93, "Visible inputs changed")
    require(sha(diag.ROOT/"results.json") == PRIOR and diag.report() == read(diag.ROOT/"results.json"),
            "Prior selection or blind review drift")
    packets = {}
    for i in range(3):
        pool = pick.PUBLIC/f"pool{i}.json"
        ids = list(old["candidates"].items())[i::3]
        require(read(pool)=={c:src[s] for c,s in ids}
                and list(read(pool)) == [c for c,_ in ids]
                and read(pick.PUBLIC/f"match{i}.json")=={c:old["ratings"][c] for c,_ in ids},
                "Packet or old grades changed")
        parts = (ROOT/"prompt.md",targets,needs,pool)
        payload = "".join(f"===== {p.name} =====\n{p.read_text()}\n" for p in parts)
        file = WORK/f"packet{i}.txt"
        file.parent.mkdir(parents=True,exist_ok=True)
        if not file.exists():
            with file.open("x",encoding="utf-8") as out:
                out.write(payload)
        require(file.read_text()==payload,"Packet changed")
        packets[str(i)] = dict(ids=[c for c,_ in ids],components={p.name:sha(p) for p in parts},
                               packet=sha(file))
    lock = dict(model=MODEL, effort=EFFORT, protocol=sha(ROOT/"protocol.md"), reference=PRIOR,
                previous=sha(pick.RELEASE/"selection.json"), usage=sha(BASE/"usage.json"), packets=packets)
    save(ROOT/"lock.json",lock)
    return lock


if __name__ == "__main__":
    prepare()
    print(sha(ROOT/"lock.json"))
