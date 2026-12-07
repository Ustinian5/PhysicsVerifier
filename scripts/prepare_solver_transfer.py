"""Reconstruct the ten paired solver inputs from frozen local artifacts."""

import json
from hashlib import sha256
from pathlib import Path

from rule_framework.organization_followup import FamilyScreen
from scripts.rebuild_qwen30b_corpus import solver_messages


def main():
    R = Path("results/qwen30b_step_verifier")
    B = R / "english_blind_verifier"
    A = B / "skill_transfer_study_20261205"
    C = R / "corrected/source_screen"

    def j(p):
        return json.loads(p.read_text())

    refs = {
        x["id"]: x["variants"] for x in j(C / "references_private.json")["references"]
    }
    fam = {
        m: c["id"]
        for c in j(C / "family_components.json")["components"]
        for m in c["members"]
    }
    split = j(C / "split.json")
    pool = split["reserve"]
    div = j(Path("experiments/skill_independent/partition.json"))["groups"]
    used = set().union(*[set(d) for d in div.values()]) | {
        fam[x["id"]] for x in split["build"]
    }
    leaves = [
        r
        for d in j(R / "aligned_old99/final_revision_balanced/catalog.json")["domains"]
        for t in d["topics"]
        for r in t["rules"]
    ]
    previous = (
        j(R / "aligned_old99/evaluation/inputs.json")
        + j(R / "aligned_old99/final_revision_balanced/pilot_inputs.json")
        + j(R / "hipho_overlap_audit.json")["question_references"]
    )
    screen = FamilyScreen(previous)
    used.update(
        x["component"] for x in j(A / "confirmation_pool_screen.json")["survivors"]
    )

    def candidates():
        seen = set(used)
        for i, x in enumerate(pool):
            sid = x["id"]
            q = x["question"]
            if (
                fam[sid] in seen
                or len(refs[sid]) != 1
                or screen.matches(x)
                or len(q) > 2400
            ):
                continue
            seen.add(fam[sid])
            yield i

    banks = j(B / "expert_skill_trial/banks.json")
    cards = {
        k: [s for p in sorted((A / d / "cards").glob("*.json")) for s in j(p)["skills"]]
        for k, d in zip(
            "hmsa",
            [
                "independent-history1",
                "independent-marking1",
                "source-supplements",
                "additional-sources",
            ],
        )
    }
    cards["e"] = [v["expert"]["skills"][0] for v in banks.values()]
    # Index in the original reserve -> catalog leaf, historical expert card, transferable relation.
    matches = {
        589: (156, "s1", "水平动量守恒，未保证动能守恒"),
        596: (681, "e13", "绝热连通后按总内能求终态"),
        597: (54, "h0", "半径内引力提供向心力"),
        604: (54, "e16", "圆轨道速度与引力势能"),
        629: (857, "a2", "相似几何下由速度量纲约束重力缩放"),
        636: (56, "h0", "箱子刚滑动时摆球的径向合力"),
        637: (147, "s6", "用相对速度的法向反转求反弹"),
        652: (14, "h8", "气体体积和活塞位移，弹簧力与压差"),
        688: (147, "h10", "斜碰法向速度交换与切向保留"),
        699: (649, "e13", "隔热系统总内能守恒和热平衡"),
    }
    dest = Path("results/solver_transfer_1207")
    dest.mkdir(exist_ok=True)
    assert len(leaves) == 895 and set(matches) <= set(candidates())
    review = {
        v["heldout"] for v in j(B / "build_scope_audit.json")["lexical_review_pairs"]
    }
    rows = []
    for i, (index, key, reason) in matches.items():
        x = pool[i]
        assert "reserve:" + x["id"] not in review
        r = leaves[index]
        s = cards[key[0]][int(key[1:])]
        rows.append(
            {
                "index": i,
                "id": x["id"],
                "family": fam[x["id"]],
                "messages": solver_messages(x),
                "experience": "\n".join(
                    r[k] for k in ("title", "trigger", "check_logic")
                ),
                "expert": s["title"] + "\n" + s["text"],
                "leaf": r["rule_id"],
                "card": key,
                "relation": reason,
                "reference": refs[x["id"]][0]["value"],
            }
        )
    plan = {
        "seeds": [120701, 120702, 120703],
        "rows": rows,
        "candidates": list(candidates()),
        "scoring": "Final answer, all requested parts, equivalent expressions or within 1% rounding, missing or contradictory finals fail. Blind to condition. No best-of.",
    }
    data = json.dumps(plan, ensure_ascii=False, indent=2).encode()
    print(sha256(data).hexdigest())
    target = dest / "plan.json"
    if target.exists() and target.read_bytes() != data:
        raise ValueError("Frozen plan changed")
    if not target.exists():
        target.write_bytes(data)


if __name__ == "__main__":
    main()
