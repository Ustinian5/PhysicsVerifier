"""Reconstruct paired solver inputs from frozen local artifacts."""

import argparse
import json
from hashlib import sha256
from pathlib import Path

from rule_framework.organization_followup import FamilyScreen
from scripts.rebuild_qwen30b_corpus import solver_messages


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hard", action="store_true")
    hard = parser.parse_args().hard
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
    if hard:
        matches = {
            36: (
                382,
                "a7",
                "原答质量阈值错。以重力平衡位移为中心算最大伸长，再以支持力归零判离地。",
            ),
            46: (
                33,
                "s6",
                "原答周期分支和碰撞高度错。地面反弹后分段令位置相等，等质量正碰相对法速反向。",
            ),
            95: (
                103,
                "s5",
                "原答误判接触速度方向随时间转动。向下取接触半径，平动和转动对滑速的变化同向。",
            ),
            132: (
                142,
                "e5",
                "原答为零。水平反冲计入功，按相对叶片落点和抛体飞行时间求极小。",
            ),
            136: (
                275,
                "e12",
                "原答默认等质量。双星相对向心加速度决定共同角速度，飞船位置要相对质心。",
            ),
            144: (
                94,
                "e7",
                "原答反弹高度无分支。最低点先检查静摩擦能否平衡，再分段按路程扣除摩擦功。",
            ),
            192: (
                56,
                "h0",
                "原答把失张力等同于到顶。钉子在悬点正下方，按缩短后摆长列径向方程令张力为零。",
            ),
            203: (
                56,
                "h0",
                "原答把筒半径当质心轨道半径。径向合力对应质心路径，须减去倾斜的水平投影。",
            ),
            213: (
                684,
                "e13",
                "原答气体直接取球的温变。左气绝热压缩，球和两侧气体同时计入总能量。",
            ),
            224: (
                198,
                "e20",
                "原答有效质量偏小。按轴心连簧，纯滚动接触速度为零，计入转动惯量。",
            ),
            238: (
                406,
                "h8",
                "原答套用定压热容。两侧弹簧各压缩气柱长度的一半，平衡给压强随体积线性变化。",
            ),
            1006: (
                155,
                "m10",
                "原答漏掉重块后继碰撞。逐次对静止轻块用动量和动能守恒，重块余速按比例递减。",
            ),
            1008: (
                56,
                "e18",
                "原答忽略分离条件。两球心距固定到失接触，法向相对加速度与分离瞬间重力投影对应。",
            ),
            1044: (
                508,
                "e1",
                "原答均速为零。电荷符号决定圆弧弯向，按再次接触时的弦位移计平均速度。",
            ),
            1060: (
                169,
                "e20",
                "原答忽略切向冲量。碰后两接触点切速相等，需要同时计算各自自转。",
            ),
            1074: (
                94,
                "e15",
                "原答只考虑对称构型。各接触点独立满足静摩擦不等式，极限由最先饱和的接触决定。",
            ),
            1099: (
                674,
                "h8",
                "原答误令上室随活塞膨胀。漏气前隔板受托保持固定，达到压差支撑隔板重量才离座。",
            ),
        }
        old = j(R / "aligned_old99/evaluation/inputs.json")
        answers = j(R / "step_exam_reference/source_answers.json")["answers"]
        labels = {
            v["id"]: v["judgment"]["verdict"]
            for path in (C.parent / "final_labels/labels").glob("*.json")
            if (v := j(path)).get("judgment")
        }
        first = j(Path("results/solver_transfer_1207/plan.json"))
        banned = (
            set(div["replica1"])
            | set(div["replica2"])
            | {fam[x["id"]] for x in split["build"]}
            | {x["family"] for x in first["rows"]}
        )
        guard = FamilyScreen(
            j(R / "hipho_overlap_audit.json")["question_references"]
            + [
                {"id": x["id"], "question": x["messages"][1]["content"]}
                for x in first["rows"]
            ]
        )
        eligible = [
            i
            for i, x in enumerate(pool)
            if fam[x["id"]] not in banned
            and labels.get(x["id"]) == "incorrect"
            and len(refs[x["id"]]) == 1
            and not guard.matches(x)
        ]
        assert all(i in eligible or i >= 1000 for i in matches)
        pool = dict(enumerate(pool))
        for i in matches:
            if i < 1000:
                continue
            x = old[i - 1000]
            ans = answers[x["id"]]
            assert (
                not x["context"] and not guard.matches(x) and ans["all_parts_present"]
            )
            pool[i] = {"question": x["question"], "id": ans["source_id"]}
            assert fam.get(ans["source_id"]) not in banned
            fam[ans["source_id"]] = fam.get(ans["source_id"], ans["source_id"])
            refs[ans["source_id"]] = [{"value": ans["label"]}]
        assert len({fam[pool[i]["id"]] for i in matches}) == len(matches)
        # The original reference delegates part two to its solution. Freeze the equivalent rebound cases.
        refs[pool[144]["id"]][0]["value"][1] = (
            "X = maximum compression, b=mg/k. Rise from lowest position: 0 for X<=1.5b, 2X-3b for 1.5b<X<=3b, X^2/(3b) otherwise. Equivalent coordinate origins accepted."
        )
    dest = Path(
        "results/solver_transfer_1207_hard" if hard else "results/solver_transfer_1207"
    )
    dest.mkdir(exist_ok=True)
    assert len(leaves) == 895 and (hard or set(matches) <= set(candidates()))
    review = {
        v["heldout"] for v in j(B / "build_scope_audit.json")["lexical_review_pairs"]
    }
    rows = []
    for i, (index, key, reason) in matches.items():
        x = pool[i]
        assert (hard and i in (36, 95)) or "reserve:" + x["id"] not in review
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
        "candidates": eligible + [1000 + i for i in range(len(old))]
        if hard
        else list(candidates()),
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
