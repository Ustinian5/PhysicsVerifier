"""Bind reviewed, original Astra principles to the fixed questions without rewriting them."""
from collections import Counter
from pathlib import Path
from scripts import prepare_fixed33_solver as fixed
from scripts.author_fixed33_skills import LOCAL, EXPECTED

vr, require = fixed.vr, fixed.require
save = fixed.trial.sources.previous.immutable

# Source ordinal and zero-based card index in the hash-locked release. Notes stay offline.
MATCHES = {
    1: ("", "缺", "热噪声需要能量均分或对噪声谱积分。周期快变量平均不能代替热平均。"),
    2: ("36.0", "辅", "对环上一点取切向加速度 rβ，仅用于惯性电动势的运动学输入。"),
    3: ("29.3", "直", "由球底向下的力臂算摩擦力矩，保留滑移，不把接触速度置零。"),
    4: ("12.0", "辅", "叶片离地水平反冲后用匀速叶片系的位移与飞行时间关系。最小总功还要计入叶片，不能套最小发射速度的垂直条件。"),
    5: ("24.2", "辅", "从最低点沿上行方向取有符号弹簧坐标，重力作恒定反向力。仅适用于保持接触的非零反弹段，离开弹簧后另算。"),
    6: ("4.2 15.1", "直", "纯滚动约束确定自转，平移和转动共同决定有效质量及周期。"),
    7: ("20.1", "直", "在斜面局部法向和切向分解支持力，临界不滑动由摩擦锥边界给出。"),
    8: ("27.0", "辅", "只在光纤局部瞬时共动系变换相邻传播事件，不能把整圈视为单一惯性系。"),
    9: ("8.3", "辅", "长螺线管准静态近似下取跨越绕组的安培回路，按方向数穿过的匝电流。另须计算磁链和转矩。"),
    10: ("", "缺", "逸出粒子携能与箱内平均能量不同。封闭气体规则遗漏跨孔能量流。"),
    11: ("24.0 20.1", "直", "板匀速带动时弹力由静摩擦平衡，达到上限才切换滑动摩擦。"),
    12: ("4.0 46.0", "直", "球心相距 R+r，在脱离前一瞬用相对径向加速度，保留半球反冲。"),
    13: ("", "缺", "已给出场强与电压关系，现有轴向应变能规则无法补足电极几何和压电耦合。"),
    14: ("10.3", "直", "每次等质量弹性正碰，碰撞时间极短，先确定速度交换再追踪磁场圆弧。"),
    15: ("24.2", "辅", "卸去末块后，沿各半程取正向并投影重力、摩擦力，分段求转向点。停住需另查静摩擦。"),
    16: ("46.0", "直", "以凹槽球心为移动端点，约束相对速度和相对加速度，最低点单独列竖向受力。"),
    17: ("", "缺", "需要修正有效势驻点和二根条件。牛顿圆轨道或其他势能的判别式不能直接套用。"),
    18: ("6.3", "辅", "两端相对矢量在赤道共转，半径取高度差。求速度须用一阶导数，卡中加速度不能直接作答。"),
    19: ("8.3", "直", "分别以各导线为中心作回路，计入实际包围的电流，再有向叠加。"),
    20: ("29.1", "辅", "均匀球壳归一化可确定体电荷密度，过中面的电量还须取薄层截面，不能用球面电荷。"),
    21: ("27.1", "直", "测平行运动边的相邻球间距时必须取观测系同时事件，才能求线密度。"),
    22: ("20.1 20.2", "直", "墙面光滑，地面反力受摩擦锥约束，同时列杆的力矩平衡。"),
    23: ("27.2 10.1", "直", "分离后同刻求相对距离极值，碰撞时以一维弹性恢复条件更新速度。"),
    24: ("35.1", "辅", "只在远场单极近似下联系瞄准距离与近心距离，进入三体区后不能沿用中心力假设。"),
    25: ("2.0", "直", "用近日点距离远小于半长轴的活力公式极限，题干未给周期。"),
    26: ("42.0 41.3", "直", "用偏心距求法向分量，切向无相对滑动约束作用于接触点，保留自转。"),
    27: ("56.0", "直", "由恒定固有加速度的快度同时联系坐标时与固有时。"),
    28: ("12.0", "直", "对定点无阻力抛射优化发射速率，质量固定时也最小化动能。"),
    29: ("20.1 20.2", "直", "分别对两球列力和力矩平衡，各接触点使用相应的摩擦上限。"),
    30: ("46.0", "辅", "刚杆限制两端相对加速度，质心的运动仍要分别求两端洛伦兹力。"),
    31: ("7.0 7.3", "直", "泄漏前下腔缓慢绝热压缩，隔板与台阶支持力刚归零时用压差平衡重量。"),
    32: ("46.0", "直", "绳绷紧时用相对位置的一阶和二阶约束计算张力及相对运动。"),
    33: ("48.0", "辅", "在每一瞬沿共线轴对各电荷作有向库仑力求和，不能把两侧运动电荷当永久固定源。"),
}


def main():
    root = fixed.BLIND / "gold_principle_trial"
    paths = sorted((root / "authors").glob("*/cards.json"))
    data = [vr.read(p) for p in paths]
    require(vr.digest([p.parent.name for p in paths]) == "4b510c0b244ad58f390357a63f1f80bfba1608501bf7547fee198042d51971d5"
            and vr.digest([x["cards"] for x in data]) == "58ffd1b5f12752f1e2a7386759cf8acd29d6d091b3c48e7c61dd6fab3677fda8",
            "Gold release changed")
    excluded = vr.read(root / "source_isolation_exclusions.json")
    build = {r["id"]: r for r in vr.read(fixed.ROOT / "corrected/source_screen/split.json")["build"]}
    draft = vr.read(fixed.OUT / "draft.json")
    audit = vr.read(fixed.OUT / "audit.json")
    require([r["index"] for r in draft["rows"]] == list(MATCHES) == list(range(1, 34)), "Panel changed")
    require(vr.digest([dict(id=a["original_id"], question=r["messages"][1]["content"])
                       for a, r in zip(audit["rows"], draft["rows"], strict=True)]) == fixed.QUESTIONS
            and vr.digest([a["skills"] for a in audit["rows"]]) == fixed.DELIVERIES, "Panel drift")
    guard = fixed.trial.FamilyScreen([dict(id=r["id"], question=r["messages"][1]["content"])
                                      for r in draft["rows"]])
    bank = vr.read(Path("experiments/skill_transfer/operation_inputs.json"))
    replacements = vr.read(LOCAL / "authors.json")
    require(set(replacements) == EXPECTED, "Missing requests")
    for code, job in replacements.items():
        key = job["original"]
        del bank[key]
        path = LOCAL / "cards" / (code + ".json")
        if path.exists():
            receipt = vr.read(path)
            require(receipt["request"] == vr.digest(job["response"]) and any(
                vr.sha(p) == receipt["receipt"] for p in (LOCAL / "raw" / code).glob("*.json")
            ), "Missing original response")
            if len(receipt["skills"]) == 1:
                bank[key] = receipt["skills"][0]
    mapping, rules, skills = [], [], []
    for row, a in zip(draft["rows"], audit["rows"], strict=True):
        n = row["index"]
        refs, grade, reason = MATCHES[n]
        materials, origins = [], []
        for ref in refs.split():
            i, k = map(int, ref.split("."))
            source = data[i]["source"]
            require(source == paths[i].parent.name and source in build and source not in excluded
                    and not guard.matches(build[source]), "Ineligible source " + ref)
            c = data[i]["cards"][k]
            materials.append(c["conditions"] + "\n" + c["check"])
            origins.append(dict(source=source, card=k, sha256=vr.digest(c)))
        require(bool(materials) == (grade != "缺"), "Incorrect match type")
        base = {k: row[k] for k in ("index", "id", "messages")}
        if materials:
            rules.append(dict(base, ruleexpert="\n\n".join(materials)))
        missing = [k for k in a["skills"] if k not in bank]
        if not missing:
            skills.append(dict(base, skillexpert="\n\n".join(
                bank[k]["title"] + "\n" + bank[k]["text"] for k in a["skills"])))
        mapping.append(dict(index=n, grade=grade, reason=reason, sources=origins, pending=missing))
    save(LOCAL / "rule_candidates.json", dict(rows=rules, seeds=draft["seeds"]))
    # Regenerate readiness as new receipts arrive. No incomplete skill set may go to the solver.
    vr.atomic(LOCAL / "review.json", mapping)
    if len(skills) == 33:
        save(LOCAL / "skill_candidates.json", dict(rows=skills, seeds=draft["seeds"]))
    print(Counter(m["grade"] for m in mapping), "complete skill papers", len(skills))


if __name__ == "__main__":
    main()
