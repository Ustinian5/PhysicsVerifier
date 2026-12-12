"""Expose current native candidates for the original outcome-blind 20-question manual selection."""
import argparse
from pathlib import Path

from scripts import run_aligned_historical_checkers as run

h, vr, require = run.h, run.vr, run.require
SOURCE = h.BASE / "manual_retrieval_pilot_20261130"
OUT = run.materials.OUT / "derivatives/manual20"
FOCUS = (
    "rigid body contact point velocity rolling without slipping angular velocity cross product relative surface",
    "displacement uniform electron cloud sphere restoring electric field Gauss charged sphere polarization",
    "heat balance calorimetry melting ice condensation steam latent heat open system enthalpy inflow",
    "current source sink conducting medium superposition electric potential dipole equatorial axial geometry",
    "superconductor pairing energy gap Zeeman magnetic field spin singlet paramagnetic limit",
    "rotating liquid centrifugal pressure gradient jet Bernoulli head ground inertial frame tangential speed",
    "ideal transformer reflected load resistance turns ratio maximum power matching primary secondary",
    "ladder rod smooth wall static friction floor moment arm torque normal contact equilibrium",
    "elastic head-on collision impulse momentum constant electric force motion interval return collision",
    "viscous shear liquid film overlap wetted area relative velocity sliding plate Newton viscosity",
    "variable mass system mass influx incoming velocity relative momentum flux accretion rocket",
    "atom photon recoil Doppler Lorentz transformation four momentum energy direction emission",
    "orbital speed eccentric orbit perihelion vis viva circular speed astronomical unit",
    "isothermal gas hydrostatic pressure gravitational potential exponential density height barometric formula",
    "length contraction rod simultaneity orientation parallel perpendicular components Lorentz measurement",
    "projectile minimum launch speed reach target height horizontal distance trajectory angle",
    "friction direction relative velocity conveyor moving belt slip contact point reference frame",
    "taut string length constraint relative radial acceleration charged particles finite electric field",
    "resistance between conducting spheres medium current density radial resistor voltage series",
    "collinear charged particles common angular frequency circular orbit centripetal force sum Coulomb",
)


def export(arm):
    old = vr.read(SOURCE / "manual_selection.json")
    public = vr.read(SOURCE / "cohort_public.json")
    require(old["cohort_sha256"] == vr.sha(SOURCE / "cohort_public.json")
            and len(public["sample_ids"]) == len(FOCUS) == 20, "Manual cohort drift")
    file = run.materials.OUT / (run.materials.NAMES[arm] + ".json")
    books = vr.read(file)
    if arm == "rule_tree":
        flat = run.step.base.p.TreeMemory(books).memory
        old_store = run.step.base.p.TreeMemory(vr.read(SOURCE / "catalog.json")).memory
    else:
        flat = run.step.base.p.FlatMemory(books)
        old_store = run.step.base.p.FlatMemory(vr.read(SOURCE / file.name))
    choices = []
    questions = {r["id"]: r for r in public["public_inputs"]}
    for sid, focus in zip(public["sample_ids"], FOCUS, strict=True):
        previous = old["selections"][sid][arm]
        prior = [old_store.docs[k] for k in previous["ids"]]
        orig_ids = {s for d in prior for s in d["source_ids"]}
        pool = [d["id"] for d in flat.docs.values() if any(
                d["id"] == o["id"] or d["title"] == o["title"] for o in prior)
                or orig_ids.intersection(d["source_ids"])]
        pool += [d["id"] for d in flat.search(focus, limit=5)]
        if prior:
            pool += [d["id"] for d in flat.search(" ".join(d["title"] for d in prior), limit=3)]
        choices.append(dict(id=sid, focus=focus, question=questions[sid]["question"],
                public_answer=questions[sid]["prediction"], previous_scope=previous["rationale"],
                candidates=[flat.view(k) for k in dict.fromkeys(pool)]))
    run.save(OUT / (arm + "_candidates.json"), dict(source=vr.sha(file), original_cohort=old["cohort_sha256"],
             rows=choices, old_selection=vr.sha(SOURCE / "manual_selection.json"),
             selector_input="public question and student answer, historical rule scope and current source documents"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=run.ARMS)
    p.add_argument("--after-release",action="store_true")
    p.add_argument("--attempt",type=int,default=1)
    p.add_argument("--confirm",action="store_true")
    args = p.parse_args()
    h.node.node()
    if args.after_release:
        from scripts import queue_aligned_historical_checks as queue
        require(args.arm=="flat_skills","Only the unfinished skill release requires a queue")
        root=OUT/"candidate_export"
        def prepare(_folder):
            queue.wait_for(lambda:(run.materials.OUT/"skills_receipt.json").is_file(),
                           root/"STOP",root/"progress.json","waiting_for_completed_skill_library")
            export(args.arm)
        signature=vr.digest([vr.sha(Path(__file__)),vr.sha(run.materials.OUT/"family.json"),args.arm])
        h.runtime.detached(root,args.attempt,signature,prepare,args.confirm)
    else:
        require(not args.confirm,"Use --after-release for a detached stage")
        export(args.arm)
