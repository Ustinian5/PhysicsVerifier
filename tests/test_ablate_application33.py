"""Preserve the exact location and report the change from adding rules."""
import json

import pytest

from scripts import ablate_application33 as run, audit_rule_ablation33 as audit


def request():
    obj = dict(question="What is the speed?", prediction="v=3. v=3.", context="SI")
    obj[run.direct.FIELD] = [dict(id=str(i), title="Historical", text="Reference") for i in range(3)]
    obj["Designated step"] = dict(rule="2", quote="v=3.", occurrence=2)
    return obj


def test_keeps_location_and_full_system_prompt():
    obj = request()
    app = run.experiment.app
    source = app.prior._messages(app.PROMPT, obj)
    clean = run.remove_rules(source)
    assert source == app.prior._messages(app.PROMPT, obj)
    assert clean[0] == source[0] and len(clean) == 2
    assert json.loads(clean[1]["content"]) == {
        "question": obj["question"], "prediction": obj["prediction"], "context": "SI",
        "Designated step": {"quote": "v=3.", "occurrence": 2}}
    with pytest.raises(ValueError):
        run.remove_rules(app.prior._messages("Earlier instruction", obj))


@pytest.mark.parametrize("change", [dict(rule="missing"), dict(occurrence=3), dict(procedure="Give a hint."),
                                    dict(quote="v=9."), dict(root="E1")])
def test_rejects_different_or_unbound_guidance(change):
    obj = request()
    obj["Designated step"].update(change)
    app = run.experiment.app
    with pytest.raises(ValueError):
        run.remove_rules(app.prior._messages(app.PROMPT, obj))


def test_designated_and_other_hits_are_paired_by_paper():
    inputs = dict(rows=[dict(id="a"), dict(id="b")], targets=["E1", "E1"])

    def detail(sid, hit):
        matches = [dict(root_id=sid+"/"+hit)] if hit else []
        return dict(id=sid, matches=matches, hits=len(matches), gt=2, failed=False,
                    published=1, locatable=1, unclear=0, unlocatable=0, unresolved_overlap=[])

    details = dict(N=[detail("a", "E2"), detail("b", None)],
                   L=[detail("a", "E1"), detail("b", "E1")])
    guides = [dict(id="a", root="E1"), dict(id="b", root="E1")]
    panel = run.direct.score_panel(dict(zip(run.direct.ARMS, details.values(), strict=True)), range(2))
    panel.update(formal_metrics_released=True, scores={"N": {"hits": 1}, "L": {"hits": 2}},
                 target_hits=run.parent.target_hits(details, guides))
    summary = audit.summarize(panel, inputs)
    assert summary["all_published"]["delta_f1_pp"] == pytest.approx(100/3)
    assert summary["designated"] == dict(hits={"N": 0, "L": 2}, gained=2, lost=0)
    assert summary["other"] == dict(hits={"N": 1, "L": 0}, gained=0, lost=1)
    assert audit.summarize(dict(formal_metrics_released=False), inputs) is None
