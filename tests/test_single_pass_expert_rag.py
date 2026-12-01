import json
from types import SimpleNamespace

from scripts import run_single_pass_expert_rag as trial


def test_only_history_is_added_to_a_direct_check():
    row = dict(id="target", question="What is the acceleration?", context="", prediction="It vanishes.",
               reference="private official solution", roots=["private target error"])
    history = dict(question="What is the force?", original_student_solution="It vanishes.",
                   historical_review={"summary": "Check the forces on this body."})
    pure = trial.messages(row)
    rag = trial.messages(row, history)
    assert [m["role"] for m in rag] == ["system", "user"]
    assert pure[0] == rag[0]
    visible = json.loads(rag[1]["content"])
    assert visible.pop("historical_case_from_a_different_problem") == history
    assert visible == json.loads(pure[1]["content"]) == {k: row[k] for k in ("question", "prediction", "context")}


def test_generation_preserves_the_absolute_deadline_for_both_new_requests(tmp_path, monkeypatch):
    row = dict(id="target", question="What is the force?", context="", prediction="It vanishes.")
    banks = {arm: {"historical_review": arm} for arm in ("expert", "production")}
    config = {"model": {"model": "checker"}, "limits": {"request_timeout_seconds": 30}}
    monkeypatch.setattr(trial, "OUT", tmp_path)
    monkeypatch.setattr(trial, "PURE", tmp_path / "frozen_pure")
    trial.freeze(trial.PURE / "plan.json", {"configuration": config})
    trial.freeze(tmp_path / "public.json", {"target": row})
    trial.freeze(tmp_path / "banks.json", {"history": banks})
    trial.freeze(tmp_path / "pairs.json", {"target": {"source": "history"}})
    monkeypatch.setattr(trial, "baseline", lambda *args: ({"diagnostics": []}, {"messages": trial.messages(row)}))

    def request(out, folder, messages, limit, validator, plan, tokenizer, client, *, available):
        with trial.judge.transport.request_deadline(available):
            trial.freeze(folder / "request.json", {"request": {"messages": messages}})
            trial.freeze(folder / "raw.json", {})
        return {"value": [], "status": "complete", "reason": None}

    monkeypatch.setattr(trial.judge.transport, "request_once", request)
    trial.generate({"order": ["target"], "max_tokens": 100}, SimpleNamespace(client=object(), tokenizer=None))
    publication = trial.read(tmp_path / "publication.json")["target"]
    assert set(publication) == {"expert", "production", "pure"}
    assert not publication["expert"]["failed"] and not publication["production"]["failed"]
