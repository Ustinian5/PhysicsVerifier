import json
from types import SimpleNamespace

import httpx
import pytest

from scripts import complete_single_pass_reviews as authors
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


def test_backup_uses_only_the_explicit_project_key_and_endpoint(tmp_path):
    settings = tmp_path / "project.env"
    settings.write_text("OPENAI_BASE_URL=https://yeysai.com/v1\nOPENAI_API_KEY=test-primary\nBACKUP=test-backup\n")
    endpoint, client = authors.connection(settings, "backup")
    with client:
        assert endpoint == "https://yeysai.com/v1/responses"
        assert client.headers["Authorization"] == "Bearer test-backup"
    settings.write_text("OPENAI_BASE_URL=https://yeysai.com/v1\nOPENAI_API_KEY=test-primary\n")
    with pytest.raises(ValueError):
        authors.connection(settings, "backup")


def test_physics_review_keeps_original_author_parameters_and_only_source_evidence():
    source = {"sample_id": "historic", "prediction_lines": ["first line"], "question": "What is the period?"}
    original = dict(model="gpt-6.2-astra", reasoning={"effort": "medium"}, max_output_tokens=100,
                    instructions="First review", input=[dict(role="user", content=json.dumps(source))])
    checked = authors.qa_request(original, "draft")
    assert checked["instructions"].startswith(authors.author.QA)
    assert json.loads(checked["input"][0]["content"]) == dict(historical_input=source, historical_first_review="draft")
    assert all(checked[k] == original[k] for k in ("model", "reasoning", "max_output_tokens"))


@pytest.mark.parametrize("retrievable", [True, False])
def test_truncated_stream_retrieves_original_before_any_retry(tmp_path, monkeypatch, retrievable):
    body = {"model": "gpt-6.2-astra", "store": False}
    key = authors.digest(body)
    folder = tmp_path / key
    authors.freeze(folder / "transport.json", dict(request=key, http_status=200, stream_response_id="original",
                                                   stream_events="events", last_stream_event="response.output_text.delta"))
    events = folder / "events"
    events.write_text("partial evidence")
    obj = dict(id="original", model=authors.author.EXPERT, reasoning={"effort": "medium"}, status="completed")
    gets, dispatches = [], []

    def retrieve(request):
        gets.append(str(request.url))
        return httpx.Response(200, json=obj) if retrievable else httpx.Response(404)

    def dispatch(store, retried, client, url):
        dispatches.append(store)
        assert retried == body
        return dict(obj, id="second")

    monkeypatch.setattr(authors.author, "call", dispatch)
    url = "https://yeysai.com/v1/responses"
    with httpx.Client(transport=httpx.MockTransport(retrieve)) as client:
        answer = authors.request(tmp_path, body, client, url)
    assert gets == [url + "/original"]
    assert answer["id"] == ("original" if retrievable else "second")
    assert dispatches == ([] if retrievable else [tmp_path / "retries" / "1"])
    assert events.read_text() == "partial evidence"
