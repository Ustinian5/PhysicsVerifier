"""Detached node14 paired first-answer trial using only local Qwen weights."""

import fcntl
import os
import random
import secrets
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx

from scripts import run_node14_final_pilot as host
from scripts.timed_retrieval_runtime import detached, require, vr

OUT = host.HOT / "results/solver_transfer_1207"
MODEL = "Qwen3-30B-A3B-Instruct-2507"
WEIGHTS = Path("/slow_share2/huhengyuan/models") / MODEL
PORT = 18839
URL = f"http://127.0.0.1:{PORT}"
PLAN = "62275451f8a28b56e6c841add42bb31c938e11073c80d0a5b91332a42a38c669"
if os.environ.get("SOLVER_TRIAL", "pilot") == "hard":
    OUT = host.HOT / "results/solver_transfer_1207_hard"
    PLAN = "d8d0214cd6940c5f72bf6ae3a31e61393818eea492e1cc840a6fbdb4ed0872ce"
elif os.environ.get("SOLVER_TRIAL", "pilot") != "pilot":
    raise ValueError("Unknown trial")
ARMS = ("pure", "experience", "expert")


def check_host():
    require(
        socket.gethostname().split(".")[0] == "node14"
        and Path.cwd() == host.ROOT
        and Path(sys.prefix) == host.ENV,
        "Wrong node, root or environment",
    )


@contextmanager
def service(folder, gpu_indices=range(4, 8)):
    host.PORT = PORT
    host.set_environment()
    with ExitStack() as stack:
        choice = None
        for gpu in gpu_indices:
            snap = host.resources()
            choice = host.idle_card(
                dict(snap, gpus=[g for g in snap["gpus"] if int(g[0]) == gpu])
            )
            if choice:
                break
        require(choice and snap["disk_free_bytes"] > 10**10, "No idle GPU or space")
        for name in (f"library_gpu_{gpu}.lock", f"organization_service_{PORT}.lock"):
            fh = stack.enter_context((host.HOT / "locks" / name).open("a+"))
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", PORT))
        log = stack.enter_context((folder / "service.log").open("ab"))
        command = [
            sys.executable,
            "-u",
            "-m",
            "vllm.entrypoints.openai.api_server",
            "--model",
            str(WEIGHTS),
            "--served-model-name",
            MODEL,
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--tensor-parallel-size",
            "1",
            "--max-model-len",
            "32768",
            "--max-num-seqs",
            "12",
            "--gpu-memory-utilization",
            "0.92",
            "--dtype",
            "bfloat16",
            "--generation-config",
            "vllm",
            "--enforce-eager",
            "--disable-log-requests",
        ]
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES=str(gpu),
            TOKENIZERS_PARALLELISM="false",
            STEP_OSS_RUN_ROOT=str(folder / "service"),
        )
        snap = host.resources()
        require(
            host.idle_card(
                dict(snap, gpus=[g for g in snap["gpus"] if int(g[0]) == gpu])
            )
            == choice,
            "GPU changed",
        )
        proc = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        record = {
            "pid": proc.pid,
            "start": host.final.base.runtime.process_identity(proc.pid),
            "gpu": gpu,
            "gpu_uuid": choice[1],
            "command": command,
            "unix": time.time(),
        }
        ready = False
        try:
            vr.atomic(folder / "deployment.json", record)
            with httpx.Client(trust_env=False, timeout=3600) as client:
                for _ in range(480):
                    require(proc.poll() is None, "Service startup failed")
                    if host.owned_listener(proc.pid):
                        try:
                            result = client.get(URL + "/v1/models", timeout=5)
                            result.raise_for_status()
                            require(
                                any(
                                    v["id"] == MODEL
                                    and v.get("root") == str(WEIGHTS)
                                    and v.get("max_model_len") == 32768
                                    for v in result.json()["data"]
                                ),
                                "Model mismatch",
                            )
                            ready = True
                            break
                        except httpx.HTTPError:
                            pass
                    time.sleep(5)
                require(ready, "Startup timeout")
                from transformers import AutoTokenizer

                yield (
                    client,
                    AutoTokenizer.from_pretrained(WEIGHTS, local_files_only=True),
                )
        finally:
            host.release(proc, record, folder, ready, URL)


def jobs(plan, arms=ARMS):
    result = {}
    for row in plan["rows"]:
        for seed in plan["seeds"]:
            for arm in arms:
                messages = [dict(m) for m in row["messages"]]
                if arm != "pure":
                    messages[1]["content"] += (
                        "\n\nOptional notes from a past problem. Use only if applicable.\n"
                        + row[arm]
                    )
                key = f"{row['index']}-{seed}-{arm}"
                result[key] = {
                    "model": MODEL,
                    "messages": messages,
                    "seed": seed,
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 20,
                    "max_tokens": 16384,
                    "stream": False,
                    "return_token_ids": True,
                }
    return result


def generate(folder, output=OUT, arms=ARMS, *, continuous=False):
    requests = jobs(vr.read(output / "plan.json"), arms)
    raw = output / "raw"
    raw.mkdir(exist_ok=True)

    def answer(key):
        data = vr.read(raw / (key + ".json"))
        require(data["request"] == requests[key], "Checkpoint mismatch")
        return data["response"]["choices"][0]["message"]["content"]

    pending = [k for k in requests if not (raw / (k + ".json")).exists()]
    random.Random(1207).shuffle(pending)
    if pending:
        with service(folder) as (client, tokenizer):

            def solve(key):
                body = requests[key]
                expected = tokenizer.apply_chat_template(
                    body["messages"], tokenize=True, add_generation_prompt=True
                )
                if hasattr(expected, "keys"):
                    expected = expected["input_ids"]
                require(len(expected) + body["max_tokens"] <= 32768, "Too long")
                path = folder / (key + ".json")
                vr.atomic(path, {"request": body})
                res = client.post(URL + "/v1/chat/completions", json=body)
                if res.is_error:
                    (folder / (key + ".error")).write_text(res.text)
                res.raise_for_status()
                data = res.json()
                vr.atomic(path, {"request": body, "response": data})
                require(
                    data["model"] == MODEL and data["prompt_token_ids"] == expected,
                    "Prompt or model drift",
                )
                require(
                    data["choices"][0]["finish_reason"] in ("stop", "length"),
                    "Unexpected stop",
                )
                path.rename(raw / path.name)
                print(key, time.time(), flush=True)

            with ThreadPoolExecutor(12) as pool:
                def progress():
                    vr.atomic(folder / "progress.json", {
                        "done": len(list(raw.glob("*.json"))), "total": len(requests)
                    })

                if continuous:
                    futures = [pool.submit(solve, key) for key in pending]
                    for future in as_completed(futures):
                        future.result()
                        progress()
                else:
                    for start in range(0, len(pending), 12):
                        list(pool.map(solve, pending[start : start + 12]))
                        progress()
    mapping = output / "mapping.json"
    if not mapping.exists():
        keys = list(requests)
        secrets.SystemRandom().shuffle(keys)
        vr.atomic(mapping, {secrets.token_hex(8): k for k in keys})
    ids = vr.read(mapping)
    require(
        set(ids.values()) == set(requests) and len(ids) == len(requests),
        "Mapping drift",
    )
    vr.atomic(
        output / "blind.json",
        [
            {"id": i, "index": int(k.split("-")[0]), "answer": answer(k)}
            for i, k in ids.items()
        ],
    )


if __name__ == "__main__":
    mode, attempt = sys.argv[1:]
    require(vr.sha(OUT / "plan.json") == PLAN, "Trial input changed")
    detached(
        OUT,
        int(attempt),
        vr.digest([PLAN, vr.sha(Path(__file__))]),
        generate,
        mode == "confirm",
        check_host=check_host,
    )
