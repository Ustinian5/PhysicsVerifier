"""Start one frozen application on an eligible card. Wait out a service-lock handoff."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import time
import traceback
from unittest.mock import patch

import rerun_expert_applications as run


def execute(kind, eligible, port):
    new = run.output(kind)
    if kind == "native":
        first = run.output("application")
        completed = run.read(first / "complete.json")
        run.check(completed["release"] == run.vr.sha(Path(completed["service"]) / "release.json"),
                  "Missing preceding service release")
    runtime = run.application.m.c.r.t.p.final.base.r
    original_lock = runtime.run_lock
    card_locks = {f"library_gpu_{card}.lock": card for card in eligible}

    @contextmanager
    def guarded_lock(path):
        card = card_locks.get(Path(path).name)
        if card is None:
            with original_lock(path):
                yield
            return
        # The port belongs only to this batch. Other services can finish normally.
        # The original guard is nonblocking, so a lock race cannot reserve GPU memory.
        while True:
            run.check(not (new / "STOP").exists(), "STOP requested")
            guard = original_lock(path)
            try:
                guard.__enter__()
            except RuntimeError as error:
                if not isinstance(error.__cause__, BlockingIOError):
                    raise
                run.vr.atomic(new / "progress.json", dict(state="waiting_for_busy_gpu_lock", gpu=card, unix=time.time()))
                time.sleep(15)
            else:
                break
        try:
            yield
        finally:
            guard.__exit__(None, None, None)

    with patch.object(runtime, "run_lock", guarded_lock):
        run.execute(kind, eligible, port)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=run.original)
    parser.add_argument("--gpu", nargs="+", type=int, choices=[4, 5, 6, 7], required=True)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    try:
        execute(args.kind, args.gpu, args.port)
    except Exception as error:
        run.vr.atomic(run.output(args.kind) / f"failure_{time.time_ns()}.json",
                      dict(error=repr(error), traceback=traceback.format_exc()))
        raise
