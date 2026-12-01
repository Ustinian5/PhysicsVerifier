"""Serve independently replayable historical reviews for the small RAG libraries."""

import argparse
import os
import socket
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from cryptography.fernet import Fernet

from scripts import run_paired_rag_workers as workers

bridge = workers.bridge
NAME = 'expert_rag_small_library'
MASTER = bridge.NODE14.with_name(NAME)
AUTHOR = bridge.NODE13.with_name(NAME)
REQUESTS = bridge.REQUESTS.with_name(NAME)
RESPONSES = bridge.RESPONSES.with_name(NAME)


@contextmanager
def exchange_paths():
    with patch.multiple(workers, LOCAL13=AUTHOR, REQUESTS=REQUESTS, RESPONSES=RESPONSES):
        yield


def prepare_exchange(design, allowlist):
    folder = MASTER / 'author_handoff'
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    bridge.host.final.immutable(folder / 'manifest.json', dict(
        design=design, expert=workers.EXPERT, author_allowlist=allowlist,
        files={path.name: bridge.host.vr.sha(path) for path in
               (Path(__file__), Path(workers.__file__), Path(bridge.__file__))}))
    key = folder / 'transport.key'
    if not key.is_file():
        with key.open('xb') as output:
            os.fchmod(output.fileno(), 0o600)
            output.write(Fernet.generate_key())
    REQUESTS.mkdir(parents=True, exist_ok=True)


def ask_author(exchange, body):
    key = bridge.host.vr.digest(body)
    # Exact requests from the previous authorship study can use the provider's archived response.
    old_area = bridge.NODE14.with_name('expert_rag_paired') / 'node13_handoff'
    old_in = bridge.REQUESTS.with_name('expert_rag_paired') / f'author-{key}.bin'
    old_out = bridge.RESPONSES.with_name('expert_rag_paired') / old_in.name
    if old_in.is_file() and old_out.is_file():
        old = bridge.Exchange(old_area, 1)
        bridge.require(old.get(old_in) == body, 'Prior author request changed')
        return old.get(old_out)
    return workers.ask(exchange, body)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('run', 'confirm'))
    cli.add_argument('--attempt', type=int, required=True)
    args = cli.parse_args()
    bridge.require(socket.gethostname().split('.')[0] == 'node13' and args.attempt > 0,
                   'Run the registered author client on node13')
    exchange = bridge.Exchange(AUTHOR, args.attempt)
    manifest = exchange.manifest
    for path in (Path(__file__), Path(workers.__file__), Path(bridge.__file__)):
        bridge.require(bridge.host.vr.sha(path) == manifest['files'][path.name], 'Author implementation changed')
    work = AUTHOR / f'attempt-{args.attempt}'
    work.mkdir(mode=0o700, parents=True, exist_ok=True)
    if args.action == 'confirm':
        bridge.host.final.confirm(work, exchange.design)
        return
    RESPONSES.mkdir(parents=True, exist_ok=True)
    with bridge.host.final.base.r.run_lock(AUTHOR / 'active.lock'), exchange_paths():
        bridge.host.final.base.runtime.wait_detached(work, exchange.design)
        try:
            workers.author_worker(exchange)
        except Exception as exc:
            exchange.put(exchange.terminal(RESPONSES), dict(state='failed', reason=str(exc)))
            raise
        exchange.put(exchange.terminal(RESPONSES), dict(state='complete'))


if __name__ == '__main__':
    main()
