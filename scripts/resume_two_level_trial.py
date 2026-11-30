"""Resume a frozen node14 trial after shared GPU contention, with one detached supervisor."""
import argparse
from contextlib import contextmanager
import time
from unittest.mock import patch

from scripts import merge_blind_step_diagnoses as merge
from scripts import run_two_level_blind_trial as trial


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',choices=('step','calibration','replication'))
    args=cli.parse_args()
    trial.node.node()
    step=args.job=='step'
    folder=trial.STEP if step else merge.OUT/args.job
    signature=trial.vr.sha(folder/'plan.json')
    rank=(6,5,4,7) if step else (4,7,5,6)
    runtime=trial.p.final.base.runtime
    with trial.p.final.base.r.run_lock(folder/'resume.lock'):
        runtime.wait_detached(folder,signature)
        accepted=trial.vr.read(folder/'disconnect_acceptance.json')
        if args.job=='replication':
            # The new blinded publication must already be immutable before a reader compares its claims.
            while not (trial.STEP/'replication/results.json').is_file():
                trial.require(not (folder/'STOP').exists() and not (trial.STEP/'STOP').exists(),
                              'Checkpoint extension or duplicate review stopped')
                time.sleep(20)
        def same_supervisor(path,sig):
            trial.require(path==folder and sig==signature and accepted==trial.vr.read(path/'disconnect_acceptance.json')
                          and all(accepted[k]==v for k,v in trial.vr.read(path/'disconnect_ready.json').items())
                          and runtime.process_identity(accepted['pid'])==accepted['process_start'],
                          'Fresh detached acceptance no longer covers this supervisor')
        underlying=trial.runtime
        original_idle=trial.node.host.idle_card
        stationary={}
        def stable(snapshot):
            result=original_idle(snapshot)
            now=time.monotonic()
            for card in snapshot['gpus']:
                if not result or result[1]!=card[1]:
                    stationary.pop(card[1],None)
            if result and now-stationary.setdefault(result[1],now)>=60:
                return result
            return None
        @contextmanager
        def scheduled(path,cards,port):
            with underlying(path,rank,port) as actual:
                yield actual
        def attempt():
            if step:
                trial.run_step()
                return
            with patch.object(trial,'TRIAL_FILES',merge.CODE),patch.object(trial.trial,'OUT',folder), \
                    trial.runtime(folder,rank,18337) as (ctx,open_service):
                if not (folder/'publication.json').is_file():
                    try:
                        merge.generate(args.job,ctx)
                    except trial.wire.MissingResponse:
                        open_service()
                        merge.generate(args.job,ctx)
            merge.score(args.job)
        with patch.object(runtime,'wait_detached',same_supervisor),patch.object(trial,'runtime',scheduled), \
                patch.object(trial.node.host,'idle_card',stable):
            while True:
                before=set(folder.glob('service_run_*'))
                try:
                    attempt()
                    return
                except (ValueError,RuntimeError) as exc:
                    recent=set(folder.glob('service_run_*'))-before
                    if len(recent)!=1:
                        raise
                    just,=recent
                    log=just/'service.log'
                    released=just/'release.json'
                    exhausted=log.is_file() and 'Free memory on device' in log.read_text(errors='replace')
                    if 'before readiness' not in str(exc) or not exhausted or not released.is_file():
                        raise
                    trial.vr.atomic(folder/'resource_retry.json',dict(service=just.name,reason='GPU acquired by another job '
                                    'during startup',release=trial.vr.sha(released),unix=time.time()))
                    stationary.clear()


if __name__=='__main__':
    main()
