"""Resume a frozen node14 trial after shared GPU contention, with one detached supervisor."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from scripts import merge_blind_step_diagnoses as merge
from scripts import run_two_level_blind_trial as trial


class OwnerFinished(Exception):
    pass


def first_two(folder,ctx):
    rows=trial.vr.read(folder/'public.json')
    def one(sid):
        r=rows[sid]
        kept,trace=merge.select(folder,r['problem'],r['pure'],r['additional'],ctx)
        return dict(diagnoses=r['pure']+kept,trace=trace)
    with ThreadPoolExecutor(max_workers=2) as pool:
        data=dict(zip(rows,pool.map(one,rows)))
    trial.write(folder/'second_reader.json',data)


def share_active_generation(job,folder):
    """Dispatch genuine missing requests to this trial's own live final reader during GPU contention."""
    from transformers import AutoTokenizer
    step=job=='step'
    publication=(folder/'replication' if step else folder)/('second_reader.json' if job=='prime' else 'publication.json')
    if publication.exists():
        return
    runs=sorted(trial.FINAL.glob('service_run_*/deployment.json'),key=lambda f:f.stat().st_mtime)
    if not runs:
        return
    proof=runs[-1]
    deployment=trial.vr.read(proof)
    port=deployment['port']
    model=trial.wire.MODEL
    trial.require(deployment['configuration_sha256']==trial.vr.sha(trial.FINAL/'plan.json')
                  and deployment['fixed_date']==trial.node.CHECK_DATE and deployment['model']==model
                  and port==18083,'Different service owner or model')
    url=f'http://127.0.0.1:{port}/v1'
    spare_since={}
    sampled=[0.0]
    moving=[False]
    def spare_ready():
        now=time.monotonic()
        if not step or moving[0] or now-sampled[0]<20:
            return moving[0]
        sampled[0]=now
        snapshot=trial.node.host.resources()
        for gpu in (6,5,4,7):
            if gpu==int(deployment['gpu_index']):
                continue
            subset=dict(snapshot,gpus=[r for r in snapshot['gpus'] if int(r[0])==gpu])
            if trial.node.host.idle_card(subset):
                if now-spare_since.setdefault(gpu,now)>=60:
                    moving[0]=True
            else:
                spare_since.pop(gpu,None)
        return moving[0]
    def available():
        return (not (trial.FINAL/'results.json').is_file() and not (proof.parent/'release.json').is_file()
                and trial.p.final.base.runtime.process_identity(deployment['pid'])==deployment['start']
                and trial.node.host.owned_listener(deployment['pid']) and not spare_ready())
    with patch.object(trial.node.host,'PORT',port),trial.p.final.base.r.run_lock(folder/'active.lock'):
        if not available():
            return
        plan=trial.vr.read(folder/'plan.json')
        code=trial.TRIAL_FILES if step else merge.CODE
        trial.require(plan['code']=={x.name:trial.vr.sha(x) for x in code} and
                      plan['public']==trial.vr.sha(folder/'public.json'),'Different registered borrower')
        if step:
            trial.require(plan['cohorts']==trial.vr.sha(folder/'cohorts.json') and
                          plan['catalog']==trial.vr.sha(folder/'catalog.json'),'Changed step cohort or material')
        with httpx.Client(trust_env=False) as transport:
            reported=transport.get(url+'/models',timeout=10)
            reported.raise_for_status()
            trial.require([r['id'] for r in reported.json()['data']]==[model],'Different live model')
            class Client:
                def post(self,target,**kwargs):
                    if not available():
                        raise OwnerFinished
                    try:
                        return transport.post(target,**kwargs)
                    except httpx.TransportError:
                        if available():
                            raise
                        raise OwnerFinished from None
            ctx=SimpleNamespace(url=url,client=Client(),tokenizer=AutoTokenizer.from_pretrained(
                trial.node.host.HOT/'models/gpt-oss-120b',local_files_only=True))
            def workers(max_workers):
                return ThreadPoolExecutor(max_workers=min(max_workers,2))
            trial.vr.atomic(folder/'shared_service.json',dict(owner=str(proof),sha256=trial.vr.sha(proof),
                            pid=deployment['pid'],url=url,mode='missing generation requests only'))
            trial.vr.atomic(folder/'progress.json',dict(state='inference on shared project service',
                            owner=str(proof),gpu=deployment['gpu_index'],unix=time.time()))
            with patch.object(trial.wire,'DATE',trial.node.CHECK_DATE),patch.object(trial.trial,'OUT',folder), \
                    patch.object(trial.trial,'PLAN',folder/'plan.json'), \
                    patch.object(trial.trial if step else merge,'ThreadPoolExecutor',workers):
                try:
                    if step:
                        trial.trial.generate('replication',ctx)
                    elif job=='prime':
                        first_two(folder,ctx)
                    else:
                        merge.generate(job,ctx)
                except OwnerFinished:
                    pass


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',choices=('step','calibration','replication','prime'))
    cli.add_argument('--share-final',action='store_true')
    args=cli.parse_args()
    trial.node.node()
    step=args.job=='step'
    folder=trial.STEP if step else merge.OUT/('replication' if args.job=='prime' else args.job)
    supervisor=folder/'first_two_worker' if args.job=='prime' else folder
    supervisor.mkdir(parents=True,exist_ok=True)
    signature=trial.vr.sha(folder/'plan.json')
    rank=(6,5,4,7) if step else (4,7,5,6)
    runtime=trial.p.final.base.runtime
    with trial.p.final.base.r.run_lock(supervisor/'resume.lock'):
        runtime.wait_detached(supervisor,signature)
        accepted=trial.vr.read(supervisor/'disconnect_acceptance.json')
        if args.job=='replication':
            # The new blinded publication must already be immutable before a reader compares its claims.
            while not (trial.STEP/'replication/results.json').is_file():
                trial.require(not (folder/'STOP').exists() and not (trial.STEP/'STOP').exists(),
                              'Checkpoint extension or duplicate review stopped')
                time.sleep(20)
        if args.share_final:
            share_active_generation(args.job,folder)
        def same_supervisor(path,sig):
            trial.require(path==folder and sig==signature and accepted==trial.vr.read(supervisor/'disconnect_acceptance.json')
                          and all(accepted[k]==v for k,v in trial.vr.read(supervisor/'disconnect_ready.json').items())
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
                if args.job=='prime':
                    if not (folder/'second_reader.json').is_file():
                        try:
                            first_two(folder,ctx)
                        except trial.wire.MissingResponse:
                            open_service()
                            first_two(folder,ctx)
                    return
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
