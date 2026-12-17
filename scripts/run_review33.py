"""Frozen two-stage local judge experiment. Only prepare/verify-local read the local archive."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from pathlib import Path
import time

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import judge33_review as review, run_claims33 as run

base, require, write = run.base, run.require, run.write
NAME = 'local_judge33_review_20261217'
ROOT = Path('results') / NAME
REFERENCE = 'e3fa48b332739438f848f088a045250cf7b6b04d112e07e614ec5b14473c6370'


def schedule(panel):
    names = list(review.CONDITIONS)
    for i, k in enumerate(sorted(panel['jobs'], key=lambda x: digest([base.SEED, x]))):
        offset = i % len(names)
        for name in names[offset:] + names[:offset]:
            yield k, name


def plan(packet):
    rows, panel, cards, layers, detailed, cache, check_cfg = packet
    require(digest(detailed) == '497fd3b6bb8fb806c230bcc2ddd3e8dfc9969bbda93ad6056d1bde26b88f8b93'
            and all(digest(layers[k]) == v[1] for k,v in review.MATERIALS.items()), 'Different history')
    cfg = base.backend.contract()
    require(digest(cfg) == base.model.direct.JUDGE and check_cfg['serving'] == run.CONFIG
            and check_cfg['instruction'] == review.attribution.PROMPT, 'Different runtime')
    mapping, jobs = review.check_jobs(rows, panel, layers['questions'])
    require(len(jobs) == 1434 and len(cache) == 288 and cache.keys() <= jobs.keys(), 'Wrong panel')
    order = sorted(jobs.keys() - cache.keys(), key=lambda h: digest([base.SEED, h]))
    final_cfg = dict(cfg, instruction=review.PROMPT, protocol='double_review33_v1', max_tokens=8192)
    return dict(packet=digest(packet), mapping=digest(mapping), checks=order, final=final_cfg,
                seed=base.SEED, order=list(map(list, schedule(panel))), references=REFERENCE,
                study=run.read_plan_rules(), primary=['joint','checks'], code={
                    Path(f).name:sha(f) for f in (__file__,review.__file__,run.__file__,base.__file__,
                                                  review.attribution.__file__) })


def prepare():
    print(review.audit())
    rows, panel, cards = base.verify(review.SOURCE)
    layers = review.load_materials(cards)
    _, jobs = review.check_jobs(rows, panel, layers['questions'])
    packet = [rows, panel, cards, layers, read(review.SOURCE/'values.json')['detailed'],
              review.cached_checks(jobs), read(review.OLD/'freeze.json')['model']]
    ROOT.mkdir(exist_ok=True)
    write(ROOT/'packet.json',packet)
    write(ROOT/'freeze.json',plan(read(ROOT/'packet.json')))


def verify(out):
    packet = read(out/'packet.json')
    frozen = read(out/'freeze.json')
    require(frozen == plan(packet),'Different judge inputs or code')
    return packet, frozen


def final_jobs(packet, frozen, reports):
    rows,panel,cards,layers,detailed,_,_ = packet
    mapping, jobs = review.check_jobs(rows,panel,layers['questions'])
    require(reports.keys() == jobs.keys(), 'Incomplete attribution')
    output, work = {n:{} for n in review.CONDITIONS}, {}
    for key,name in frozen['order']:
        spec = panel['jobs'][key]
        row = rows[spec['i']-1]
        sid = row['id']
        msg = base.messages(row,spec,cards[sid])
        prior = review.draft(detailed[key])
        decisions = {r:reports[h] for r,h in mapping[key].items()}
        terminal = review.terminal(msg,sid,layers,prior,decisions,name)
        h = digest([sid,terminal])
        output[name][key] = h
        work.setdefault(h,(key,name,row,terminal,h,partial(base.lines.validate,row)))
    require(len(work) <= 1467 and all(len(g)==297 for g in output.values()), 'Different design')
    return output, list(work.values())


def service(folder, on13, stop, signature, parallel):
    server = run.server
    snap = server.host.resources()
    if not on13:
        snap['gpus'] = [g for g in snap['gpus'] if int(g[0]) in (4,5,6,7)]
    device = server.host.idle_card(snap)
    require(device is not None,'No eligible idle card')
    gpu = int(device[0])
    if parallel:
        return run.start(folder,on13,gpu,stop,signature)
    if not on13:
        return server.host.HOT/'models/gpt-oss-120b', server.service(folder,gpu,stop,signature)
    node = run.runner.node
    model, script, cfg, proof = node.launcher()
    return model, server.serve_verified_card(folder,gpu,stop,signature,model=cfg['model'],
                date=cfg['fixed_harmony_date'],script=script,project=run.runner.base.cohort.PROJECT,
                locks=node.RUNS,cache=node.HOT/'physicsverifier_cache/oss120b_corrected',extra_env={},proof=proof)


def phase(out,folder,on13,sig,stage,jobs,cfg):
    import httpx
    parallel = stage == 'checks'
    log = folder/stage
    log.mkdir()
    todo = [j for j in jobs if not (out/'judgments'/j[4]/'result.json').exists()]
    done = len(jobs)-len(todo)
    def update():
        atomic(out/'progress.json',dict(stage=stage,completed=done,total=len(jobs),unix=time.time()))
        if done % 25 == 0 or done in (1,len(jobs)):
            print(stage,done,len(jobs),flush=True)
    update()
    if todo:
        path,ctx = service(log,on13,out/'STOP',sig,parallel)
        tok = run.Tokenizer(path)
        with ctx as endpoint, httpx.Client(trust_env=False) as client, ThreadPoolExecutor(
                max_workers=run.WORKERS if parallel else 1) as pool:
            pending = [pool.submit(run.request,out,t,cfg,endpoint,client,tok) for t in todo]
            try:
                for future in as_completed(pending):
                    future.result()
                    done += 1
                    update()
            finally:
                for f in pending:
                    f.cancel()
        release = read(log/'release.json')
        require(not release['owned_gpu_pids'] and not release['session_workers'], 'GPU release incomplete')
    return {t[4]:run.request(out,t,cfg) for t in jobs}


def execute(out,folder,on13,sig,packet,frozen):
    rows,panel,_,layers,_,cache,check_cfg = packet
    _, jobs = review.check_jobs(rows,panel,layers['questions'])
    checks = [(h,'check',None,jobs[h],h,review.attribution.validate) for h in frozen['checks']]
    replies = phase(out,folder,on13,sig,'checks',checks,check_cfg)
    reports = dict(cache)
    reports.update({h:v if 'attribution' in v else None for h,v in replies.items()})
    write(out/'reports.json',reports)
    mapping, finals = final_jobs(packet,frozen,reports)
    write(out/'final_schedule.json',dict(reports=digest(reports),mapping=mapping,order=[j[4] for j in finals]))
    results = phase(out,folder,on13,sig,'final',finals,frozen['final'])
    answers = {n:{k:results[h] for k,h in m.items()} for n,m in mapping.items()}
    write(out/'answers.json',answers)
    write(out/'sealed.json',dict(freeze=sig,answers=digest(answers),schedule=sha(out/'final_schedule.json'),
                                 reports=digest(reports),null_checks=sum(v is None for v in reports.values())))
    write(folder/'replay.json',read(out/'sealed.json'))


def score(out,folder,packet):
    from scripts import score_review33
    sealed = read(out/'sealed.json')
    answers = read(out/'answers.json')
    require(sha(out/'freeze.json') == sealed['freeze'] and digest(answers) == sealed['answers']
            and sha(out/'final_schedule.json') == sealed['schedule']
            and digest(read(out/'reports.json')) == sealed['reports'], 'Changed terminal decisions')
    refs = read(out/'references.json')
    require(digest(refs) == REFERENCE, 'Different reference')
    result = score_review33.score(packet[0],packet[1],answers,packet[4],refs)
    write(out/'comparison.json',result)
    write(folder/'replay.json',dict(sealed=sealed,score=sha(out/'comparison.json'),code=sha(score_review33.__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['prepare','verify-local','verify','run','confirm','score','confirm-score'])
    p.add_argument('--attempt',type=int,default=1)
    args = p.parse_args()
    if args.action in ('prepare','verify-local'):
        if args.action == 'prepare':
            prepare()
        packet,frozen = verify(ROOT)
        mapping, jobs = review.check_jobs(packet[0],packet[1],packet[3]['questions'])
        _, finals = final_jobs(packet,frozen,{h:dict(ground='offline shape check',attribution='missing') for h in jobs})
        require(len(finals) == 1467,'Unexpected duplicate')
        print(sha(ROOT/'freeze.json'), len(frozen['checks']),len(finals))
        return
    parent,on13,guard = run.model.host()
    out = parent.parent/NAME
    packet,frozen = verify(out)
    sig = sha(out/'freeze.json')
    if args.action == 'verify':
        if on13:
            run.concurrency(run.runner.node.launcher()[1])
        else:
            host = run.server.host
            run.concurrency(host.service_script(read(host.OUT/'plan.json')['configuration'])[0])
        print(sig)
    elif args.action in ('score','confirm-score'):
        from scripts import score_review33
        key = digest([sig,sha(out/'sealed.json'),REFERENCE,sha(score_review33.__file__)])
        run.runner.detached(out/'scoring',args.attempt,key,lambda f:score(out,f,packet),
                            args.action=='confirm-score', check_host=guard)
    else:
        run.runner.detached(out,args.attempt,sig,lambda f:execute(out,f,on13,sig,packet,frozen),
                            args.action=='confirm',check_host=guard)


if __name__ == '__main__':
    main()
