"""Two-by-two comparison on the last frozen proposals. No checker calls."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import evidence33_bench as bench, evidence33_policy as policy, score_evidence33 as score
from scripts import run_context33 as old

ROOT, run, require, write = bench.ROOT, old.run, old.require, old.write
BASELINE = '846d124e6d5c333d30f40507c5a0c68fcc42dc617037c4ee6a38c8840154c759'


def prepare():
    rows = old.study(old.ROOT)[0]
    rubric, receipts = bench.build(rows)
    registered = dict(prompts=bench.prompts(), design=sha(bench.DESIGN), source=receipts,
                      rubric=rubric, instruction=sha(ROOT/'instructions.txt'))
    write(ROOT/'supplement.json', registered)
    return study(ROOT, True)


def study(out, preparing=False):
    previous = out.parent / old.NAME
    require(sha(previous/'freeze.json') == BASELINE, 'Parent protocol changed')
    rows, panel, first, _, _, cfg = old.study(previous)
    proposed = {k: sorted(score.stats.targets(v)) for k,v in first.items()}
    supplement = read(out/'supplement.json')
    if preparing:
        require(bench.prompts() == supplement['prompts'], 'Instruction drift')
    rubric = supplement['rubric']
    require(set(rubric) == {row['id'] for row in rows} and
            all(set(rubric[r['id']]) == {t['root_id'] for t in r['roots']} for r in rows),
            'Wrong supplement inventory')
    instructions = {k:supplement['prompts'][k] for k in ('blind','match','veto')}
    cfg = dict(cfg, protocol='fixed33_signed_evidence_v1', instruction=instructions,
               implementation=sha(policy.__file__))
    cfg.pop('calls_per_candidate_per_view')
    idx, reading = policy.primary(rows, panel, proposed, instructions)
    require(len(idx)==234 and sum(map(len,proposed.values()))==288, 'Unexpected proposals')
    plan = dict(name=ROOT.name, primary='locked_near', baseline='prior', seed=run.base.SEED,
        parent=BASELINE, proposals=digest(proposed), inputs=sha(out/'supplement.json'),
        model=cfg, study=run.read_plan_rules(), blind=digest(idx), schedule=[t[4] for t in reading],
        second_stage='deterministic from sealed readings, identical requests share one first response',
        methods=list(policy.VIEWS), max_requests=1674, version=sha(__file__),
        code={m.__name__: sha(m.__file__) for m in (bench, policy, score, old, old.scoring, run,
              run.base, run.transport, run.server, run.runner, run.base.lines, run.policy)})
    if preparing:
        write(out/'freeze.json', plan)
    require(plan==read(out/'freeze.json'), 'Study freeze mismatch')
    return rows, panel, first, proposed, rubric, cfg, idx, reading


def bind(data, blind):
    rows, panel, _, proposed, rubric, cfg, idx, reading = data
    require(set(blind)=={t[4] for t in reading}, 'Missing or extra blind readings')
    pairs, jobs = policy.secondary(rows,panel,proposed,cfg['instruction'],rubric,idx,blind)
    require(len(jobs)+len(reading)<=1674 and not set(blind).intersection(t[4] for t in jobs),
            'Unexpected schedule')
    schedule = dict(readings=digest(blind), pairs=pairs, order=[t[4] for t in jobs])
    return schedule, jobs


def controls(out):
    parent = out.parent/run.NAME
    prior = read(parent/'attribution/main.json')
    control = read(parent/'control.json')
    require(digest(prior)==old.HISTORY and digest(control)==old.prior.scoring.CONTROL,
            'Reference inputs changed')
    return control, prior


def summarize(out, data, blind, schedule, answers, jobs, save=False):
    rows,panel,first,proposed,rubric,cfg,idx,reading = data
    require(set(answers)=={t[4] for t in jobs}, 'Missing or extra judgment')
    results, trace = policy.resolve(rows,panel,first,rubric,idx,blind,schedule['pairs'],answers)
    if save:
        write(out/'ratings.json',results)
        write(out/'trace.json',trace)
    require(read(out/'ratings.json')==results and read(out/'trace.json')==trace, 'Resolution error')
    control, prior = controls(out)
    summary = score.score(rows,panel,run.read_plan_rules(),control,prior,proposed,results,
                          'locked_near',contrasts=policy.VIEWS)
    def breakdown(tasks, values):
        return dict(Counter((t[1]+':'+('invalid' if 'location_status' in values[t[4]] else 'complete'))
                            for t in tasks))
    summary.update(freeze=sha(out/'freeze.json'), blind=digest(blind), schedule=digest(schedule),
                   trace=digest(trace), responses=digest(answers), calls=len(blind)+len(answers),
                   requests={**breakdown(reading,blind), **breakdown(jobs,answers)})
    return summary


def batch(out, tasks, cfg, endpoint, client, tok, previous, phase):
    done = {}
    todo = []
    for t in tasks:
        if (out/'judgments'/t[4]/'result.json').exists():
            done[t[4]] = run.request(out, t, cfg)
        else:
            todo.append(t)
    if todo:
        require(endpoint is not None, 'Cannot replay missing responses')
        with ThreadPoolExecutor(run.WORKERS) as pool:
            pending = {pool.submit(run.request,out,t,cfg,endpoint,client,tok): t[4] for t in todo}
            try:
                for f in as_completed(pending):
                    done[pending[f]] = f.result()
                    atomic(out/'progress.json',dict(phase=phase, completed=previous+len(done),
                        target=previous+len(tasks), unix=time.time()))
                    if len(done)==1 or len(done)%25==0 or len(done)==len(tasks):
                        print(phase,len(done),'/',len(tasks),flush=True)
            except BaseException:
                for f in pending:
                    f.cancel()
                raise
    return done


def served(out, folder, on13, signature, generate):
    import httpx
    snap = run.server.host.resources()
    if not on13:
        snap['gpus'] = [g for g in snap['gpus'] if int(g[0]) in (4,5,6,7)]
    device = run.server.host.idle_card(snap)
    require(device is not None,'No free GPU')
    path, ctx = run.start(folder,on13,int(device[0]),out/'STOP',signature)
    tok = run.Tokenizer(path)
    with ctx as endpoint, httpx.Client(trust_env=False) as client:
        generate(endpoint, client, tok)


def execute(out,data,folder,on13,signature):
    cfg, reading = data[5], data[-1]
    def generate(endpoint,client,tok):
        readings = batch(out,reading,cfg,endpoint,client,tok,0,'blind')
        write(out/'blind_values.json',readings)
        plan, jobs = bind(data,readings)
        write(out/'bound.json',plan)
        batch(out,jobs,cfg,endpoint,client,tok,len(reading),'matching')
    bound = out/'bound.json'
    expected = (read(bound)['order']+[t[4] for t in reading]) if bound.exists() else []
    if not expected or not all((out/'judgments'/k/'result.json').is_file() for k in expected):
        served(out,folder,on13,signature,generate)
    # The service has been released. Re-read and validate the actual first response of every request.
    blind = {t[4]:run.request(out,t,cfg) for t in reading}
    require(blind==read(out/'blind_values.json'), 'Unsealed reading')
    plan, jobs = bind(data,blind)
    require(read(bound)==plan,'Changed second pass')
    values = {t[4]:run.request(out,t,cfg) for t in jobs}
    write(out/'values.json',values)
    write(out/'summary.json',summarize(out,data,blind,plan,values,jobs,True))
    write(folder/'replay.json',dict(summary=sha(out/'summary.json'),freeze=signature))


def replay(out, data):
    blind = read(out/'blind_values.json')
    schedule,jobs = bind(data,blind)
    require(schedule==read(out/'bound.json'), 'Secondary mapping changed')
    report = summarize(out,data,blind,schedule,read(out/'values.json'),jobs)
    require(report==read(out/'summary.json'),'Summary changed')
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','verify','run','confirm','replay'))
    p.add_argument('--attempt',type=int,default=1)
    args = p.parse_args()
    if args.action=='prepare':
        prepare()
        print(sha(ROOT/'freeze.json'))
        return
    if args.action=='replay':
        print(replay(ROOT,study(ROOT))['calls'],sha(ROOT/'summary.json'))
        return
    location, on13, check = run.model.host()
    out = location.parent/ROOT.name
    data = study(out)
    signature = sha(out/'freeze.json')
    if args.action=='verify':
        check()
        print(len(data[-1]),signature)
        return
    run.runner.detached(out, args.attempt, signature, lambda f: execute(out,data,f,on13,signature),
                        args.action=='confirm',check_host=check)


if __name__=='__main__':
    main()
