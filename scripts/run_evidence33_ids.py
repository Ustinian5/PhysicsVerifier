"""Exploratory independent replication. Change only the explicitly selected response formats."""
import argparse
from functools import partial
from contextlib import contextmanager
from pathlib import Path

from rule_framework.verified_resume import digest, sha, read
from scripts import run_evidence33 as main, evidence33_policy as policy

ROOT = Path(str(main.ROOT)+'_ids')
run, write, require = main.run, main.write, main.require
ORIGINAL = '7bcca74a99b351f7b7b3593cd1c573a412291e88b0ae689cae858ffaa5287397'
BLIND_FORMAT = """
Response encoding. Each input pair is [integer ID, exact text]. Return ONLY the
positive integer IDs in reject, assert, use and context. Do not return words,
substrings, quotes, summaries, string IDs or objects inside those four arrays.
Here is a format example for an unrelated imaginary input with four segments:
{"points":[{"reject":[2],"assert":[3,4],"use":[],"context":[1],"kind":"specific"}]}
Replace every example ID with the actual segment numbers that qualify. Omit any
absent role with an empty array. Within each role list each ID at most once.
"""

MATCH_FORMAT = """
Return only JSON. For OPEN input, number arguments implicitly by array order.
Do not output a fragment ID as an argument number. For each distinct argument
with readings give its kind, then links [statement code, stance, fragment IDs].
Encoding example only: {"arguments":[{"kind":"specific","links":[["S4","reject",[2]],["S2","assert",[3,4]]]}]}
Use actual integer IDs, not quotations. Kind must be specific, omission, result or vague.
For LOCKED input use the provided evidence codes. Each refers to a point,
a stance, and exactly one eligible phrase from that point. Read the whole
point including the context, then ONLY select its evidence codes. No new IDs,
no renaming points, no reversing a code. Use [statement code, list of supporting
codes] grouped by statement, point and stance. Only combine codes for one
stance of one point. Example only: {"links":[["S2",["T4","T6"]]]}.
For either mode omit unexpressed claims. In genuine unresolved cases only, put
the same tuples under "uncertain" next to "links" instead of in "links".
Do not list a statement twice for the same point. For no supported or uncertain
readings use {"arguments":[]} in OPEN mode or {"links":[]} in LOCKED mode.
Replace all illustrative codes with the actual supplied ones. No explanation.
"""
VETO_FORMAT = """
Encoding contract: clear MUST return {"status":"clear","ids":[]}.
A conflict or genuine uncertainty MUST cite one or more positive integer
fragment numbers from segments. Example for an imaginary conflict in 2 and 3:
{"status":"conflict","ids":[2,3]}. Use the actual IDs, never quote the text.
"""
PORT = 18253


def ticket_table(points):
    entries = {}
    for i, p in enumerate(points,1):
        for stance in ('reject','assert'):
            for n in sorted(policy.eligible(p,stance)):
                entries['T'+str(len(entries)+1)] = [i,stance,n]
    return entries


def interpret(n, points, table, tickets, answer):
    # Decode arrays mechanically. No missing point or fragment number is inferred.
    target = dict(links=[],unresolved=[],types={})
    if points is None:
        policy.fields(answer,['arguments'])
        require(isinstance(answer['arguments'],list), 'Invalid argument list')
        groups = answer['arguments']
    else:
        groups = [answer]
    for i, group in enumerate(groups,1):
        require(isinstance(group,dict), 'Missing group')
        keys = ['links']
        if points is None:
            keys.append('kind')
            target['types'][str(i)] = group['kind']
        if 'uncertain' in group:
            keys.append('uncertain')
        policy.fields(group,keys)
        for name in ('links','uncertain'):
            require(isinstance(group.get(name,[]),list), 'Invalid link array')
            for line in group.get(name,[]):
                require(isinstance(line,list), 'Expected a tuple')
                if points is None:
                    code,stance,ids = line
                    p = i
                    stances = [stance]
                else:
                    code, selected = line
                    require(isinstance(selected,list) and selected and len(set(selected))==len(selected)
                            and all(t in tickets for t in selected),
                            'No distinct proof codes')
                    decoded = [tickets[t] for t in selected]
                    p = decoded[0][0]
                    require(all(x[0]==p for x in decoded), 'Cross-point citation')
                    ids = [x[2] for x in decoded]
                    stances = sorted({x[1] for x in decoded})
                if name=='links':
                    require(len(stances)==1, 'Mixed stance')
                    target['links'].append(dict(point=p, statement=code, stance=stances[0], ids=ids))
                else:
                    target['unresolved'].append(dict(point=p, statement=code, possible_stances=stances, ids=ids))
    return policy.validate_match(n,points,table,target)


def study(out, prepare=False):
    orig=out.parent/main.ROOT.name
    require(sha(orig/'freeze.json')==ORIGINAL,'Not the same frozen proposal comparison')
    rows,panel,first,proposed,rubric,cfg,_,_ = main.study(orig)
    prompts = cfg['instruction']
    prefix = prompts['match'].split('For open text return')[0]
    rest = prompts['match'].split('Allow equivalent notation')[1].split('For each supported reading')[0]
    require('types' not in prefix and 'links' not in prefix and 'unresolved' not in rest,
            'Overlapping answer formats')
    forms = dict(blind=prompts['blind']+BLIND_FORMAT,
                 match=prefix+'Allow equivalent notation'+rest+MATCH_FORMAT,
                 veto=prompts['veto']+VETO_FORMAT)
    cfg=dict(cfg, protocol='fixed33_evidence_numbers_v1', instruction=forms, encoding=sha(__file__))
    idx, reading=policy.primary(rows,panel,proposed,forms)
    require(len(reading)==234,'Incomplete reading phase')
    plan=dict(name=ROOT.name, primary='locked_near', source=ORIGINAL, study=run.read_plan_rules(),
              seed=run.base.SEED, port_on_14=PORT, model=cfg, blind=digest(idx),
              schedule=[t[4] for t in reading], mechanisms=list(policy.VIEWS), exploratory=True,
              original_altered=False, input=sha(orig/'supplement.json'), implementation=sha(__file__))
    if prepare:
        write(out/'freeze.json',plan)
    require(read(out/'freeze.json')==plan, 'Changed trial')
    return rows,panel,first,proposed,rubric,cfg,idx,reading


def bind(data, blind):
    plan, tasks = main.bind(data,blind)
    jobs, remap = {}, {}
    for t in tasks:
        k,mode,row,_,h,check=t
        if mode=='veto':
            job=t
        else:
            import json
            payload = json.loads(t[3][1]['content'])
            del payload['output_fields']
            n,points,table=check.args
            tickets = ticket_table(points) if points is not None else {}
            if points is not None:
                payload['evidence_codes_point_stance_fragment'] = tickets
                payload['response_mode']='LOCKED'
            else:
                payload['response_mode']='OPEN'
            job=policy.task(k,mode,row,data[5]['instruction']['match'],payload,
                            partial(interpret,n,points,table,tickets))
        remap[h]=job[4]
        jobs.setdefault(job[4],job)
    for by_root in plan['pairs'].values():
        for link in by_root.values():
            link['veto']=remap[link['veto']]
            for view in policy.VIEWS:
                if link[view]:
                    link[view]['response']=remap[link[view]['response']]
    ordered=sorted(jobs.values(),key=lambda t:digest([run.base.SEED,t[4]]))
    plan['order']=[t[4] for t in ordered]
    return plan,ordered


@contextmanager
def local_port(on13):
    """Select another free, locked loopback port only inside this process."""
    if on13:
        yield
        return
    host = run.server.host
    original, service = host.PORT, host.service_script
    def script(config):
        source, paths = service(config)
        require(original==18083 and source.count(str(original))==2 and
                f'--port {original} ' in source and f"'127.0.0.1',{original}" in source,
                'Launcher or loopback binding changed')
        return source.replace(str(original),str(PORT)),paths
    try:
        host.PORT,host.service_script=PORT,script
        require(not host.sockets(['-Hltn']),'Local port occupied')
        yield
    finally:
        host.PORT,host.service_script=original,service

def execute(out,data,folder,on13,signature):
    cfg, reading = data[5], data[-1]
    def generate(endpoint,client,tok):
        readings = main.batch(out,reading,cfg,endpoint,client,tok,0,'blind')
        write(out/'blind_values.json',readings)
        plan, jobs = bind(data,readings)
        write(out/'bound.json',plan)
        main.batch(out,jobs,cfg,endpoint,client,tok,len(reading),'matching')
    bound = out/'bound.json'
    expected = (read(bound)['order']+[t[4] for t in reading]) if bound.exists() else []
    if not expected or not all((out/'judgments'/k/'result.json').is_file() for k in expected):
        with local_port(on13):
            main.served(out,folder,on13,signature,generate)
    # The service has been released. Re-read and validate the actual first response of every request.
    blind = {t[4]:run.request(out,t,cfg) for t in reading}
    require(blind==read(out/'blind_values.json'), 'Unsealed reading')
    plan, jobs = bind(data,blind)
    require(read(bound)==plan,'Changed second pass')
    values = {t[4]:run.request(out,t,cfg) for t in jobs}
    write(out/'values.json',values)
    write(out/'summary.json',main.summarize(out,data,blind,plan,values,jobs,True))
    write(folder/'replay.json',dict(summary=sha(out/'summary.json'),freeze=signature))


def replay(out, data):
    blind = read(out/'blind_values.json')
    schedule,jobs = bind(data,blind)
    require(schedule==read(out/'bound.json'), 'Secondary mapping changed')
    report = main.summarize(out,data,blind,schedule,read(out/'values.json'),jobs)
    require(report==read(out/'summary.json'),'Summary changed')
    return report


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=('prepare','verify','run','confirm','replay'))
    p.add_argument('--attempt',type=int,default=1)
    args = p.parse_args()
    if args.action=='prepare':
        study(ROOT, True)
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
    cli()
