"""Portable format experiment: fresh scoring from Bench + local weights, or sealed replay."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path

from frozen import runbook, policy_form as policy, form_source as source, calibration
from frozen.utils import require, digest
import reproduce as old

ROOT=Path(__file__).resolve().parent


def verify():
    import hashlib
    for p,h in old.data('manifest.json').items():
        require(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h,'File differs: '+p)
    return old.data('bench.json')['labels'],old.data('config.json')


def save(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,sort_keys=True),encoding='utf8')
    tmp.replace(path)


def role_jobs(panel):
    tasks={}
    for x in panel['jobs'].values():
        text=x['diagnosis']['message']
        msg=source.annotate(text)
        tasks[digest(text)]=(msg,partial(source.validate_tags,len(source.pieces(text))))
    return tasks


def entries(panel,native,roles):
    return {k:policy.record(v['diagnosis'],None if native else roles[digest(v['diagnosis']['message'])],native)
            for k,v in panel['jobs'].items()}


def restore(raw,fn):
    return runbook.fallback(raw['failure']) if set(raw)=={'failure'} else fn(raw)


def agreement(ratings):
    """Audit shared errors without treating invalid votes as abstaining negative votes."""
    def roots(v):
        verdict=v['effective_decision']
        if v['location_status'] not in ('located','no_passage') or verdict['disposition']=='unclear':
            return None
        return frozenset(verdict['root_ids']) if verdict['disposition']=='same_root' else frozenset()

    keys=ratings['judge1'].keys()
    require(all(ratings[j].keys()==keys for j in (*policy.VIEWS,'judge2')),'Different cohorts')
    count=dict(total=len(keys),reference_agreed=0,valid_triples=0,no_exact_view=0,unanimous=0,
               shared_error=0,shared_extra_credit=0,shared_missed_credit=0,shared_other=0)
    for k in keys:
        a,b=(roots(ratings[j][k]) for j in ('judge1','judge2'))
        if a is None or a!=b:
            continue
        count['reference_agreed']+=1
        votes={roots(ratings[j][k]) for j in policy.VIEWS}
        if None in votes:
            continue
        count['valid_triples']+=1
        count['no_exact_view']+=int(a not in votes)
        if len(votes)!=1:
            continue
        count['unanimous']+=1
        if a not in votes:
            count['shared_error']+=1
            value=next(iter(votes))
            kind='extra_credit' if a<value else 'missed_credit' if value<a else 'other'
            count['shared_'+kind]+=1
    return count


def replay(rows,statistics):
    data=old.data('history.json')
    inputs=data['panels']
    role_tasks=role_jobs(inputs['existing'])
    raw_roles=data['roles']
    require(raw_roles.keys()==role_tasks.keys(),'Missing role decisions')
    roles={k:restore(raw_roles[k],fn) for k,(_,fn) in role_tasks.items()}
    require({k:digest(msg) for k,(msg,fn) in role_tasks.items()}==data['tag_requests'],'Changed tags')
    readings={}
    coeff=old.data('config.json')['coefficients']
    require(digest(coeff)==data['calibration']['parameters'],'Changed calibration')
    extra={}
    seen=set()
    for k,panel in inputs.items():
        rec=entries(panel,k=='native',roles)
        links,tasks=policy.tasks(rows,panel,rec)
        require(digest(links)==data['plan']['runs'][k]['map'],'Different judge prompts')
        values={h:restore(data['values'][h],fn) for h,(*_,fn) in tasks.items()}
        seen.update(tasks)
        readings[k]=policy.combine(rows,panel,links,values)
        extra[k]=calibration.apply(rows,panel,rec,readings[k],coeff)
        require(digest(extra[k])==data['calibration']['results'][k]['predictions'],'Changed calibrated decisions')
    require(seen==data['values'].keys() and digest(readings)==data['rulings'],'Changed judgments')
    for k,panel in inputs.items():
        runbook.ARMS=tuple(dict.fromkeys(g['arm'] for g in panel['groups']))
        ratings=dict(readings[k])
        for j in ['judge1','judge2']:
            ratings[j]=old.unpack(rows,panel,data['control'][k][j])
        print(k,'shared errors on the two referees’ common subset',agreement(ratings))
        if k=='existing':
            ratings['prior']=data['control']['prior']
        grades={m:runbook.grade(rows,panel,v) for m,v in ratings.items()}
        require(digest(grades)==data['report'][k]['grades'],'Changed individual grades')
        grades['calibrated']=runbook.grade(rows,panel,extra[k])
        require(grades['calibrated']['totals']==data['calibration']['results'][k]['totals'],
                'Changed calibrated scores')
        print(k,len(panel['jobs']),'diagnoses verified')
        old.table(grades)
    if statistics:
        import numpy as np
        from frozen.form_stats import analysis,compare
        from frozen.calibration_fit import fit
        estimated=fit(rows,inputs['existing'],entries(inputs['existing'],False,roles),
                      readings['existing'],data['control']['existing']['judge1'],coeff['fold'])
        require(old.close(estimated,coeff),'Calibration fit differs')
        _,summary=analysis(rows,inputs,readings,data['control'],data['plan'])
        summary=json.loads(json.dumps(summary))
        require(old.close(summary,{k:data['report'][k] for k in summary}),'Paired statistics differ')
        plan=data['plan']
        draws=np.random.default_rng(plan['seed']).integers(len(rows),size=(plan['study']['bootstrap'],len(rows)))
        counts=np.array([np.bincount(w,minlength=len(rows)) for w in draws])
        for k in inputs:
            _,cal=compare(rows,inputs[k],dict(readings[k],calibrated=extra[k]),data['control'][k],plan,counts,
                          data['control']['prior'] if k=='existing' else None)
            obs={j:v['methods']['calibrated'] for j,v in cal['comparisons'].items()}
            require(old.close(obs,data['calibration']['results'][k]['comparisons']),'Calibration report differs')
        print('Verified all paired statistics and both Codex comparisons.')


def infer(args,rows,config):
    import fcntl
    submitted=json.loads(old.read(args.submissions))
    panel=old.custom_panel(rows,submitted)
    runbook.ARMS=('submission',)
    tokenizer=old.load_tokenizer(args.weights)
    out=args.out
    out.mkdir(exist_ok=True,parents=True)
    binding=digest([panel,args.form,old.data('manifest.json')])

    def ask(job):
        key,stage,msg,validator=job
        h=digest([stage,msg])
        path=out/(h+'.json')
        if not path.exists():
            value,receipt=old.request(args.port,tokenizer,config[stage],msg,None,None,None,None,validator=validator)
            save(path,dict(binding=binding,request=h,tokens=receipt,value=value))
        result=json.loads(old.read(path))
        require(result['binding']==binding and result['request']==h,'Different cache')
        return key,restore(result['value'],validator)

    with (out/'active.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        identity=out/'study.txt'
        if not identity.exists():
            identity.write_text(binding)
        require(old.read(identity)==binding,'Choose a fresh output directory')
        roles={}
        with ThreadPoolExecutor(config['roles']['serving']['parallel_requests']) as pool:
            if args.form=='free':
                roles=dict(pool.map(ask,[(k,'roles',msg,fn) for k,(msg,fn) in role_jobs(panel).items()]))
            record=entries(panel,args.form=='native',roles)
            links,tasks=policy.tasks(rows,panel,record)
            # Distinct submissions can share exactly the same visible judge prompt.
            unique={digest(msg):(digest(msg),'review',msg,fn) for _,_,_,msg,h,fn in tasks.values()}
            result=dict(pool.map(ask,unique.values()))
        decisions=policy.combine(rows,panel,links,{h:result[digest(job[3])] for h,job in tasks.items()})
        decisions['calibrated']=calibration.apply(rows,panel,record,decisions,config['coefficients'])
        save(out/'decisions.json',decisions)
        save(out/'sections.json',record)
        grades={name:runbook.grade(rows,panel,d) for name,d in decisions.items()}
        save(out/'grades.json',grades)
        old.table(grades)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest='action',required=True)
    cmd.add_parser('replay').add_argument('--statistics',action='store_true')
    loc=cmd.add_parser('local')
    loc.add_argument('--weights',type=Path,required=True)
    loc.add_argument('--out',type=Path,required=True)
    loc.add_argument('--port',type=int,default=18253)
    loc.add_argument('--submissions',type=Path,required=True)
    loc.add_argument('--form',choices=['free','native'],required=True)
    args=p.parse_args()
    rows,config=verify()
    if args.action=='local':
        infer(args,rows,config)
    else:
        replay(rows,args.statistics)


if __name__=='__main__':
    main()
