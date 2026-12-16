"""Local-only scoring for new checker outputs or the sealed evaluation panels."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import reproduce as prior
from frozen import claims, policy, runbook
from frozen.utils import digest, require

ROOT=Path(__file__).resolve().parent


def write(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,sort_keys=True),encoding='utf8')
    tmp.replace(path)


def verify(custom):
    for file,key in prior.data('manifest.json').items():
        if custom and not (file.startswith('frozen/') or file in ('claims.json','bench.json','runtime.json',
                            'claims.py','reproduce.py','serve_fixed_date_vllm.py')):
            continue
        require(hashlib.sha256((ROOT/file).read_bytes()).hexdigest()==key, 'Different release file: '+file)
    return prior.data('bench.json')['labels'],prior.data('claims.json')


def panel_data(rows,options,stress):
    trial=prior.data('history/probes.json' if stress else 'history/main.json')
    panel=prior.data('history/stress.json')['panel'] if stress else prior.data('panel.json')
    plan=trial['protocol']
    require(plan['panel']==digest(panel) and plan['model']==options['model'],'Changed study inputs')
    jobs=claims.tasks(rows,panel,options['items'])
    require([[k,v,h] for k,v,r,m,h,f in jobs]==plan['schedule'], 'Changed requests')
    return panel,trial,jobs


def assemble(rows,panel,ds):
    require(set(ds)==set(policy.VIEWS) and all(d.keys()==panel['jobs'].keys() for d in ds.values()),
            'Missing decisions')
    result={k:policy.votes(rows[spec['i']-1],{v:ds[v][k] for v in policy.VIEWS}) for k,spec in panel['jobs'].items()}
    return dict(ds,vote=result)


def recover(rows,panel,trial,tasks):
    decisions={v:{} for v in policy.VIEWS}
    for k,v,_,_,_,validate in tasks:
        raw=trial['approvals'][v][k]
        decisions[v][k]=runbook.fallback(raw['failure']) if set(raw)=={'failure'} else validate(raw)
    result=assemble(rows,panel,decisions)
    require(digest(result)==trial['summary']['data' if 'data' in trial['summary'] else 'ballots'],
            'Published decisions changed')
    return result


def reference(rows,panel):
    old=prior.data('verdicts.json')
    detailed=prior.unpack(rows,panel,old['detailed'])
    proof=prior.unpack(rows,panel,prior.data('proofs.json'),prior.data('bench.json')['supplements'])
    previous,_=runbook.combine(proof,detailed)
    return dict(codex={j:old[j] for j in ('judge1','judge2')},fallback=previous)


def followups(rows,options,runs,statistics):
    trial=prior.data('history/attribution.json')
    plan=trial['protocol']
    require(plan['model']==options['attribution_model'] and plan['questions']==digest(options['questions']),
            'Changed attribution criteria')
    decisions={}
    for name,panel,raw,first,ref,design in runs:
        initial=claims.adjudicate(first)[0]['vote']
        control=dict(codex=ref,fallback=initial) if design else ref
        strict=claims.consensus(rows,panel,first)
        require(digest(strict)==raw['consensus']['consensus'],'Strict decisions differ')
        mapping,jobs=claims.targeted(rows,panel,initial,options['questions'])
        require(plan['panels'][name]==dict(input=digest(first),mapping=digest(mapping),requests=sorted(jobs)),
                'Different targeted questions')
        for h in jobs:
            v=trial['values'][h]
            decisions[h]=runbook.fallback(v['failure']) if set(v)=={'failure'} else claims.validate(v)
        result=claims.resolve(rows,panel,initial,mapping,decisions)
        expected=trial['summary']['reports'][name]
        require(digest(result)==expected['answers'],'Different attributions')
        if design is None:
            more=dict(consensus=runbook.grade(rows,panel,strict),attribution=runbook.grade(rows,panel,result))
            require(digest(more['consensus'])==raw['consensus']['grades'] and
                    digest(more['attribution'])==expected['grade'],'Different follow-up grades')
            prior.table(more)
        if statistics:
            from frozen import claim_report
            check=claim_report.compare(rows,panel,first,control,raw['protocol'],design)
            obs=claim_report.evaluate(rows,panel,first,raw['protocol'],ref,result,design)
            require(prior.close(check,raw['consensus']) and prior.close(obs,expected),'Different follow-up statistics')
    require(digest(decisions)==trial['summary']['raw'] and decisions.keys()==trial['values'].keys(),
            'Incomplete follow-up jobs')
    print('Additional checks verified:',len(decisions),'requests')


def replay(rows,options,statistics):
    panel,trial,jobs=panel_data(rows,options,False)
    votes=recover(rows,panel,trial,jobs)
    old=reference(rows,panel)
    summary=trial['summary']
    require(digest(old)==summary['control'],'Changed comparison data')
    if statistics:
        from frozen.claim_report import statistics as report
        grades,results=report(rows,panel,trial['protocol'],votes,old)
        require(prior.close(results,{k:summary[k] for k in results}),'Primary report differs')
    else:
        decisions=claims.adjudicate(votes)[0]
        decisions.update({k:prior.unpack(rows,panel,d) for k,d in old['codex'].items()})
        decisions['fallback']=old['fallback']
        grades={k:runbook.grade(rows,panel,d) for k,d in decisions.items()}
    require(digest(grades)==summary['grades'],'Per-diagnosis or per-paper assignments differ')
    prior.table(grades)
    print('Main panel checked:',len(jobs),'requests,',len(panel['jobs']),'unique diagnostics')
    probes,report,jobs=panel_data(rows,options,True)
    all_probes=recover(rows,probes,report,jobs)
    checks=prior.data('history/stress.json')
    if statistics:
        from frozen.claim_report import analysis
        obs=analysis(rows,probes,checks['design'],checks['references'],all_probes,report['protocol'])
        require(prior.close(obs,report['summary']),'Probe report differs')
    print('Challenge checked:',len(jobs),'requests,',len(probes['jobs']),'new diagnostic statements')
    followups(rows,options,[('main',panel,trial,votes,old,None),
              ('probes',probes,report,all_probes,checks['references'],checks['design'])],statistics)


def infer(rows,options,args):
    import fcntl
    if args.submissions:
        panel=prior.custom_panel(rows,json.loads(prior.read(args.submissions)))
        jobs=claims.tasks(rows,panel,options['items'])
        runbook.ARMS=('submission',)
        trial=None
    else:
        panel,trial,jobs=panel_data(rows,options,args.stress)
    args.out.mkdir(exist_ok=True,parents=True)
    model=options['model']
    tokenizer=prior.load_tokenizer(args.weights)
    binding=digest([rows,options,panel,prior.data('manifest.json')])
    def call(task):
        k,view,row,msg,h,validate=task
        path=args.out/(h+'.json')
        if not path.exists():
            raw,receipt=prior.request(args.port,tokenizer,model,msg,trial['tokens'][h] if trial else None,
                                      row,panel['jobs'][k],None,validator=validate)
            write(path,dict(binding=binding,request=h,effective_input=receipt,verdict=raw))
        record=json.loads(prior.read(path))
        require(record['binding']==binding and record['request']==h,'Different cached job')
        v=record['verdict']
        return k,view,runbook.fallback(v['failure']) if set(v)=={'failure'} else validate(v)
    with (args.out/'scoring.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=args.out/'panel.txt'
        if not path.exists():
            path.write_text(binding)
        require(prior.read(path)==binding,'Use an empty directory for a different study')
        ds={v:{} for v in policy.VIEWS}
        with ThreadPoolExecutor(model['serving']['parallel_requests']) as pool:
            for k,view,verdict in pool.map(call,jobs):
                ds[view][k]=verdict
        original=assemble(rows,panel,ds)
        all_votes,ties=claims.adjudicate(original)
        all_votes['consensus']=claims.consensus(rows,panel,original)
        if args.attribution:
            initial=all_votes['vote']
            mapping,extra=claims.targeted(rows,panel,initial,options['questions'])
            # New inferences can lead to new questions, including on a published panel.
            model=options['attribution_model']
            trial=None
            with ThreadPoolExecutor(model['serving']['parallel_requests']) as pool:
                records=list(pool.map(call,extra.values()))
            predictions={h:v for h,(_,_,v) in zip(extra,records)}
            all_votes['attribution']=claims.resolve(rows,panel,initial,mapping,predictions)
        write(args.out/'answers.json',dict(ballots=all_votes,ties=ties))
        if not args.stress:
            grades={k:runbook.grade(rows,panel,d) for k,d in all_votes.items()}
            write(args.out/'grades.json',grades)
            prior.table(grades)
        if args.submissions:
            return
        from frozen import claim_report
        trial=prior.data('history/probes.json' if args.stress else 'history/main.json')
        design=None
        if args.stress:
            checks=prior.data('history/stress.json')
            ref,design=checks['references'],checks['design']
            report=claim_report.analysis(rows,panel,design,ref,original,trial['protocol'])
            ctrl=dict(codex=ref,fallback=all_votes['vote'])
        else:
            ctrl=ref=reference(rows,panel)
            _,report=claim_report.statistics(rows,panel,trial['protocol'],original,ref)
        report['consensus']=claim_report.compare(rows,panel,original,ctrl,trial['protocol'],design)
        if args.attribution:
            report['attribution']=claim_report.evaluate(rows,panel,original,trial['protocol'],ref,
                                                        all_votes['attribution'],design)
        write(args.out/'comparison.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    cmd=p.add_subparsers(dest='action',required=True)
    cmd.add_parser('replay').add_argument('--statistics',action='store_true')
    local=cmd.add_parser('local')
    local.add_argument('--weights',type=Path,required=True)
    local.add_argument('--out',type=Path,required=True)
    local.add_argument('--port',type=int,default=18253)
    local.add_argument('--attribution',action='store_true',help='Ask a separate question for each majority hit')
    group=local.add_mutually_exclusive_group()
    group.add_argument('--submissions',type=Path)
    group.add_argument('--stress',action='store_true')
    args=p.parse_args()
    rows,options=verify(args.action=='local' and args.submissions is not None)
    if args.action=='replay':
        replay(rows,options,args.statistics)
    else:
        infer(rows,options,args)


if __name__=='__main__':
    main()
