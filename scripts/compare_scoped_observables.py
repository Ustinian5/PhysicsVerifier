"""Try a single public two-sided calculation on an already generated historical entry."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import httpx
from scripts import check_scoped_attribution as prior
from scripts.construction_quality_report import freeze, read, sha

build, pilot = prior.build, prior.pilot
SCHEMA = prior.fields(dict(observable=prior.TEXT, student_result=prior.TEXT, independent_result=prior.TEXT,
             comparison={'enum':['contradiction','consistent','different_observables','undetermined']},
             check={'enum':['sound','counterexample','undetermined']}, alternative=prior.TEXT))
PROMPT = """Apply this proposed physics relation to a historical solution. Use only the public problem and the student's answer.

Identify the observable actually requested or asserted in the highlighted passage. Read the rest of the answer for corrections. Put two results side by side in the same variables: what the student ultimately maintains about that observable and what you obtain independently from the question using the proposed entry. Carry out the operations on both sides. If the quantities differ in scope, units, frame, or convention, convert them before comparing. When they cannot be put on the same footing, record different_observables or undetermined. A different derivation, missing intermediate notation, or a tentative statement later corrected supplies no contradiction. For an omitted result, first establish that the public question expressly requests it.

Check the entry itself on a legitimate change of variables, boundary value or alternative solution that satisfies its written conditions. Check its claimed equivalent forms as well. Mark counterexample if it rules out that valid solution or its forms disagree. Use sound only if the entry tests the disputed operation and passes your alternative.

Return one English JSON object with observable, student_result, independent_result, comparison (contradiction, consistent, different_observables or undetermined), check (sound, counterexample or undetermined), and alternative explaining the trial."""


def admits(value):
    return bool(value and value['comparison']=='contradiction' and value['check']=='sound')


def prepare(stage):
    parent=build.ROOT/stage
    plan=read(parent/'plan.json')
    if read(parent/'summary.json')['plan_sha256']!=sha(parent/'plan.json'):
        raise ValueError('Construction is incomplete')
    jobs={}
    for group,records in [('items',plan['roots']),('comparison',plan.get('comparison_roots',{}))]:
        for key in records:
            path=parent/group/key/'result.json'
            val=read(path)['decisions'][plan['variants'][0]]
            if val and val['decision']=='transfer': jobs[group+'/'+key]=sha(path)
    spec=dict(parent=sha(parent/'plan.json'),jobs=jobs,criterion=sha(build.ROOT/'audit/observable_criterion.json'),
              prompt=PROMPT,schema=SCHEMA,model=pilot.MODEL,date=pilot.DATE,max_tokens=8192,runner_sha256=sha(Path(__file__)))
    freeze(parent/'observable/plan.json',spec)
    return spec


def verified(folder, original):
    receipt=read(folder/'comparison.json')
    call=folder/'items'/receipt['key']
    result=read(call/'result.json')
    if (receipt['candidate']!=sha(original) or receipt['result']!=sha(call/'result.json') or
            result['request_sha256']!=sha(call/'request.json') or result['raw_sha256']!=sha(call/'raw.json')
            or pilot.vr.digest(read(call/'request.json'))!=receipt['key'] or receipt['value']!=result.get('output')
            or receipt['admitted']!=admits(receipt['value'])):
        raise ValueError('Observable comparison differs from its original evidence')
    return receipt['admitted']


def run(stage,gpu):
    pilot.node.node()
    parent=build.ROOT/stage
    out=parent/'observable'
    with pilot.final.base.r.run_lock(out/'active.lock'):
        spec=prepare(stage)
        if (out/'summary.json').exists(): return
        sig=sha(out/'plan.json')
        pilot.final.base.runtime.wait_detached(out,sig)
        sources=build.corpus()
        def assess(name):
            original=parent/name/'result.json'
            if sha(original)!=spec['jobs'][name]: raise ValueError('Source entry changed')
            val=read(original)
            row=sources[val['source']]
            cause=next(i for i in read(build.SOURCE/'experiences'/(row['id']+'.json'))['value']['semantic_audit']['key_errors']
                       if i['id']==val['cause'])
            packet=dict(public_question=row['question'],public_context=row['context'],
                        student_solution=list(enumerate(row['prediction'].splitlines(),1)),
                        highlighted_lines=[cause['line_start'],cause['line_end']],
                        proposed_entry=next(iter(val['decisions'].values()))['card'])
            body=pilot.make_body(spec['prompt'],packet,spec['schema'],spec['max_tokens'])
            token=pilot.vr.digest(body)
            folder=out/name
            pilot.one(folder,(token,body),client,url,tok,partial(prior.validate,spec['schema']),out/'STOP')
            result=folder/'items'/token/'result.json'
            observed=read(result).get('output')
            freeze(folder/'comparison.json',dict(candidate=spec['jobs'][name],key=token,result=sha(result),
                                                  value=observed,admitted=admits(observed)))
        pending=[k for k in spec['jobs'] if not (out/k/'comparison.json').is_file()]
        if pending:
            from transformers import AutoTokenizer
            tok=AutoTokenizer.from_pretrained(pilot.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
            service=out/'service_run'
            service.mkdir(exist_ok=True)
            with build.replica_service(service,gpu,18330+gpu,out/'STOP',sig,pilot.DATE) as url, httpx.Client(trust_env=False) as client, ThreadPoolExecutor(max_workers=3) as pool:
                for _ in pool.map(assess,pending):
                    pass
        freeze(out/'summary.json',dict(plan_sha256=sig,results={k:sha(out/k/'comparison.json') for k in spec['jobs']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','confirm'))
    parser.add_argument('stage',choices=('library','full'))
    parser.add_argument('--gpu',type=int,choices=(4,5,6,7),default=4)
    args=parser.parse_args()
    if args.action=='prepare': prepare(args.stage)
    elif args.action=='run': run(args.stage,args.gpu)
    else:
        folder=build.ROOT/args.stage/'observable'
        pilot.node.confirm(folder,sha(folder/'plan.json'))
