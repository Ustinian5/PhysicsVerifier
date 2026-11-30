"""Resolve conflicting physics evidence on previously screened historical library entries."""
import argparse
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import httpx
from scripts import check_scoped_attribution as attribution
from scripts.construction_quality_report import freeze, read, sha

build, pilot = attribution.build, attribution.pilot
SCHEMA = attribution.fields(dict(source={'enum':['demonstrated','correct_or_superseded','undetermined']},
        entry={'enum':['discriminating','fails_to_test','rejects_valid','physically_false','undetermined']},
        evidence=attribution.TEXT))
PROMPT = """Resolve conflicting readings of a historical physics solution. The analyses are fallible. Use the literal question and the student's full answer to decide the specific disputed point. State what was asked, what the student finally maintained, and the independent physical calculation that distinguishes them. A reference or a commentator can have made the mistake. Do not count a different fault or a corrected attempt.

Use the proposed entry verbatim. Show whether its test would distinguish the actual erroneous operation from a correct answer. Try a concrete limiting value in the written domain and an equivalent answer that hides an intermediate quantity. If two formulas in the entry disagree on an allowed input, or the entry requires a particular written expression when the physics allows another, it fails. A physics relation can be useful even when the original student already used it; in that event it cannot teach this particular error.

Return an English JSON object with source (demonstrated, correct_or_superseded or undetermined), entry (discriminating, fails_to_test, rejects_valid, physically_false or undetermined), and evidence. Show the decisive source statement and the two outcomes of your test."""


def admits(value):
    return bool(value and value['source']=='demonstrated' and value['entry']=='discriminating')


def disagreement(assessment):
    subject=assessment['subject']
    return bool(subject and not assessment['admitted'] and
                (subject['status']!='error_stands' or assessment['test']))


def prepare(stage):
    parent=build.ROOT/stage
    prior=parent/'attribution'
    summary=read(prior/'summary.json')
    if sha(prior/'plan.json')!=summary['plan_sha256']:
        raise ValueError('Independent source review changed')
    jobs={}
    for key,digest in summary['results'].items():
        path=prior/key/'assessment.json'
        if sha(path)!=digest:
            raise ValueError('Independent source assessment changed')
        if disagreement(read(path)):
            jobs[key]=digest
    plan=dict(parent=sha(prior/'summary.json'),criterion=sha(build.ROOT/'audit/resolution_criterion.json'),
              jobs=jobs,prompt=PROMPT,schema=SCHEMA,model=pilot.MODEL,date=pilot.DATE,max_tokens=8192,
              runner_sha256=sha(Path(__file__)))
    freeze(parent/'resolution/plan.json',plan)
    return plan


def worker(stage,gpu,keys):
    if not keys:
        return
    parent=build.ROOT/stage
    out=parent/'resolution'
    plan=read(out/'plan.json')
    rows=build.corpus()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(pilot.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    service=out/'services'/str(gpu)
    service.mkdir(parents=True,exist_ok=True)
    with build.replica_service(service,gpu,18330+gpu,out/'STOP',sha(out/'plan.json'),pilot.DATE) as url, httpx.Client(trust_env=False) as client:
        def settle(key):
            prior=parent/'attribution'/key
            reviewed=parent/'publication_review'/key/'review.json'
            if (sha(prior/'assessment.json')!=plan['jobs'][key] or attribution.verified(prior,reviewed)
                    or not disagreement(read(prior/'assessment.json'))):
                raise ValueError('Expected a registered disagreement')
            alternative=read(prior/'assessment.json')
            candidate=read(reviewed)
            row=rows[candidate['source']]
            initial=read(parent/key/'result.json')
            claim=next(v for v in read(build.SOURCE/'experiences'/(row['id']+'.json'))['value']['semantic_audit']['key_errors']
                       if v['id']==candidate['cause'])
            packet=pilot.construction_input(dict(source=row,root=claim))
            analyses=[next(iter(initial['decisions'].values()))['finding'],
                      alternative['subject'],alternative['test']]
            if int(key.split('/')[-1][:2],16)%2:
                analyses.reverse()
            packet.update(proposed_entry=candidate['card'],competing_analyses=[a for a in analyses if a])
            body=pilot.make_body(plan['prompt'],packet,plan['schema'],plan['max_tokens'])
            token=pilot.vr.digest(body)
            dest=out/key
            pilot.one(dest,(token,body),client,url,tok,partial(attribution.validate,plan['schema']),out/'STOP')
            p=dest/'items'/token/'result.json'
            val=read(p).get('output')
            freeze(dest/'resolution.json',dict(parent=plan['jobs'][key],key=token,result=sha(p),value=val,admitted=admits(val)))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(settle,keys):
                pass


def verified(folder, earlier):
    obj=read(folder/'resolution.json')
    root=folder/'items'/obj['key']
    val=read(root/'result.json')
    if (obj['parent']!=sha(earlier) or sha(root/'result.json')!=obj['result'] or
            val['raw_sha256']!=sha(root/'raw.json') or val['request_sha256']!=sha(root/'request.json') or
            pilot.vr.digest(read(root/'request.json'))!=obj['key'] or val.get('output')!=obj['value'] or
            obj['admitted']!=admits(obj['value'])):
        raise ValueError('Conflicting assessment or its source evidence changed')
    return obj['admitted']


def run(stage,gpus):
    pilot.node.node()
    out=build.ROOT/stage/'resolution'
    with pilot.final.base.r.run_lock(out/'active.lock'):
        plan=prepare(stage)
        if (out/'summary.json').exists(): return
        pilot.final.base.runtime.wait_detached(out,sha(out/'plan.json'))
        pending=[k for k in sorted(plan['jobs']) if not (out/k/'resolution.json').is_file()]
        if pending:
            with multiprocessing.get_context('spawn').Pool(len(gpus)) as pool:
                pool.starmap(worker,[(stage,gpu,pending[i::len(gpus)]) for i,gpu in enumerate(gpus)])
        freeze(out/'summary.json',dict(plan_sha256=sha(out/'plan.json'),results={k:sha(out/k/'resolution.json') for k in plan['jobs']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','confirm'))
    parser.add_argument('stage',choices=('library','full'))
    parser.add_argument('--gpus',type=int,nargs='+',choices=(4,5,6,7),default=[5,6,7])
    args=parser.parse_args()
    if len(set(args.gpus))!=len(args.gpus): parser.error('Repeated GPU')
    if args.action=='prepare': prepare(args.stage)
    elif args.action=='run': run(args.stage,args.gpus)
    else:
        folder=build.ROOT/args.stage/'resolution'
        pilot.node.confirm(folder,sha(folder/'plan.json'))
