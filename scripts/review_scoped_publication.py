"""Check the exact proposed library entry against the historical error and a valid alternative."""
import argparse
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import httpx
from rule_framework import construction_quality as q, scoped_experience as scope
from scripts import run_scoped_construction as build
from scripts.construction_quality_report import freeze, read, sha

pilot=build.pilot
DECISION=q.fields(dict(decision={'enum':['keep','revise','withhold']},reason=q.TEXT))
CRITIC="""Review the exact physics entry that will be shown to another verifier. Read the historical allegation, the actual student answer and the later finding. If the finding defends the student's disputed operation, identifies a mistake only in the key, or does not establish this particular uncorrected student error, withhold the entry. An unrelated mistake elsewhere in the solution cannot rescue it.

For a demonstrated error, test whether someone could make that same error while satisfying everything in the entry. If so, identify the missing discriminating check. Next try a physically valid counterexample within the written conditions, including an equivalent route or choice of variables. Check the types of observables, the domain of each equality and whether a problem-specific empirical law is assumed to be universal.

Keep an entry that tests the historical mistake and accepts valid solutions. Revise it when a precise condition or relation would fix a demonstrated defect. Withhold it if the proposed entry is unrelated or no public physics check can distinguish the cases. Do not require a particular presentation. A difference in wording alone does not warrant a revision.

Return one English JSON object with decision (keep, revise or withhold) and reason. For revise, explain the discriminating operation or counterexample in general terms, without the historical numbers or answer key."""
EDITOR="""Revise this short physics reference entry using the reviewer's counterexample. Check the criticism before using it. State a relation that a verifier can evaluate on a new student's own claims, with the conditions it actually needs and one valid alternative. Keep the principle that actually detects the specified operation. Do not prescribe a solution route or import a case value. If no general repair is justified, return null.

Return an English JSON object with entry. An entry contains title, conditions, invariant and equivalence."""


def validate_decision(data):
    if (not isinstance(data,dict) or set(data)!={'decision','reason'}
            or data['decision'] not in DECISION['properties']['decision']['enum']
            or not isinstance(data['reason'],str) or not data['reason'].strip()):
        raise ValueError('Invalid publication review')


def prepare(stage):
    folder=build.ROOT/stage
    plan=read(folder/'plan.json')
    terminal=read(folder/'summary.json')
    if terminal['plan_sha256']!=sha(folder/'plan.json') or terminal['roots']!=len(plan['roots']):
        raise ValueError('Construction is incomplete')
    jobs={}
    for group,entries in [('items',plan['roots']),('comparison',plan.get('comparison_roots',{}))]:
        for key in entries:
            p=folder/group/key/'result.json'
            decision=read(p)['decisions'][plan['variants'][0]]
            if decision and decision['decision']=='transfer':
                jobs[group+'/'+key]=sha(p)
    spec=dict(stage=stage,parent_plan=sha(folder/'plan.json'),jobs=jobs,critic=CRITIC,editor=EDITOR,
              model=pilot.MODEL,date=pilot.DATE,max_tokens=8192,
              critic_schema=DECISION,editor_schema=scope.RELATION_OUTPUT,runner_sha256=sha(Path(__file__)))
    freeze(folder/'publication_review/plan.json',spec)
    return spec


def worker(stage,gpu,keys):
    if not keys:
        return
    parent=build.ROOT/stage
    out=parent/'publication_review'
    spec=read(out/'plan.json')
    sources=build.corpus()
    signature=sha(out/'plan.json')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(pilot.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    service=out/'services'/str(gpu)
    service.mkdir(parents=True,exist_ok=True)
    with build.replica_service(service,gpu,18330+gpu,out/'STOP',signature,pilot.DATE) as url, \
            httpx.Client(trust_env=False) as client:
        def process(key):
            path=parent/key/'result.json'
            record=read(path)
            if sha(path)!=spec['jobs'][key]:
                raise ValueError('Candidate entry changed')
            origin=next(iter(record['decisions'].values()))
            dest=out/key
            calls={}
            def call(name,prompt,payload,schema,validator):
                body=pilot.make_body(prompt,payload,schema,spec['max_tokens'])
                token=pilot.vr.digest(body)
                pilot.one(dest/name,(token,body),client,url,tok,validator,out/'STOP')
                result=read(dest/name/'items'/token/'result.json')
                calls[name]=dict(key=token,output_sha256=sha(dest/name/'items'/token/'result.json'),
                                 raw_sha256=result['raw_sha256'],request_sha256=result['request_sha256'])
                return result.get('output')
            row=sources[record['source']]
            first=read(build.SOURCE/'experiences'/(row['id']+'.json'))['value']
            cause=next(c for c in first['semantic_audit']['key_errors'] if c['id']==record['cause'])
            critique=call('critic',spec['critic'],dict(public_problem=row['question'],public_context=row['context'],
                          student_answer_lines=list(enumerate(row['prediction'].splitlines(),1)),
                          original_allegation={k:cause[k] for k in ('message','line_start','line_end')},
                          historical_finding=origin['finding'],proposed_entry=origin['card']),DECISION,validate_decision)
            action=critique['decision'] if critique else 'content_failure'
            card=origin['card'] if action=='keep' else None
            if action=='revise':
                change=call('editor',spec['editor'],dict(proposed_entry=origin['card'],
                            criticism=q.mask_case_values(critique['reason'])),scope.RELATION_OUTPUT,scope.validate_relation)
                if change and change['entry']:
                    card=scope.relation_card(change['entry'])
                else:
                    action='withhold' if change else 'content_failure'
            freeze(dest/'review.json',dict(source=record['source'],cause=record['cause'],
                   candidate_sha256=spec['jobs'][key],action=action,card=card,
                   reason=critique['reason'] if critique else None,calls=calls))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(process,keys):
                pass



def run(stage,gpus):
    pilot.node.node()
    if len(set(gpus))!=len(gpus):
        raise ValueError('Repeated GPU')
    out=build.ROOT/stage/'publication_review'
    with pilot.final.base.r.run_lock(out/'active.lock'):
        spec=prepare(stage)
        if (out/'summary.json').exists():
            return
        signature=sha(out/'plan.json')
        pilot.final.base.runtime.wait_detached(out,signature)
        pending=[k for k in sorted(spec['jobs']) if not (out/k/'review.json').exists()]
        if pending:
            with multiprocessing.get_context('spawn').Pool(len(gpus)) as pool:
                pool.starmap(worker,[(stage,gpu,pending[i::len(gpus)]) for i,gpu in enumerate(gpus)])
        freeze(out/'summary.json',dict(plan_sha256=signature,
            results={k:sha(out/k/'review.json') for k in spec['jobs']}))


def verified(folder, original):
    result=read(folder/'review.json')
    answers={}
    for role, receipt in result['calls'].items():
        call=folder/role/'items'/receipt['key']
        if (sha(call/'request.json')!=receipt['request_sha256'] or sha(call/'raw.json')!=receipt['raw_sha256']
                or sha(call/'result.json')!=receipt['output_sha256']):
            raise ValueError('Publication review response changed')
        answers[role]=read(call/'result.json').get('output')
    critique=answers['critic']
    action=critique['decision'] if critique else 'content_failure'
    card=original if action=='keep' else None
    if action=='revise':
        revised=answers['editor']
        if revised and revised['entry']:
            card=scope.relation_card(revised['entry'])
        else:
            action='withhold' if revised else 'content_failure'
    if result['action']!=action or result['card']!=card:
        raise ValueError('Final card differs from the recorded 120B review')
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','confirm'))
    parser.add_argument('stage',choices=('library','full'))
    parser.add_argument('--gpus',type=int,nargs='+',choices=(4,5,6,7),default=[5,6,7])
    args=parser.parse_args()
    if args.action=='prepare': prepare(args.stage)
    elif args.action=='run': run(args.stage,args.gpus)
    else:
        folder=build.ROOT/args.stage/'publication_review'
        pilot.node.confirm(folder,sha(folder/'plan.json'))
