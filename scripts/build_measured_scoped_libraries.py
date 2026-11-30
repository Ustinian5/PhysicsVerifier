"""Check applicability and compare the student's actual observable before publishing a shared error."""
import argparse
import multiprocessing
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from threading import Lock

import httpx
from scripts import compare_scoped_observables as observable, review_scoped_publication as review
from scripts import release_scoped_libraries as release
from scripts.construction_quality_report import freeze, read, sha

build, pilot = review.build, review.pilot
STUDIES={'confirmation':'measured_confirmation','full':'measured_full','pilot':'measured_pilot'}
ORIGINAL_RUNNER_SHA='75910cad8e4f4de28de4828ee91850498e62ebe56a33828ff71db5dbfd7aefc3'


def prepare(study):
    full=build.prepare('full')
    selected=build.ROOT/'audit/confirmation_sources.json'
    criterion=build.ROOT/'audit/measured_criterion.json'
    if read(criterion)['source_sha256']!=sha(selected):
        raise ValueError('Different qualification cohort')
    if study=='confirmation':
        records=read(selected)['items']
        if len(records)!=60 or len({r['family'] for r in records})!=60:
            raise ValueError('Expected sixty distinct historical families')
        ids={r['id'] for r in records}
    elif study=='pilot':
        ids={r['id'] for r in read(build.ROOT/'audit/sources.json')}
    else:
        ids={v['source'] for v in full['roots'].values()}
    roots={k:v for k,v in full['roots'].items() if v['source'] in ids}
    if {v['source'] for v in roots.values()}!=ids:
        raise ValueError('Incomplete historical source register')
    spec=dict(study=study,roots=roots,variants=full['variants'],protocol=full['protocol'],
              full_plan_sha256=sha(build.ROOT/'full/plan.json'),scope_sha256=full['source_scope_sha256'],
              decision_criterion=sha(criterion),critic=review.CRITIC,critic_schema=review.DECISION,
              observable=observable.PROMPT,observable_schema=observable.SCHEMA,
              implementation={p.name:sha(p) for p in (Path(__file__),Path(review.__file__),Path(observable.__file__))})
    folder=build.ROOT/STUDIES[study]
    path=folder/'plan.json'
    if (folder/'summary.json').exists():
        previous=read(path)
        if read(folder/'summary.json')['plan_sha256']!=sha(path):
            raise ValueError('Completed study differs from its execution plan')
        # A completed receipt describes the launcher actually used. All model,
        # implementation dependency and input hashes are still compared below.
        if previous['implementation'][Path(__file__).name]==ORIGINAL_RUNNER_SHA:
            spec['implementation'][Path(__file__).name]=ORIGINAL_RUNNER_SHA
    freeze(path,spec)
    return spec


def admitted(critic, comparison):
    return bool(critic and critic['decision']=='keep' and comparison and comparison['comparison']=='contradiction')


def pilot_record(path, original):
    historical=read(original)
    freeze(path,historical)
    # The renderer encodes dictionary order into the user message. Even an
    # existing semantically identical mirror can have alphabetized card fields.
    return historical


def worker(study,lane):
    from transformers import AutoTokenizer
    stage=STUDIES[study]
    folder=build.ROOT/stage
    spec=read(folder/'plan.json')
    rows=build.corpus()
    gpu=build.CARDS[lane]
    model=pilot.node.host.HOT/'models/gpt-oss-120b'
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    service_dir=folder/'services'/str(gpu)
    service_dir.mkdir(parents=True,exist_ok=True)
    mutex=Lock()
    with ExitStack() as stack,httpx.Client(trust_env=False) as client:
        endpoint=None
        def service():
            nonlocal endpoint
            with mutex:
                if endpoint is None:
                    endpoint=stack.enter_context(build.replica_service(service_dir,gpu,18330+gpu,
                                             folder/'STOP',sha(folder/'plan.json'),pilot.DATE))
            return endpoint
        def process(key):
            item=folder/'items'/key
            p=item/'result.json'
            root=spec['roots'][key]
            if study=='pilot':
                base=pilot_record(p,build.ROOT/'library/items'/key/'result.json')
            else:
                if not p.is_file():
                    build.evaluate_root(stage,key,root,spec['variants'],rows,spec['protocol'],client,tokenizer,service)
                base=read(p)
            if (base['source'],base['cause'])!=(root['source'],root['cause']):
                raise ValueError('Root identity changed')
            value=base['decisions'][spec['variants'][0]]
            outcome=item/'decision.json'
            if outcome.is_file(): return
            calls={}
            critic=comparison=None
            if value and value['decision']=='transfer':
                row=rows[base['source']]
                cause=next(i for i in read(build.SOURCE/'experiences'/(row['id']+'.json'))['value']['semantic_audit']['key_errors']
                           if i['id']==base['cause'])
                lines=list(enumerate(row['prediction'].splitlines(),1))
                def call(role,packet,validator,old):
                    body=pilot.make_body(spec[role],packet,spec[role+'_schema'],spec['protocol']['max_tokens'])
                    token=pilot.vr.digest(body)
                    dest=item/role
                    directory=dest/'items'/token
                    if study=='pilot' and not (directory/'raw.json').exists():
                        previous=old/'items'/token
                        if (read(previous/'request.json')!=body or
                                sha(previous/'raw.json')!=read(previous/'result.json')['raw_sha256']):
                            raise ValueError('Pilot comparison cannot be replayed from this source')
                        directory.mkdir(parents=True,exist_ok=True)
                        (directory/'raw.json').hardlink_to(previous/'raw.json')
                    pilot.one(dest,(token,body),client,'' if (directory/'raw.json').is_file() else service(),
                              tokenizer,validator,folder/'STOP')
                    result=directory/'result.json'
                    calls[role]=dict(key=token,result=sha(result))
                    return read(result).get('output')
                critic=call('critic',dict(public_problem=row['question'],public_context=row['context'],
                         student_answer_lines=lines,original_allegation={k:cause[k] for k in ('message','line_start','line_end')},
                         historical_finding=value['finding'],proposed_entry=value['card']),review.validate_decision,
                         build.ROOT/'library/publication_review/items'/key/'critic')
                if critic and critic['decision']=='keep':
                    packet=dict(public_question=row['question'],public_context=row['context'],student_solution=lines,
                                highlighted_lines=[cause['line_start'],cause['line_end']],proposed_entry=value['card'])
                    comparison=call('observable',packet,partial(observable.prior.validate,spec['observable_schema']),
                                    build.ROOT/'library/observable/items'/key)
            freeze(outcome,dict(base_sha256=sha(p),admitted=admitted(critic,comparison),calls=calls))
        jobs=sorted(spec['roots'])[lane::len(build.CARDS)]
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(process,jobs): pass


def run(study):
    pilot.node.node()
    folder=build.ROOT/STUDIES[study]
    with pilot.final.base.r.run_lock(folder/'active.lock'):
        plan=prepare(study)
        if (folder/'summary.json').exists(): return
        pilot.final.base.runtime.wait_detached(folder,sha(folder/'plan.json'))
        with multiprocessing.get_context('spawn').Pool(len(build.CARDS)) as pool:
            pool.starmap(worker,[(study,i) for i in range(len(build.CARDS))])
        results={k:sha(folder/'items'/k/'decision.json') for k in plan['roots']}
        freeze(folder/'summary.json',dict(plan_sha256=sha(folder/'plan.json'),results=results))


def publish(study):
    folder=build.ROOT/STUDIES[study]
    spec=prepare(study); summary=read(folder/'summary.json')
    if summary['plan_sha256']!=sha(folder/'plan.json') or set(summary['results'])!=set(spec['roots']):
        raise ValueError('Incomplete construction')
    approved=[]; status=Counter()
    for key,source in spec['roots'].items():
        item=folder/'items'/key
        p=item/'result.json'
        base=read(p); value=base['decisions'][spec['variants'][0]]
        receipt=read(item/'decision.json')
        if (receipt['base_sha256']!=sha(p) or sha(item/'decision.json')!=summary['results'][key]
                or (base['source'],base['cause'])!=(source['source'],source['cause'])):
            raise ValueError('Source or publication decision changed')
        responses={}
        for stage,digest in base['calls'].items():
            d=build.ROOT/'cache/items'/digest;packet=read(d/'result.json')
            if (pilot.vr.digest(read(d/'request.json'))!=digest or sha(d/'request.json')!=packet['request_sha256']
                    or sha(d/'raw.json')!=packet['raw_sha256']):
                raise ValueError('Historical model evidence changed')
            responses[stage]=packet.get('output')
        checks={}
        for role,trace in receipt['calls'].items():
            d=item/role/'items'/trace['key']; rr=read(d/'result.json')
            if (sha(d/'result.json')!=trace['result'] or rr['raw_sha256']!=sha(d/'raw.json') or
                    rr['request_sha256']!=sha(d/'request.json') or pilot.vr.digest(read(d/'request.json'))!=trace['key']):
                raise ValueError('The rendered entry or public comparison changed')
            checks[role]=rr.get('output')
        decision=admitted(checks.get('critic'),checks.get('observable'))
        if decision!=receipt['admitted']:raise ValueError('Publication differs from the two independent operations')
        status[value['decision'] if value else 'content_failure']+=1
        if decision:
            if (value['decision']!='transfer' or responses['challenge']['decision']=='withhold' or
                    responses['witness']['decision']!='supported' or value['finding']!=responses['witness']['finding'] or
                    value['card']!=build.scope.relation_card(responses['relation']['entry'])):
                raise ValueError('Transferable relation differs from its historical evidence')
            approved.append((key,dict(base,decision=value),summary['results'][key]))
    views=release.materialize(build.corpus(),read(build.SOURCE/'taxonomy.json'),approved)
    out=folder/'materials'; hits=release.isolation(views)
    freeze(out/'isolation.json',dict(findings=hits,scope_sha256=spec['scope_sha256']))
    if hits: raise ValueError('A derived material matches a held-out question')
    for name,data in views.items(): freeze(out/(name+'.json'),data)
    freeze(out/'release.json',dict(study=study,files={n:sha(out/(n+'.json')) for n in (*views,'isolation')},
           plan_sha256=sha(folder/'plan.json'),reviewed_sources=len({r['source'] for r in spec['roots'].values()}),
           reviewed_roots=len(spec['roots']),construction_candidates=status['transfer'],
           admitted_cases=len(views['cases']),admitted_roots=len(approved),human_gold=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','confirm','publish'))
    parser.add_argument('study',choices=tuple(STUDIES));args=parser.parse_args()
    if args.action=='prepare': prepare(args.study)
    elif args.action=='publish': publish(args.study)
    elif args.action=='run': run(args.study)
    else:
        d=build.ROOT/STUDIES[args.study];pilot.node.confirm(d,sha(d/'plan.json'))
