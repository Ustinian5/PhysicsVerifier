"""Prepare, execute or resume reference-guided construction for a frozen list of roots on node14."""
import argparse
from collections import Counter
from contextlib import ExitStack
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import fcntl
import multiprocessing
import os
import re
from pathlib import Path
from threading import Lock

import httpx
from rule_framework import construction_quality as common, scoped_experience as scope
from rule_framework.construction_arithmetic import receipts
from scripts import run_construction_quality_pilot as pilot
from scripts.construction_quality_report import freeze, read, sha
from scripts.reference_review_pool import replica_service

ROOT = pilot.ROOT/'scope_transfer'
SOURCE = pilot.ROOT.parent/'full_reference_units/construction'
GOLD_DATE = pilot.DATE
CARDS = (5,6,7)
DEV_AUDIT = (9,23,28,61,72,87,117,119)
STAGES = ('development','revision','qualification','relations','public_inputs','library','full')
VARIANTS = ('direct','distill','challenge')


def root_key(sid, eid):
    return pilot.vr.digest([sid,eid])


def corpus():
    rows = read(SOURCE/'inputs.json')
    source_plan = read(SOURCE/'plan.json')
    cfg = source_plan['configuration']
    delivery = read(SOURCE/'reference_delivery.json')
    excluded = read(SOURCE/'build_scope.json')
    failures = read(SOURCE/'generation_failures.json')
    digest = pilot.extraction.digest
    blocked = {sid for group in excluded['excluded'].values() for sid in group} | {x['id'] for x in failures}
    if (digest(cfg) != source_plan['configuration_sha256'] or digest(rows) != cfg['inputs_sha256']
            or delivery['configuration_sha256'] != source_plan['configuration_sha256']
            or delivery['inputs_sha256'] != cfg['inputs_sha256'] or delivery['reviewed'] != len(rows)
            or delivery['profile'] != pilot.extraction.REFERENCE_PROFILE
            or digest(excluded) != cfg['build_scope_sha256'] or digest(failures) != cfg['generation_failures_sha256']
            or [r['id'] for r in rows] != [sid for sid in excluded['registered'] if sid not in blocked]
            or len(rows)!=1952 or len({r['id'] for r in rows})!=len(rows)):
        raise ValueError('Expected the frozen complete-reference construction corpus')
    return {r['id']:r for r in rows}


def prepare(stage):
    rows = corpus()
    audited = read(ROOT/'audit/sources.json') if stage!='full' else []
    indexed = {}
    counts = Counter()
    cfg = read(SOURCE/'plan.json')['configuration']
    taxonomy = read(SOURCE/'taxonomy.json')
    for sid in rows:
        path = SOURCE/'experiences'/(sid+'.json')
        saved = pilot.extraction.review_one(SOURCE,rows[sid],taxonomy,cfg,None,None,saved_only=True)
        obj = saved['value']
        if not obj:
            counts['invalid'] += 1
            continue
        status = obj['semantic_audit']['status']
        counts[status] += 1
        if status!='error_found':
            continue
        for cause in obj['semantic_audit']['key_errors']:
            key = root_key(sid,cause['id'])
            if key in indexed:
                raise ValueError('Duplicate historical root')
            indexed[key] = dict(source=sid, cause=cause['id'], review_sha256=sha(path),
                                row_sha256=pilot.vr.digest(rows[sid]))
    if len(indexed)!=1490:
        raise ValueError('Historical source register changed')
    if stage in ('development','revision','qualification','relations'):
        prior = [r for r in read(pilot.ROOT/'cohort.json')['items'] if r['stage']=='dev']
        prior += read(pilot.ROOT/'confirmation_cohort.json')['items']
        chosen = [root_key(r['id'],r['root_id']) for r in prior]
        chosen.extend(root_key(audited[i]['id'],audited[i]['claim']['id']) for i in DEV_AUDIT)
        variants = list(VARIANTS)
        if stage!='development':
            compare=[r for r in read(pilot.ROOT/'cohort.json')['items'] if r['stage']=='hold']
            chosen.extend(root_key(r['id'],r['root_id']) for r in compare)
            variants=[{'revision':'separated','qualification':'calibrated','relations':'bounded'}[stage]]
    elif stage=='public_inputs':
        ids={a['id'] for a in audited}
        chosen=[k for k,v in indexed.items() if v['source'] in ids]
        variants=['public']
    else:
        selection = read(ROOT/'selection.json')
        if selection['development_plan_sha256'] != sha(ROOT/'development/plan.json'):
            raise ValueError('Selection is bound to a different development trial')
        variants = [selection['variant']]
        if variants[0] not in (*VARIANTS,'separated','calibrated','bounded','bounded_checked'):
            raise ValueError('Unknown construction method')
        if variants[0] in ('separated','calibrated','bounded','bounded_checked') and selection['revision_plan_sha256'] != sha(ROOT/'revision/plan.json'):
            raise ValueError('Revised prompts differ from selection')
        if variants==['calibrated'] and selection['qualification_plan_sha256'] != sha(ROOT/'qualification/plan.json'):
            raise ValueError('Trial prompts differ from selection')
        if variants[0] in ('bounded','bounded_checked') and selection['relations_plan_sha256'] != sha(ROOT/'relations/plan.json'):
            raise ValueError('Relation prompts differ from selection')
        if stage=='library':
            ids = {a['id'] for a in audited}
            chosen = [k for k,v in indexed.items() if v['source'] in ids]
        else:
            chosen = list(indexed)
    protocol = dict(public_prompt=common.FACT_PROMPT,draft_prompts=dict(direct=scope.DIRECT,distill=scope.DISTILL),
                    challenge_prompt=scope.CHALLENGE_PROMPT,date=GOLD_DATE,model=pilot.MODEL,max_tokens=8192,
                    schemas=dict(public=common.FACTS,draft=scope.OUTCOME,challenge=scope.CHALLENGE))
    if set(variants) & {'separated','calibrated','bounded','bounded_checked'}:
        protocol.update(witness_prompt=scope.WITNESS_PROMPT,compile_prompt=scope.COMPILE_PROMPT,
                        witness_schema=scope.WITNESS,compile_schema=scope.COMPILED)
    if 'calibrated' in variants:
        protocol.update(trial_prompt=scope.TRANSFER_TRIAL_PROMPT,trial_schema=scope.TRIAL_CARD,
                        application_prompt=common.APPLICATION_PROMPT,application_schema=common.BLIND)
    if variants[0] in ('bounded','bounded_checked'):
        prompt=scope.BOUNDED_RELATION_PROMPT if variants[0]=='bounded_checked' else scope.RELATION_PROMPT
        protocol.update(relation_prompt=prompt,relation_schema=scope.RELATION_OUTPUT,
                        active_calls=['public','distill','challenge','witness','relation'])
    plan = dict(stage=stage,roots={k:indexed[k] for k in sorted(chosen)},variants=variants,protocol=protocol,
                source_inputs_sha256=sha(SOURCE/'inputs.json'),source_scope_sha256=sha(SOURCE/'build_scope.json'),
                full_source_counts=dict(counts),registered_roots=len(indexed))
    if stage in ('library','full'):
        from rule_framework import construction_arithmetic
        plan['source_code_sha256']={Path(module.__file__).name:sha(Path(module.__file__))
                                    for module in (scope,common,construction_arithmetic,pilot)}
        plan['source_code_sha256'][Path(__file__).name]=sha(Path(__file__))
        plan['selection_sha256']=sha(ROOT/'selection.json')
        if stage=='library' and variants==['bounded_checked']:
            previous=read(ROOT/'relations/plan.json')['roots']
            plan['comparison_roots']={k:indexed[k] for k in previous
                if (read(ROOT/'relations/items'/k/'result.json')['decisions']['bounded'] or {}).get('decision')=='transfer'}
    freeze(ROOT/stage/'plan.json',plan)
    return plan


def evaluate_root(stage, key, item, variants, rows, cfg, client, tokenizer, service, group='items'):
    output = ROOT/stage/group/key
    row = rows[item['source']]
    source = SOURCE/'experiences'/(item['source']+'.json')
    if sha(source)!=item['review_sha256'] or pilot.vr.digest(row)!=item['row_sha256']:
        raise ValueError('Source identity changed')
    exp = read(source)['value']
    cause = next(e for e in exp['semantic_audit']['key_errors'] if e['id']==item['cause'])
    data = pilot.construction_input(dict(source=row,root=cause))
    stop = ROOT/stage/'STOP'
    calls = {}

    def call(name, prompt, value, schema, validator):
        body = pilot.make_body(prompt,value,schema,cfg['max_tokens'])
        digest = pilot.vr.digest(body)
        cache = ROOT/'cache/items'/digest
        cache.mkdir(parents=True,exist_ok=True)
        with (cache/'request.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if name=='public' and not (cache/'raw.json').exists():
                for old_stage in ('confirmation','hold','dev_e'):
                    old = pilot.ROOT/old_stage/'facts/items'/row['id']
                    if (old/'raw.json').is_file() and read(old/'request.json')==body:
                        if sha(old/'raw.json')!=read(old/'result.json')['raw_sha256']:
                            raise ValueError('Old public review changed')
                        os.link(old/'raw.json',cache/'raw.json')
                        freeze(cache/'reuse.json',dict(from_path=str(old),raw_sha256=sha(old/'raw.json')))
                        break
            url = '' if (cache/'raw.json').is_file() else service()
            pilot.one(ROOT/'cache',(digest,body),client,url,tokenizer,validator,stop)
            result = read(cache/'result.json')
        calls[name] = digest
        return result['output'] if result['state']=='ok' else None

    def draft(version):
        packet = data
        if version=='distill':
            public = call('public',cfg['public_prompt'],pilot.reconstruction_input(data),common.FACTS,'facts')
            if public is None:
                return None
            packet = dict(data,independent_review=public,numeric_evaluations=receipts(public['arithmetic'],equations=True))
        return call(version,cfg['draft_prompts'][version],packet,scope.OUTCOME,scope.validate_output)

    def challenged_review(base):
        selected = base
        if base and base['decision']=='transfer':
            public = read(ROOT/'cache/items'/calls['public']/'result.json')['output']
            value = dict(data,independent_review=public,numeric_evaluations=receipts(public['arithmetic'],equations=True),
                         proposed_finding=base['finding'],proposed_check=base['card'])
            challenged=call('challenge',cfg['challenge_prompt'],value,scope.CHALLENGE,
                            partial(scope.validate_output,challenge=True))
            if challenged is None:
                selected=None
            elif challenged['decision']=='withhold':
                selected=dict(decision='local_only',finding=base['finding'],card=None)
            elif challenged['decision']=='narrow':
                selected=dict(base,card=challenged['card'])
        return selected

    def witness():
        public=call('public',cfg['public_prompt'],pilot.reconstruction_input(data),common.FACTS,'facts')
        if public is None:
            return None
        steps=[s for s in re.split(r'\n+|(?<=[.!?])\s+',public['physical_check'].strip()) if s]
        packet=dict(data,independent_derivation=list(enumerate(steps,1)),
                    numeric_evaluations=receipts(public['arithmetic'],equations=True))
        return call('witness',cfg['witness_prompt'],packet,scope.WITNESS,partial(scope.validate_witness,steps=steps))

    def compile_card(verdict, variant):
        if verdict is None:
            return None
        if verdict['decision']!='supported':
            return dict(decision=verdict['decision'],finding=verdict['finding'],card=None)
        if variant in ('bounded','bounded_checked'):
            packet={k:verdict['principle'][k] for k in ('relation','prerequisites')}
            written=call('relation',cfg['relation_prompt'],packet,scope.RELATION_OUTPUT,scope.validate_relation)
            if written is None:
                return None
            entry=written['entry']
            return dict(decision='transfer' if entry else 'local_only',finding=verdict['finding'],
                        card=scope.relation_card(entry) if entry else None)
        if variant=='separated':
            compiled=call('compile',cfg['compile_prompt'],verdict['principle'],scope.COMPILED,scope.validate_output)
            return dict(compiled,finding=verdict['finding']) if compiled else None
        trial=call('trial',cfg['trial_prompt'],verdict['principle'],scope.TRIAL_CARD,scope.validate_trial)
        if trial is None:
            return None
        claim=data['claim_to_test']
        numbered=data['student_answer_lines']
        original=dict(problem=data['problem'],public_context=data['public_context'],complete_solution=numbered,
                      passage=numbered[claim['line_start']-1:claim['line_end']],historical_material=trial['card'])
        comparison=dict(problem=trial['comparison_problem'],passage=trial['comparison_passage'],
                        historical_material=trial['card'])
        outcomes=[call(name,cfg['application_prompt'],packet,common.BLIND,'blind')
                  for name,packet in [('source_application',original),('valid_application',comparison)]]
        if any(x is None for x in outcomes):
            return None
        passed=[x['decision'] for x in outcomes]==['violation','consistent']
        return dict(decision='transfer' if passed else 'local_only',finding=verdict['finding'],
                    card=trial['card'] if passed else None)

    decisions={}
    for variant in variants:
        if variant=='public':
            outcome=call('public',cfg['public_prompt'],pilot.reconstruction_input(data),common.FACTS,'facts')
            decisions[variant]={'decision':'recorded'} if outcome is not None else None
        elif variant in ('direct','distill'):
            decisions[variant]=draft(variant)
        elif variant=='separated':
            decisions[variant]=compile_card(witness(),variant)
        else:
            first=decisions['distill'] if 'distill' in decisions else draft('distill')
            selected=challenged_review(first)
            if variant in ('calibrated','bounded','bounded_checked') and selected and selected['decision']=='transfer':
                selected=compile_card(witness(),variant)
            decisions[variant]=selected
    record=dict(source=item['source'],cause=item['cause'],topic=exp['topic_guess'],type=cause['type'],
                decisions=decisions,calls=calls)
    freeze(output/'result.json',record)


def devices(stage):
    if stage=='public_inputs':
        return (4,)
    return (4,5,6) if stage=='revision' else CARDS


def worker(stage,lane):
    from transformers import AutoTokenizer
    folder=ROOT/stage
    plan=read(folder/'plan.json')
    gpus=devices(stage)
    jobs=[(group,k,entries[k]) for group,entries in [('comparison',plan.get('comparison_roots',{})),
                                                       ('items',plan['roots'])]
          for k in sorted(entries)[lane::len(gpus)]]
    gpu=gpus[lane]
    dest=folder/'services'/str(gpu)
    dest.mkdir(parents=True,exist_ok=True)
    tokenizer=AutoTokenizer.from_pretrained(pilot.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    rows=corpus()
    with ExitStack() as stack, httpx.Client(trust_env=False) as client:
        url=None
        start_lock=Lock()
        def service():
            nonlocal url
            with start_lock:
                if url is None:
                    url=stack.enter_context(replica_service(dest,gpu,18330+gpu,folder/'STOP',sha(folder/'plan.json'),GOLD_DATE))
            return url

        def process(job):
            group,key,root=job
            if (folder/'STOP').exists():
                raise RuntimeError('Stop requested')
            if not (folder/group/key/'result.json').is_file():
                evaluate_root(stage,key,root,plan['variants'],rows,plan['protocol'],client,tokenizer,service,group)
        with ThreadPoolExecutor(max_workers=1 if stage == 'development' else 4) as requests:
            for _ in requests.map(process,jobs):
                pass


def run(stage):
    pilot.node.node()
    folder=ROOT/stage
    with pilot.final.base.r.run_lock(folder/'active.lock'):
        plan=prepare(stage)
        if (folder/'summary.json').is_file():
            return
        pilot.final.base.runtime.wait_detached(folder,sha(folder/'plan.json'))
        count=len(devices(stage))
        with multiprocessing.get_context('spawn').Pool(count) as workers:
            workers.starmap(worker,[(stage,i) for i in range(count)])
        records=[read(folder/'items'/k/'result.json') for k in plan['roots']]
        tally={v:dict(Counter(r['decisions'][v]['decision'] if r['decisions'][v] else 'content_failure'
                              for r in records)) for v in plan['variants']}
        freeze(folder/'summary.json',dict(plan_sha256=sha(folder/'plan.json'),roots=len(records),counts=tally))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','confirm'])
    parser.add_argument('stage',choices=STAGES)
    args=parser.parse_args()
    if args.action=='prepare':
        p=prepare(args.stage)
        print(len(p['roots']),p['variants'])
    elif args.action=='confirm':
        pilot.node.confirm(ROOT/args.stage,sha(ROOT/args.stage/'plan.json'))
    else:
        run(args.stage)
