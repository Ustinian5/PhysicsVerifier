"""Paired four-arm step readout of a separately constructed historical library on node14."""
import argparse
import hashlib
import multiprocessing
from pathlib import Path

import httpx
from scripts import full_reference_evaluation as paired, run_scoped_construction as build
from scripts import run_rag_context_ablation as check_recovery
from scripts import run_step_line_judge as judge
from scripts import reference_rag_replay as replay, run_reference_rag_priority as prior
from scripts.construction_quality_report import freeze, read, sha

step, base, node = replay.step, replay.base, build.pilot.node
OUT = build.ROOT/'readout32'
MATERIALS = build.ROOT/'library/materials'
HISTORY = judge.WORK/'step_formal'
ARMS = ('case_rag','flat_skills','rule_tree')


def prepare():
    registered = read(OUT/'cohort.json')
    old = read(HISTORY/'plan.json')
    c = old['configuration']
    ordered = c['sample_ids']
    ids = sorted(ordered,key=lambda sid: hashlib.sha256((registered['seed']+'|'+sid).encode()).digest())[:32]
    selected = [sid for sid in ordered if sid in ids]
    if (selected != registered['sample_ids'] or registered['source_plan_sha256'] != sha(HISTORY/'plan.json')
            or sha(HISTORY/'plan.json')!=paired.STEP_PLAN or len(set(ordered))!=99):
        raise ValueError('Different preregistered blind cohort')
    release=read(MATERIALS/'release.json')
    for name, digest in release['files'].items():
        if sha(MATERIALS/(name+'.json'))!=digest:
            raise ValueError('Published material changed')
    cfg={k:c[k] for k in replay.CONDITIONS}
    cfg.update(arms=c['arms'],prepare_arms=list(ARMS),sample_ids=selected,
               cohort={'evaluated_questions':len(selected),'parent':c['cohort']},
               parent_step_plan_sha256=paired.STEP_PLAN,material_release_sha256=sha(MATERIALS/'release.json'),
               selection_sha256=sha(OUT/'cohort.json'),human_gold=False)
    if c['online_reference_visible'] or cfg['reference_token_cap']!=8192 or cfg['max_items']!=6:
        raise ValueError('Different online protocol')
    plan=dict(configuration=cfg,configuration_sha256=step.vr.digest(cfg))
    freeze(OUT/'plan.json',plan)
    # The archived exporter authenticates all query prefixes. The checker consumes only registered IDs.
    for arm in ARMS:
        root=OUT/'arms'/arm
        paired.link_frozen(root/'inputs.json',HISTORY/'inputs.json')
        paired.step_prefixes(root,HISTORY,old)
        (root/'formal'/arm).mkdir(parents=True,exist_ok=True)
        paired.link_frozen(OUT/'formal'/arm,root/'formal'/arm)
    return plan


def check_arm(arm,phase):
    root=OUT/'arms'/arm
    cfg=read(OUT/'plan.json')
    c=cfg['configuration']
    tok=prior.tokenizer()
    cls,name={'case_rag':(base.p.FlatMemory,'cases'),'flat_skills':(base.p.FlatMemory,'skills'),
              'rule_tree':(base.p.TreeMemory,'catalog')}[arm]
    memory=cls(read(MATERIALS/(name+'.json')))
    rows=c['controls'] if phase=='controls' else [r for r in read(root/'inputs.json') if r['id'] in c['sample_ids']]
    if len(rows)!=(6 if phase=='controls' else 32):
        raise ValueError('Different step population')
    records=[]
    with httpx.Client(trust_env=False) as client, step.a.configured(root,tok), \
            replay.step_check_format.checks(root,dict(phase=None,group=None,id=None),None):
        for row in rows:
            if (OUT/'STOP').exists():
                raise RuntimeError('Stop requested')
            path=base.path_for(root,phase,arm,row)
            try:
                result=step.check_published(root,row,phase,arm,memory,cfg,tok,client)
            except ValueError:
                if phase!='formal' or not path.is_file():
                    raise
                result=check_recovery.retained_invalid_diagnosis(path,cfg)
            step.verify_blind_delivery(root,phase,row,arm,memory,tok,result)
            if phase=='controls' and not (base.runtime.healthy_result(result) and result['protocol_audit']['passed']):
                raise ValueError('Engineering control failed: '+arm+'/'+row['id'])
            packet=read(path.parent/'reference_packet.json')['packet']['retrieval']
            records.append(dict(id=row['id'],result_sha256=sha(path),status=result['status'],
                                failure_stage=result.get('failure_stage'),provided=packet['provided_complete_ids'],
                                material_tokens=packet['reference_tokens']))
            step.vr.atomic(root/'progress.json',dict(phase=phase,processed=len(records),count=len(rows)))
    freeze(root/(phase+'_receipt.json'),records)


def publication(plan):
    rows, results, _, reference = judge.publication(judge.WORK/'step_pure')
    chosen=plan['configuration']['sample_ids']
    rows=[r for r in rows if r['id'] in chosen]
    if [r['id'] for r in rows]!=chosen:
        raise ValueError('Blind and judge populations differ')
    results={key:value for key,value in results.items() if key[0] in chosen}
    judge.reuse.add_knowledge_checks(OUT,plan,rows,results)
    coverage=dict(evaluated_questions=len(rows),evaluated_active_roots=sum(len(r['gt']) for r in rows))
    return rows,results,coverage,dict(reference,arms=plan['configuration']['arms'],checker_plan_sha256=sha(OUT/'plan.json'))


def judge_shard(entries):
    tok=prior.tokenizer()
    cfg=judge.contract()
    endpoint=read(OUT/'plan.json')['configuration']['api_base']
    with httpx.Client(trust_env=False) as client:
        for key,row,messages in entries:
            if (OUT/'STOP').exists():
                raise RuntimeError('Stop requested')
            judge.request(OUT/'judge_shared',key,row,messages,cfg,endpoint,client,tok)


def score(plan, *, inference=False):
    data=publication(plan)
    rows,results,coverage,source=data
    local=OUT/'judge_shared'
    folder=OUT/'judge'
    cfg,released,jobs=judge.bind(folder,data,local)
    pure_keys={key for b in released['bindings'] if b['arm']=='pure' for key in b['keys']}
    missing=[]
    for key,(row,messages) in jobs.items():
        old=judge.ROOT/'judgments'/key
        if (old/'result.json').is_file():
            paired.link_frozen(local/'judgments'/key,old)
        elif key in pure_keys:
            raise ValueError('Missing frozen pure judgment')
        elif not (local/'judgments'/key/'result.json').exists():
            missing.append((key,row,messages))
    if missing and inference:
        count=min(4,len(missing))
        with multiprocessing.get_context('spawn').Pool(count) as workers:
            workers.map(judge_shard,[missing[i::count] for i in range(count)])
    measured=judge.evaluate(folder,data,local)
    byid={r['id']:r for r in rows}
    raw=read(folder/'decisions.json')
    details={a:[] for a in source['arms']}
    groups={a:[] for a in details}
    changes=[]
    for b in released['bindings']:
        row=byid[b['id']]
        decisions=[]
        for key in b['keys']:
            val=raw[key]
            if val['location_status']=='content_failure' and not row['roots']:
                saved=judge.request(local,key,row,jobs[key][1],cfg,plan['configuration']['api_base'],None,None)
                amendment=prior.amended.revise_empty_root(row,saved,local/'judgments'/key)
                if amendment:
                    val=amendment
                    changes.append(dict(id=row['id'],arm=b['arm'],key=key))
            decisions.append(val)
        groups[b['arm']].extend(decisions)
        details[b['arm']].append(judge.reuse.location.score_row(row,results[row['id'],b['arm']],
                  [v['effective_decision'] for v in decisions],[v['span'] for v in decisions]))
    counts={a:judge.counts(v) for a,v in groups.items()}
    pure=read(judge.ROOT/'pure/details.json')['pure']
    if details['pure']!=[r for r in pure if r['id'] in byid]:
        raise ValueError('Pure baseline differs from its frozen one-pass score')
    hits={a:prior.matched_roots(v) for a,v in details.items()}
    changes_by_arm={a:dict(gained=[list(k) for k in sorted(hits[a]-hits['pure'])],
                           lost=[list(k) for k in sorted(hits['pure']-hits[a])]) for a in ARMS}
    delivery={}
    for arm in ARMS:
        checks=read(OUT/'arms'/arm/'formal_receipt.json')
        delivery[arm]=dict(questions_with_material=sum(bool(v['provided']) for v in checks),
                           complete_items=sum(len(v['provided']) for v in checks),
                           preparation_failures=sum(v['failure_stage']=='prepare' for v in checks))
    freeze(OUT/'details.json',details)
    freeze(OUT/'comparison.json',dict(coverage=coverage,source=source,first_pass=counts,
           accepted={a:v['technical_failure_rate'] is not None and v['technical_failure_rate']<=.05 for a,v in counts.items()},
           scores={a:judge.judge.match.summarize(v) for a,v in details.items()},
           versus_pure={a:prior.paired_f1(details['pure'],details[a]) for a in ARMS},
           raw_first_pass=measured['first_pass'],empty_root_amendments=changes,delivery=delivery,
           changes_in_matched_roots=changes_by_arm,
           reused_pure_decisions=len(pure_keys),human_gold=False,formal_release=False))


def run():
    node.node()
    with base.r.run_lock(OUT/'active.lock'):
        plan=prepare()
        if (OUT/'comparison.json').exists():
            return
        sig=plan['configuration_sha256']
        base.runtime.wait_detached(OUT,sig)
        with node.service(OUT,4,OUT/'STOP',sig,fixed_date=plan['configuration']['fixed_harmony_date']) as endpoint:
            if endpoint!=plan['configuration']['api_base']:
                raise ValueError('Unexpected checker service')
            with multiprocessing.get_context('spawn').Pool(len(ARMS)) as workers:
                for phase in ('controls','formal'):
                    workers.starmap(check_arm,[(a,phase) for a in ARMS])
                    freeze(OUT/(phase+'_receipt.json'),{a:sha(OUT/'arms'/a/(phase+'_receipt.json')) for a in ARMS})
            score(plan,inference=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','confirm','replay'))
    action=parser.parse_args().action
    if action=='prepare': prepare()
    elif action=='confirm': node.confirm(OUT,read(OUT/'plan.json')['configuration_sha256'])
    elif action=='replay': score(prepare())
    else: run()
