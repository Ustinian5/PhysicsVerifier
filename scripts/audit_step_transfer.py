"""Freeze disjoint step-pilot families and expose the historical material actually read by checkers."""
import importlib.util
import json
from collections import Counter
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from scripts import pilot_step_supplement_veto as old
from scripts import run_final_exam_reference as source
from rule_framework.verifier_english import review_text
from rule_framework.organization_bench99 import FamilyScreen

p=old.pilot
vr,write,require=p.vr,p.final.immutable,p.final.require
OUT=p.archive.BASE/'step_transfer_pilot'
SALT='step-transfer-split-20261130'


def families():
    settings=p.archive.family
    fp=settings.original.RESULTS/settings.FAMILIES
    require(vr.sha(fp)==settings.FAMILIES_SHA,'Different family registry')
    ids={source.question_key(r['question']):r['id'] for r in vr.read(settings.original.RESULTS/'source_question_inventory.json')['questions']}
    fam={s:g['id'] for g in vr.read(fp)['components'] for s in g['members']}
    return ids,fam


def cohorts():
    public=vr.read(old.SOURCE/'inputs.json')
    allowed=set(vr.read(old.SOURCE/'plan.json')['configuration']['sample_ids'])
    public=[r for r in public if r['id'] in allowed]
    # The construction-side family registry intentionally excludes the held-out step benchmark.
    # Apply its established lexical/embedded screen within the step benchmark itself.
    registry=FamilyScreen(public)
    related={r['id']:{m['heldout_id'] for m in registry.matches(r) if m['heldout_id'] in allowed} for r in public}
    for key,members in list(related.items()):
        for other in list(members):
            related[other].add(key)
    fam={}
    for key in related:
        if key in fam:
            continue
        found={key}
        pending=[key]
        while pending:
            fresh=related[pending.pop()]-found
            found.update(fresh)
            pending.extend(fresh)
        fam.update(dict.fromkeys(found,vr.digest(sorted(found))))
    unique={}
    for row in sorted(public,key=lambda r:vr.digest([SALT,r['id']])):
        if row['id'] not in allowed or p.SENSITIVE.search(p.wire.compact(row)):
            continue
        family=fam[row['id']]
        unique.setdefault(family,row)
    ordered=sorted(unique.items(),key=lambda v:len(v[1]['prediction']))
    bins=[ordered[i*len(ordered)//4:(i+1)*len(ordered)//4] for i in range(4)]
    for split in bins:
        split.sort(key=lambda pair:vr.digest([SALT,pair[0]]))
    interleaved=[item for i in range(max(map(len,bins))) for subset in bins for item in subset[i:i+1]]
    require(len(interleaved)>=88,'Insufficient distinct safe step families')
    design={}
    for name,subset in [('audit',interleaved[:40]),('development',interleaved[40:52]),('confirmation',interleaved[52:88])]:
        design[name]=[dict(id=r['id'],family=f,public_sha256=vr.digest(r)) for f,r in subset]
    write(OUT/'cohorts.json',dict(salt=SALT,selection='Public response-length quartiles, hashed family order, one answer per family.',
          eligible_families=len(unique),splits=design,source_inputs_sha256=vr.sha(old.SOURCE/'inputs.json')))
    return design


def legacy():
    path=p.archive.BASE/'optional_knowledge_replay/replay.py'
    receipt=vr.read(path.with_name('summary.json'))
    require(vr.sha(path)==receipt['script_sha256'],'Wrong archived scorer')
    spec=importlib.util.spec_from_file_location('published_union',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod,receipt


def substance(arm, item):
    if arm=='case_rag':
        audit=json.loads(review_text(item['text']))
        return [{'message':e['message'],'correction':e['correction']} for e in audit.get('key_errors',[])]
    if arm=='rule_tree':
        rule=json.loads(item['text'])
        return {k:rule[k] for k in ('trigger','check_logic')}
    return item['text']


def root_changes(details):
    roots={arm:{(row['id'],m['root_id']) for row in rows for m in row['matches']}
           for arm,rows in details.items()}
    return {arm:dict(added_vs_pure=len(ids-roots['pure']),lost_vs_pure=len(roots['pure']-ids),
                     added_vs_empty=len(ids-roots['empty']),lost_vs_empty=len(roots['empty']-ids))
            for arm,ids in roots.items()}


def run():
    split=cohorts()
    rows,pred=old.originals()
    mod,receipt=legacy()
    released=p.policy.release.replay_step(old.SOURCE,include_details=True)
    step_result=vr.read(old.SOURCE/'label_only_release.json')['step']
    require(released['details_sha256']==step_result['details_sha256'],'Archived detailed scores changed')
    target=receipt['label_only_step']
    expected={arm:old.step.judge.match.summarize(released['details'][arm]) for arm in ('pure',*p.policy.ARMS)}
    new=mod.step_replay(old.SOURCE,expected)
    require(new==target,'Original full-cohort publication or score changed')
    write(OUT/'baseline.json',dict(questions=99,roots=163,release_sha256=vr.sha(old.SOURCE/'label_only_release.json'),
          full_replay_sha256=vr.digest(new),scores={k:v for k,v in new['scores'].items() if 'only_when_empty' not in k}))
    detail={a:{r['id']:r for r in rs} for a,rs in released['details'].items()}
    documents={}
    targets=[]
    for item in split['audit']:
        sid=item['id']
        row=rows[sid]
        arms={}
        for arm in p.policy.ARMS:
            path=Path(pred[sid,arm]['source'])
            rec=vr.read(path)
            require(vr.sha(path)==target['source_sha256'][sid][arm],'Wrong checker result')
            request=path.parent/'turn_02/request.json'
            materials=[]
            request_sha=None
            if request.is_file():
                raw=vr.read(request)
                body=raw['request']
                require(raw['request_sha256']==p.final.base.r.sha256_value(body),'Archived request drift')
                payload=json.JSONDecoder().raw_decode(body['messages'][-1]['content'])[0]
                materials=payload['Reference material']
                require([m['id'] for m in materials]==rec['retrieval']['provided_complete_ids'],'Material order changed')
                request_sha=vr.sha(request)
            accessible=[]
            for m in materials:
                if p.SENSITIVE.search(p.wire.compact(m)):
                    continue
                key=m['id']
                d=dict(arm=arm,id=key,title=m['title'],text_sha256=vr.digest(m['text']),content=substance(arm,m))
                require(documents.get(key,d)==d,'Inconsistent repeated material')
                documents[key]=d
                accessible.append(key)
            arms[arm]=dict(sent=len(materials),ids=accessible,request_sha256=request_sha,
                reported=[d['message'] for d in rec['diagnostics']],hits=[m['root_id'] for m in detail[arm][sid]['matches']])
        targets.append(dict(id=sid,question=row['question'],roots=row['roots'],pure_hits=[m['root_id'] for m in detail['pure'][sid]['matches']],arms=arms))
    write(OUT/'material_audit.json',dict(cohort_sha256=vr.sha(OUT/'cohorts.json'),questions=targets,materials=documents))


def audit_pilot():
    """Rebuild both releases from the saved wire responses, without a model endpoint."""
    from types import SimpleNamespace
    from unittest.mock import patch
    from transformers import AutoTokenizer
    from scripts import pilot_step_transfer as trial, score_step_transfer as scorer
    from scripts import run_scoped_construction as historical

    p.node.node()
    spec=vr.read(trial.PLAN)
    require(spec['files']=={f.name:vr.sha(f) for f in trial.CODE},'Changed run or scoring code')
    tokenizer=AutoTokenizer.from_pretrained(p.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    ctx=SimpleNamespace(tokenizer=tokenizer,client=None,url='')
    public,catalog=vr.read(OUT/'public.json'),vr.read(OUT/'catalog.json')
    require(all(set(v)=={'question','id','context','prediction','earlier'} for v in public.values()),
            'Unexpected benchmark field in the public inputs')
    public_registry=FamilyScreen(list(public.values()))
    source_rows=historical.corpus()
    conflicts=[(k,c) for k in catalog for c in public_registry.matches(source_rows[k]) if c['heldout_id'] in public]
    require(not conflicts,'Candidate source matched an evaluated target')
    stages,all_sources,all_requested={},set(),set()

    def no_model():
        raise ValueError('Offline replay lacks a saved judge response')

    for stage in ('development','confirmation'):
        folder=OUT/stage
        require((OUT/'workers'/stage/'completed.json').is_file(),'Wait for worker completion')
        with patch.object(p.wire,'DATE',p.node.CHECK_DATE):
            trial.generate(stage,ctx)
        scorer.run(stage,'http://127.0.0.1:'+str(spec['scheduling'][stage+'_port'])+'/v1',no_model)
        cards=vr.read(folder/'cards.json')
        all_requested.update(cards)
        for k,c in cards.items():
            if c['kept']:
                require(c['peer'] and catalog[k]['family']!=catalog[c['peer']]['family'],'Contrasting sources not independent')
                all_sources.update([k,c['peer']])
        outlines=vr.read(folder/'checkpoints.json')
        publication=vr.read(folder/'publication.json')['questions']
        details=vr.read(folder/'details.json')
        projections={}
        for arm in trial.ARMS:
            rows=[q[arm] for q in publication.values()]
            paired={r['id']:r for r in details[arm]}
            controls={r['id']:r for r in details['empty']}
            positives,negatives=0,0
            for sid,row in paired.items():
                if publication[sid][arm]['materials']:
                    diff=row['hits']-controls[sid]['hits']
                    positives+=max(0,diff)
                    negatives+=max(0,-diff)
                else:
                    require(publication[sid][arm]['call']==publication[sid]['empty']['call'],
                            'The empty packet did not reuse the identical blind request')
            projections[arm]=dict(questions_with_material=sum(bool(r['materials']) for r in rows),
                delivered=sum(len(r['materials']) for r in rows),check_states=dict(Counter(r['status'] for r in rows)),
                extra_published=sum(len(r['diagnoses']) for r in rows),invalid_ranges=sum(len(r['rejected']) for r in rows),
                net_root_gains_on_better_questions_vs_empty=positives,net_root_losses_on_worse_questions_vs_empty=negatives)
        unique_calls={r['call'] for arms in publication.values() for r in arms.values()}
        services=[vr.read(file) for file in (OUT/'workers'/stage).glob('service_run_*/release.json')]
        require(services and all(not any(d['gauges'].values()) and not d['port_listeners']
                and not d['owned_gpu_pids'] and not d['session_workers'] for d in services),'Pilot service still active')
        states=Counter('kept' if c['kept'] else 'incomplete_keep' if c['output'].get('status')=='keep'
                       else c['output'].get('status',c['status']) for c in cards.values())
        stages[stage]=dict(questions=len(publication),outline_rescue_attempts=sum('first_length_key' in v for v in outlines.values()),
            remaining_outline_failures=sum(not v['output'].get('checkpoints') for v in outlines.values()),cards=dict(states),
            distinct_online_checks=len(unique_calls),exposure=projections,results_sha256=vr.sha(folder/'results.json'),
            root_changes=root_changes(details),scores=vr.read(folder/'results.json')['scores'])
    write(OUT/'readout.json',dict(plan_sha256=vr.sha(trial.PLAN),bank_candidate_sources=len(catalog),
        pilot_questions=len(public),matched_source_target_pairs=len(conflicts),requested_primary_sources=len(all_requested),
        historical_sources_underlying_published_cards=len(all_sources),stages=stages))

    from scripts import pilot_step_source_tests as alternative
    alt=alternative.OUT
    alt_spec=vr.read(alt/'plan.json')
    require(alt_spec['files']=={p.name:vr.sha(p) for p in alternative.FILES}
            and alt_spec['first_experiment']==vr.sha(trial.PLAN),'Different compact historical operation design')
    gate=alternative.gate()
    require(gate==vr.read(alt/'development_gate.json'),'Different decision to continue')
    tested=('development','confirmation') if gate['passed'] else ('development',)
    if not gate['passed']:
        require(vr.read(alt/'confirmation_stop.json')['new_confirmation_requests']==0
                and not (alt/'confirmation/publication.json').exists(),'Unexpected second confirmation')
    output={}
    for stage in tested:
        folder=alt/stage
        with patch.object(trial,'OUT',alt),patch.object(p.wire,'DATE',p.node.CHECK_DATE):
            alternative.generate(stage,ctx)
        url='http://127.0.0.1:'+str(alt_spec['scheduling'][stage+'_port'])+'/v1'
        with patch.object(scorer,'OUT',alt):
            scorer.run(stage,url,no_model)
        results=vr.read(folder/'results.json')
        require(all(results['scores'][name]==stages[stage]['scores'][name] for name in ('empty','pure')),
                'Shared controls changed between designs')
        cards=vr.read(folder/'cards.json')
        pub=vr.read(folder/'publication.json')['questions']
        outcomes=Counter(c['output'].get('category',c['status']) for c in cards.values())
        for f in (alt/'workers'/stage).glob('service_run_*/release.json'):
            rel=vr.read(f)
            require(not any(rel['gauges'].values()) and not rel['port_listeners'] and not rel['owned_gpu_pids'],
                    'Compact operation service still active')
        output[stage]=dict(scores=results['scores'],histories=len(cards),categories=dict(outcomes),
                  root_changes=root_changes(vr.read(folder/'details.json')),
                  kept=sum(bool(c['materials']) for c in cards.values()),
                  exposure={a:sum(bool(v[a]['materials']) for v in pub.values()) for a in trial.ARMS},
                  distinct_online_checks=len({r['call'] for opts in pub.values() for r in opts.values()}),
                  results_sha256=vr.sha(folder/'results.json'))
    write(alt/'readout.json',dict(plan_sha256=vr.sha(alt/'plan.json'),development_gate=gate,stages=output))


def best_archive_subset():
    """Maximum attainable F1 by filtering each bank's already published additions, using labels offline."""
    rows, preds=old.originals()
    mod,_=legacy()
    registered, verdicts=mod.amended_decisions(old.SOURCE,rows)
    bound={(r['id'],r['arm']):r for r in registered['bindings']}
    scores={}
    for arm in p.policy.ARMS:
        choices=[]
        for sid,row in rows.items():
            pure,other=preds[sid,'pure'],preds[sid,arm]
            require(all(vr.sha(Path(rec['source']))==bound[sid,a]['result_sha256']
                        for a,rec in (('pure',pure),(arm,other))),'Different published candidate pool')
            base=pure['diagnostics']
            extra=p.policy.append_diagnoses(base,other['diagnostics'])[len(base):]
            options=[]
            for n in range(len(extra)+1):
                for added in combinations(extra,n):
                    ds=base+list(added)
                    vs=[verdicts[vr.digest([sid,old.step.lines.messages(row,d)])] for d in ds]
                    z=old.step.reuse.location.score_row(row,dict(pure,diagnostics=ds),
                                                        [v['effective_decision'] for v in vs],[v['span'] for v in vs])
                    options.append((z['hits'],z['locatable'],z['gt'],len(ds)))
            choices.append(options)
        # Exact discrete fractional optimization of pooled micro-F1.
        ratio=Fraction(0)
        while True:
            selected=[max(opts,key=lambda v:(v[0]-ratio*(v[1]+v[2]),-v[3])) for opts in choices]
            hits,loc,roots,published=map(sum,zip(*selected))
            nxt=Fraction(hits,loc+roots)
            if nxt==ratio:
                break
            require(nxt>ratio,'Nonmonotone subset optimization')
            ratio=nxt
        scores[arm]=dict(hits=hits,published=published,locatable=loc,roots=roots,f1=float(2*ratio),
                         subsets_scored=sum(map(len,choices)))
    write(OUT/'archive_subset_ceiling.json',dict(questions=len(rows),scope='Label-assisted selection from an already published candidate pool; pure diagnoses fixed. Diagnostic ceiling only.',scores=scores,
                                               baseline_sha256=vr.sha(OUT/'baseline.json')))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay-pilot',action='store_true')
    parser.add_argument('--archive-subset-ceiling',action='store_true')
    args=parser.parse_args()
    if args.replay_pilot:
        audit_pilot()
    elif args.archive_subset_ceiling:
        best_archive_subset()
    else:
        run()
