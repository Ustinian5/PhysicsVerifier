"""Score quote-based publication without gold in selection, and sample delivered primary evidence."""
import argparse
from collections import Counter
import importlib.util
from pathlib import Path

from scripts import pilot_blind_supplement as pilot
from scripts import step_judge_release as gate
from scripts.review_aligned_step_scoring import locate_all

vr, policy, out = pilot.vr, pilot.policy, pilot.OUT
read, freeze = vr.read, pilot.final.immutable


def spans(text, diag):
    positions = locate_all(text,diag['evidence']['quote'])
    return [(p['start'],p['end']) for p in positions] if len(positions)==1 else []


def additions(text, base, bank, mode, delivered):
    extra = policy.append_diagnoses(base,bank)[len(base):]
    if mode=='append':
        return extra
    accepted=[]
    occupied=[s for d in base for s in spans(text,d)]
    for d in extra:
        positions=spans(text,d)
        if not positions or any(a<y and x<b for a,b in positions for x,y in occupied):
            continue
        if mode=='distinct_and_cited' and not set(d.get('reference_ids',[])).intersection(delivered):
            continue
        accepted.append(d)
        occupied.extend(positions)
    return accepted


def step_experiment():
    old_file=pilot.archive.BASE/'optional_knowledge_replay/replay.py'
    old_receipt=read(old_file.with_name('summary.json'))
    pilot.final.require(vr.sha(old_file)==old_receipt['script_sha256'],'Archived release changed')
    spec=importlib.util.spec_from_file_location('frozen_union',old_file)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    step=policy.step
    folder=pilot.archive.BASE/'step_formal'
    config=read(folder/'plan.json')['configuration']
    ordered=sorted(config['sample_ids'],key=lambda i:vr.digest([pilot.SALT,'step',i]))
    splits={'dev':ordered[:24], 'confirm':ordered[24:64]}
    modes=['append','distinct','distinct_and_cited']
    design_path=out/'step_design.json'
    registered_code=read(design_path)['code_sha256'] if design_path.exists() else vr.sha(Path(__file__))
    pilot.final.require(registered_code in (vr.sha(Path(__file__)),
                        '0f2cd9988a032e714cfa2974789a32b2fb06d4e78b4148bee58f477bacf87ccb'),
                        'Unrecognized preregistration')
    freeze(design_path,dict(cohorts=splits,modes=modes,order='baseline first, then original donor order',
           criteria='unique normalized source quote and no intersection with previous accepted quote; cited adds a delivered ID',
           selection='max worst F1 gain across three banks, then mean gain, then earlier mode; confirm selected only',
           release_sha256=vr.sha(old_file.with_name('summary.json')),code_sha256=registered_code))
    freeze(out/'step_scoring_code.json',dict(design_sha256=vr.sha(design_path),code_sha256=vr.sha(Path(__file__)),
           first_pass_counter='scripts.run_step_line_judge.counts'))
    cfg=read(pilot.archive.BASE/'step_pure/plan.json')['configuration']
    data,predictions,_,_=step.judge.production(Path(cfg['step_benchmark']),pilot.archive.BASE/'step_pure')
    step.reuse.add_knowledge_checks(folder,read(folder/'plan.json'),data,predictions)
    rows={r['id']:r for r in data}
    publication,decisions=old.amended_decisions(folder,rows)
    bindings={(b['id'],b['arm']):b for b in publication['bindings']}
    results={}
    choice=None
    for split,ids in splits.items():
        scores,first,details={}, {}, {}
        used=modes if split=='dev' else [choice]
        for sid in ids:
            row=rows[sid]
            options={}
            keys={}
            for arm in ('pure',*policy.ARMS):
                pred=predictions[sid,arm]
                token=[vr.digest([sid,step.lines.messages(row,d)]) for d in pred['diagnostics']]
                binding=bindings[sid,arm]
                pilot.final.require(token==binding['keys'] and vr.sha(Path(pred['source']))==binding['result_sha256'],
                                    'Different published diagnosis')
                keys.update(zip(map(id,pred['diagnostics']),token))
            base=predictions[sid,'pure']['diagnostics']
            options['pure']=base
            for arm in policy.ARMS:
                rec=predictions[sid,arm]
                delivered=(read(Path(rec['source'])).get('retrieval') or {}).get('provided_complete_ids',[])
                for mode in used:
                    options[arm+'/'+mode]=base+additions(row['prediction'],base,rec['diagnostics'],mode,set(delivered))
            for name,ds in options.items():
                values=[decisions[keys[id(d)]] for d in ds]
                original=dict(predictions[sid,'pure'],diagnostics=ds)
                score=step.reuse.location.score_row(row,original,[v['effective_decision'] for v in values],[v['span'] for v in values])
                if name!='pure':
                    pilot.final.require(policy.root_ids(details['pure'][-1]).issubset(policy.root_ids(score)), 'Lost a protected root')
                details.setdefault(name,[]).append(score)
                first.setdefault(name,[]).extend(values)
        for name,values in details.items():
            item=step.judge.match.summarize(values)
            item['first_pass']=gate.lines.counts(first[name])
            item['first_pass_passed']=bool(first[name]) and item['first_pass']['technical_failure_rate'] <= .05
            if name!='pure':
                item['paired']=policy.paired_f1(details['pure'],values)
            scores[name]=item
        if split=='dev':
            def rank(mode):
                changes=[scores[a+'/'+mode]['f1']-scores['pure']['f1'] for a in policy.ARMS]
                return min(changes),sum(changes),-modes.index(mode)
            choice=max(modes,key=rank)
            freeze(out/'step_selection.json',dict(mode=choice,development=scores))
        results[split]=scores
    freeze(out/'step_results.json',dict(selected=choice,splits=results,new_model_calls=0,
           pure_retention='verified separately on every question',first_pass_limit=.05))


def material_sample():
    design=read(out/'design.json')
    files=read(pilot.SOURCE/'metrics.json')['files']
    cfg=read(pilot.SOURCE/'plan.json')['configuration']
    labels=read(pilot.SOURCE/'labels_private.json')
    rows=pilot.final.eligible_inputs(read(pilot.SOURCE/'inputs.json'),cfg)
    fp=pilot.archive.family.original.RESULTS/pilot.archive.family.FAMILIES
    family={q:g['id'] for g in read(fp)['components'] for q in g['members']}
    excluded={family[k] for ks in design['cohorts'].values() for k in ks}
    sample={}
    for arm in policy.ARMS:
        totals=Counter()
        example={'recovered':[], 'false_alarm':[]}
        for row in sorted(rows,key=lambda v:vr.digest([pilot.SALT,'audit',arm,v['id']])):
            sid=row['id']
            if policy.verdict(pilot.frozen(pilot.source_path(sid,'pure'),files))!='correct':
                continue
            donor=pilot.frozen(pilot.source_path(sid,arm),files)
            if policy.verdict(donor)!='incorrect':
                continue
            group='recovered' if labels[sid]['verdict']=='incorrect' else 'false_alarm'
            materials,sha=pilot.packet(row,arm,files)
            totals[group]+=1
            totals[group+'_empty' if not materials else group+'_delivered']+=1
            if not materials or family[sid] in excluded or len(example[group])>=6 or pilot.SENSITIVE.search(pilot.wire.compact([row,materials])):
                continue
            example[group].append(dict(id=sid,check_request_sha256=sha,delivered_ids=[m['id'] for m in materials],
                                       reason=donor['value']['reason']))
        sample[arm]=dict(counts=dict(totals),examples=example)
    freeze(out/'material_sample.json',sample)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('action',choices=['step','material'])
    if p.parse_args().action=='step':
        step_experiment()
    else:
        material_sample()
