"""Merge paraphrases before publication using the frozen 120B and blind public claims only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from scripts import run_two_level_blind_trial as trial

replay, p, vr, write, require = trial.replay, trial.p, trial.vr, trial.write, trial.require
judge = trial.trial.judge
OUT=trial.ROOT/'semantic_merge'
EXTERNAL=('calibration','replication')
CODE=(*trial.TRIAL_FILES,Path(__file__))
PROMPT="""Compare independent reviews of the same student's physics solution. The findings are already written. Identify only repetitions of the same underlying erroneous claim, with the same direction and correction. The repeated claim can occur on a different line or in a different representation. Ask whether a single correction to the student's argument would fix both findings. A shared topic, formula or final consequence alone does not establish duplication. Preserve separately correctable mistakes. Do not decide whether a finding is true. Return links from an added finding to an earlier finding with the same cause. For each clear duplicate give its number, the earlier number and the common erroneous claim. Omit ambiguous links."""
SCHEMA=trial.method.obj(duplicates=trial.method.array(trial.method.obj(
    added=trial.method.INT,earlier=trial.method.INT,common_claim=trial.method.TEXT),25))


def freeze():
    sealed=vr.read(replay.OUT/'release.json')
    require(vr.sha(replay.OUT/'step_publication.json')==sealed['outputs']['step_publication.json'],
            'Unexpected first two readers')
    base=vr.read(replay.OUT/'step_publication.json')
    rows={r['id']:r for r in vr.read(trial.audit.old.SOURCE/'inputs.json')}
    public={}
    for path in replay.FRESH.glob('gpu*/blind/records/*.json'):
        meta=vr.read(path)
        rec=vr.read(Path(meta['path']))
        sid=rec['id']
        require(meta['sha256']==vr.sha(Path(meta['path']))==base['bindings'][sid]['fresh'],'Second reader changed')
        d=base['full'][sid]['pure']
        record=dict(problem=rows[sid]['question'],pure=d,additional=rec['diagnostics'])
        require(not p.SENSITIVE.search(trial.wire.compact(record)),'Ineligible merge input')
        public[sid]=record
    require(len(public)==99,'Wrong merge population')
    profiles=vr.read(trial.PARENT/'cohorts.json')['splits']
    ids=[s['id'] for key in ('development','confirmation') for s in profiles[key]]
    fresh=[r['id'] for r in vr.read(trial.STEP/'cohorts.json')['splits']['replication']]
    require(len(ids)==48 and len(fresh)==51 and not set(ids)&set(fresh) and set(ids+fresh)==set(public),
            'Changed independent checkpoints')
    for stage,members in zip(EXTERNAL,[ids,fresh]):
        f=OUT/stage
        write(f/'public.json',{s:public[s] for s in members})
        write(f/'plan.json',dict(code={x.name:vr.sha(x) for x in CODE},public=vr.sha(f/'public.json'),
              prior=replay.vr.sha(replay.OUT/'release.json'),checkpoints=vr.sha(trial.STEP/'plan.json'),
              prompt=PROMPT,schema=SCHEMA,max_tokens=2048,arms=['pure','two_blind',*trial.NAMES],n=len(members),
              policy='Protect every original diagnosis. Add the second blind reader, then the assigned checkpoint '
                     'reader. Remove only exact duplicates or model links to an earlier claim. No current answer key, '
                     'benchmark roots, judge verdicts, source identity, bank name or model scores are merge inputs. '
                     'No new diagnoses; the unchanged blind first-pass verdict follows its exact original message. '
                     'Malformed links are ignored; a failed merge retains every distinct input diagnosis.',
              gate='Report all arms. Freeze replication before the 51 new checkpoint outcomes. At least five F1 pp '
                   'and a positive paired 95% lower bound versus pure for a clear improvement. For a bank effect '
                   'apply that test versus matched empty; also report raw p and Holm adjustment across three banks. '
                   'Record true roots lost from merging, including the protected-pure invariant.'))


def select(folder,problem,base,extras,ctx):
    unique=p.policy.append_diagnoses(base,extras)[len(base):]
    if not unique or len(base)+len(unique)<2:
        return unique,dict(removed=[],call=None)
    ordered=base+unique
    public=[dict(number=i,claim=d['message'],passage=d['evidence']['quote']) for i,d in enumerate(ordered)]
    data=dict(problem=problem,prior_findings=public[:len(base)],added_findings=public[len(base):])
    call=trial.trial.emit(folder,'merge',data,PROMPT,SCHEMA,ctx,2048)
    removed=set()
    for link in call['output'].get('duplicates',[]):
        a,b=link['added'],link['earlier']
        if len(base)<=a<len(ordered) and 0<=b<a and link['common_claim'].strip():
            removed.add(a)
    return [d for i,d in enumerate(unique,len(base)) if i not in removed],dict(
        removed=sorted(removed),call=call['key'],state=call['status'])


def checkpoints(stage):
    folders=[trial.PARENT/'development',trial.PARENT/'confirmation'] if stage=='calibration' else [trial.STEP/'replication']
    sources={}
    for f in folders:
        result=vr.read(f/'results.json')
        require(vr.sha(f/'publication.json')==result['publication'] and vr.sha(f/'decisions.json')==result['decisions'],
                'Checkpoint publication changed')
        for sid,arms in vr.read(f/'publication.json')['questions'].items():
            sources[sid]=(arms,f)
    return sources


def generate(stage,ctx):
    f=OUT/stage
    public=vr.read(f/'public.json')
    extra=checkpoints(stage)
    require(set(public)==set(extra),'Different checkpoint or pure targets')
    def one(sid):
        case=public[sid]
        base=case['pure']
        second,second_trace=select(f,case['problem'],base,case['additional'],ctx)
        retained=base+second
        selections={'pure':base,'two_blind':retained}
        raw={'pure':base,'two_blind':p.policy.append_diagnoses(base,case['additional'])}
        trace={'two_blind':second_trace}
        cache={}
        for arm in trial.NAMES:
            new=extra[sid][0][arm]['diagnoses']
            key=vr.digest(new)
            if key not in cache:
                cache[key]=select(f,case['problem'],retained,new,ctx)
            added,trace[arm]=cache[key]
            selections[arm]=retained+added
            raw[arm]=p.policy.append_diagnoses(raw['two_blind'],new)
        return dict(arms=selections,unmerged=raw,merge_trace=trace)
    with ThreadPoolExecutor(max_workers=4) as pool:
        groups=dict(zip(public,pool.map(one,public)))
    write(f/'publication.json',groups)


def score(stage):
    f=OUT/stage
    groups=vr.read(f/'publication.json')
    rows,rec=trial.audit.old.originals()
    old,_=trial.audit.legacy()
    _,official=old.amended_decisions(trial.audit.old.SOURCE,rows)
    priorvals={}
    for sid,(arms,source) in checkpoints(stage).items():
        if source not in priorvals:
            priorvals[source]=vr.read(source/'decisions.json')
    fresh={}
    for path in replay.FRESH.glob('gpu*/blind/records/*.json'):
        rr=vr.read(path);fresh[rr['detail']['id']]=path.parents[1]/'judgments'
    values={}
    evidence={}
    for sid,group in groups.items():
        row=rows[sid]
        for d in rec[sid,'pure']['diagnostics']:
            key=vr.digest([sid,judge.lines.messages(row,d)])
            values[sid,key]=official[key]
        for arm,ds in group['unmerged'].items():
            for d in ds:
                msg=judge.lines.messages(row,d)
                key=vr.digest([sid,msg])
                if (sid,key) in values:
                    continue
                q=fresh[sid]/key
                if q.is_dir():
                    require(vr.read(q/'request.json')['request']['messages']==msg,'Fresh judgment does not match')
                    saved=vr.read(q/'result.json')
                    v=saved['value'] or p.policy.release.revise_empty_root(row,saved,q)
                    if v is None:
                        require(saved['status']=='content_failure','No first-pass value')
                        v=dict(location_status='content_failure',span=None,effective_decision=dict(
                            disposition='unclear',root_ids=[],source_quote='',rationale='Unusable first round.'))
                else:
                    src=next((val for val in priorvals.values() if key in val),None)
                    require(src is not None,'Unknown immutable published diagnosis')
                    v=src[key]
                values[sid,key]=v
                evidence[key]=vr.digest(v)
    output={}
    pairs={}
    for mode in ('arms','unmerged'):
        pred={sid:r[mode] for sid,r in groups.items()}
        result,details=replay.step_scores(pred,values,rows,rec,True)
        output[mode]=result
        pairs[mode]=details
    deltas={}
    for arm in output['arms']:
        bare=pairs['unmerged'][arm]
        adjusted=pairs['arms'][arm]
        def roots(seq):return {(r['id'],x['root_id']) for r in seq for x in r['matches']}
        require(all(group['arms'][arm][:len(group['arms']['pure'])]==group['arms']['pure']
                    for group in groups.values()),'A protected diagnosis changed')
        deltas[arm]=dict(roots_lost=len(roots(bare)-roots(adjusted)),roots_gained=len(roots(adjusted)-roots(bare)),
                         protected_roots_lost=len(roots(pairs['arms']['pure'])-roots(adjusted)),
                         removed=sum(a['published']-b['published'] for a,b in zip(bare,adjusted)))
    write(f/'details.json',pairs)
    write(f/'results.json',dict(scores=output,impact=deltas,publication=vr.sha(f/'publication.json'),
                               details=vr.sha(f/'details.json'),decision_set=vr.digest(evidence)))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('freeze','run','confirm','score'))
    cli.add_argument('stage',choices=EXTERNAL,nargs='?')
    args=cli.parse_args()
    trial.node.node()
    if args.command=='freeze':
        freeze()
        return
    if not args.stage:
        cli.error('a registered stage is required')
    f=OUT/args.stage
    if args.command=='confirm':
        trial.node.confirm(f,vr.sha(f/'plan.json'))
    elif args.command=='score':
        score(args.stage)
    else:
        with patch.object(trial,'TRIAL_FILES',CODE),patch.object(trial.trial,'OUT',f), \
                trial.runtime(f,(4,7,5,6),18337) as (ctx,open_service):
            if not (f/'publication.json').exists():
                try:generate(args.stage,ctx)
                except trial.wire.MissingResponse:
                    open_service()
                    generate(args.stage,ctx)
        score(args.stage)


if __name__=='__main__':
    main()
