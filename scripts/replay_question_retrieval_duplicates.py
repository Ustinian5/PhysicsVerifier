"""Recover distinct, valid question IDs from completed rankings which repeated an ID."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
import json
import multiprocessing
from pathlib import Path
from unittest.mock import patch

from scripts import compare_question_retrieval as study
from scripts import run_question_retrieval as rank

read, freeze, require, digest, sha = study.read, study.freeze, study.require, study.digest, study.sha
PARENT, OUT = rank.OUT, rank.OUT/'deduplicated'
FILES = (*rank.FILES, Path(__file__))


def distinct_result(folder, allowed, decision):
    if decision['status'] == 'complete':
        ids=decision['selected']
        require(len(set(ids))==len(ids)==study.K and set(ids)<=set(allowed),'Unbound valid selection')
        return ids
    if decision['reason'] != 'ValueError: Invalid or repeated candidate ID':
        return []
    require(sha(folder/'raw.json')==decision['raw'],'Changed original response')
    raw, rec=read(folder/'raw.json'),read(folder/'response.json')
    require(not rec.get('error') and raw['choices'][0]['finish_reason']=='stop',
            'A partial generation cannot supply a completed list')
    answer=rank.transport.base.r.parse_json(rec['content'])
    ids=answer['ids']
    require(set(answer)=={'ids'} and isinstance(ids,list) and len(ids)==study.K
            and all(isinstance(a,str) and a in allowed for a in ids) and len(set(ids))<study.K,
            'The response has an error besides duplicate IDs')
    return list(dict.fromkeys(ids))


def final_order(sid, ids):
    return sorted(ids,key=lambda a:digest([study.SEED,'final',sid,a]))


def prepare():
    rank.node.node()
    rank.check_plan()
    verified=read(PARENT/'verification.json')
    require(verified['offline_replay'] and verified['model']==sha(PARENT/'model.json'),'Missing original replay')
    reg=read(PARENT/'registration.json')
    trace=read(PARENT/'retrieval_trace.json')
    routes, reused, duplicates, unchanged_failures = {}, {}, [], []
    for sid in reg['target_order']:
        original, retained=[],[]
        for i,group in enumerate(reg['shards'],1):
            name=f'group_{i}'
            d=trace[sid][name]
            original.extend(d['selected'])
            valid=distinct_result(PARENT/'requests'/name/sid, group, d)
            retained.extend(valid)
            if d['status']!='complete':
                item=dict(target=sid,stage=name,reason=d['reason'],retained=valid)
                (duplicates if valid else unchanged_failures).append(item)
        original=final_order(sid,original)
        retained=final_order(sid,retained)
        require(len(retained)==len(set(retained)) and set(original)<=set(retained),'Invalid deduplicated pool')
        if original==retained and 'final' in trace[sid]:
            reused[sid]=distinct_result(PARENT/'requests/final'/sid,original,trace[sid]['final'])
        elif len(retained)<study.K:
            reused[sid]=retained
        else:
            routes[sid]=retained
    freeze(OUT/'public.json',dict(new_final_inputs=routes,reused_or_short=reused))
    freeze(OUT/'plan.json',dict(code={p.name:sha(p) for p in FILES},public=sha(OUT/'public.json'),
           parent=sha(PARENT/'verification.json'),registration=sha(PARENT/'registration.json'),
           trace=sha(PARENT/'retrieval_trace.json'),duplicate_shards=duplicates,other_failed_shards=unchanged_failures,
           policy='Use each valid ID once in its returned order. Incomplete outputs have no recovered IDs. Rank only changed final lists with the original full-question prompt, schema, and budget.'))
    print(len(duplicates),'duplicate lists;',len(routes),'changed final requests',flush=True)


def worker(online):
    rank.initialize(online)
    rank.OUT=OUT


def run(online):
    rank.node.node()
    plan=read(OUT/'plan.json')
    require(plan['public']==sha(OUT/'public.json') and plan['parent']==sha(PARENT/'verification.json') and
            plan['trace']==sha(PARENT/'retrieval_trace.json') and plan['registration']==sha(PARENT/'registration.json')
            and plan['code']=={p.name:sha(p) for p in FILES},'Changed recovery inputs or implementation')
    public=read(OUT/'public.json')
    routes=public['new_final_inputs']
    ranked=dict(public['reused_or_short'])
    outcomes={}
    with ExitStack() as stack:
        if online:
            stack.enter_context(patch.object(rank.trial,'TRIAL_FILES',FILES))
            _,start=stack.enter_context(rank.trial.runtime(OUT,rank.CARDS,rank.PORT))
            if routes and not (PARENT/'model_dedup.json').exists():
                start()
        if routes:
            pool=stack.enter_context(ProcessPoolExecutor(3,initializer=worker,initargs=(online,),
                                     mp_context=multiprocessing.get_context('spawn')))
            tasks=[(s,'final',ids) for s,ids in routes.items()]
            for sid,result in pool.map(rank.select,tasks):
                ranked[sid]=distinct_result(OUT/'requests/final'/sid,routes[sid],result)
                outcomes[sid]=result
        require(set(ranked)==set(read(PARENT/'model.json')), 'Missing target after deduplication')
        freeze(OUT/'finals.json',outcomes)
        freeze(PARENT/'model_dedup.json',ranked)
    if not online:
        proof=dict(offline_replay=True,parent=plan['parent'],new_final_calls=len(routes),
                   reused_or_short=len(public['reused_or_short']),ranked=sha(PARENT/'model_dedup.json'))
        if routes:
            path=max(OUT.glob('service_run_*/release.json'),key=lambda p:int(p.parent.name.split('_')[-1]))
            release=read(path)
            require(release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids']
                    and not release['session_workers'] and not release['port_listeners'],'Service release incomplete')
            proof.update(released_unix=release['unix'],gpu=read(path.parent/'deployment.json')['gpu_index'],release=sha(path))
        freeze(OUT/'verification.json',proof)


def score(base):
    parent=study.location(base)
    rankings=read(parent/'model_dedup.json')
    old=read(parent/'readout.json')
    proof=read(parent/'deduplicated/verification.json')
    require(proof['ranked']==sha(parent/'model_dedup.json') and proof['offline_replay'],'Recovery lacks replay')
    verify_grades(parent)
    counts={}
    for sid,ids in rankings.items():
        require(len(ids)==len(set(ids))<=study.K, 'Invalid deduplicated final IDs')
        labels=[read(parent/'labels'/sid/(a+'.json')) for a in ids]
        require(all(v['id']==study.code_for(sid,a) for a,v in zip(ids,labels)), 'Wrong blind label')
        stats=dict(returned=len(labels))
        for field in ('related','useful'):
            n=sum(v[field] for v in labels)
            stats.update({field:n,field+'_hit':int(n>0),field+'_first':int(bool(labels) and labels[0][field])})
        counts[sid]=stats
    require(set(counts)==set(old['by_question']['bm25']), 'Different evaluation target set')
    totals={k:sum(x[k] for x in counts.values()) for k in next(iter(counts.values()))}
    comparisons={}
    for arm,baseline in old['by_question'].items():
        comparisons[arm]={k:study.paired_delta([v[k]-baseline[s][k] for s,v in counts.items()],
                          study.K if k in ('related','useful') else 1) for k in totals if k!='returned'}
    freeze(parent/'deduplicated/readout.json',dict(totals=totals,comparisons=comparisons,by_question=counts,
           baseline=sha(parent/'readout.json'),human_gold=False))
    family_sensitivity(parent,dict(old['by_question'],model_dedup=counts))
    print(json.dumps(dict(totals=totals,vs_bm25=comparisons['bm25'])))


def family_sensitivity(parent, arms):
    evidence=study.PROJECT/'experiments/question_retrieval_family_review.json'
    public, bank=read(parent/'public.json'),read(parent/'judge_inputs.json')
    by_source={src:alias for alias,src in bank['aliases'].items()}
    omitted=set()
    for pair in read(evidence)['confirmed']:
        sid=pair['target']
        candidate=by_source[pair['historical_source']]
        require(pair['target_quote'] in public['targets'][sid] and
                pair['historical_quote'] in public['candidates'][candidate], 'Family-review evidence changed')
        omitted.add(sid)
    ids=sorted(set(public['targets'])-omitted)
    totals={arm:{k:sum(rows[s][k] for s in ids) for k in rows[ids[0]]} for arm,rows in arms.items()}
    comparisons={arm:{k:study.paired_delta([rows[s][k]-arms['bm25'][s][k] for s in ids],
                     study.K if k in ('related','useful') else 1) for k in totals[arm] if k!='returned'}
                 for arm,rows in arms.items() if arm!='bm25'}
    freeze(parent/'family_sensitivity.json',dict(omitted=sorted(omitted),retained=len(ids),k=study.K,
           source_review=sha(evidence),totals=totals,vs_bm25=comparisons))


def verify_grades(parent):
    """Bind each counted label to the anonymous packet and the original GPT final message."""
    reg=read(parent/'registration.json')
    require(sha(parent/'judge_inputs.json')==reg['judge_inputs'] and sha(parent/'public.json')==reg['public'],
            'Frozen grading inputs changed')
    bank,public=read(parent/'judge_inputs.json'),read(parent/'public.json')
    folders={sha(p):p.parent for p in (parent/'gpt_reviews').glob('*/receipt.json')}
    decoded={}
    rankings=[read(parent/name) for name in ('bm25.json','model.json','model_dedup.json')]
    bound={}
    for sid in reg['target_order']:
        aliases=set().union(*(r[sid] for r in rankings))
        blinded={study.code_for(sid,a):a for a in public['candidates']}
        for a in sorted(aliases):
            label=read(parent/'labels'/sid/(a+'.json'))
            h=label.pop('receipt')
            if h not in decoded:
                folder=folders[h]
                receipt,req=read(folder/'receipt.json'),read(folder/'request.json')
                body=req['source_request']
                require(receipt['source_request']==digest(body) and receipt['prompt_sha256']==digest(req['prompt'])
                        and body['model']==study.author.MODEL and body['tools']==[] and body['reasoning']=={'effort':'medium'}
                        and body['instructions']==study.JUDGE_PROMPT and len(body['input'])==1, 'Different judge protocol')
                packet=json.loads(body['input'][0]['content'])
                require(set(packet)=={'target','candidates'} and packet['target']==bank['targets'][sid], 'Different judged target')
                for item in packet['candidates']:
                    key=blinded[item['id']]
                    expected=dict(id=item['id'],question=public['candidates'][key],published_audit=[
                        dict(item=i,**v) for i,v in enumerate(bank['audits'][key],1)])
                    require(item==expected,'Candidate contains different evidence or retrieval metadata')
                attempt=folder/'attempts'/receipt['attempt']
                require(sha(attempt/'events.jsonl')==receipt['events_sha256'] and
                        sha(attempt/'final.txt')==receipt['final_sha256'], 'GPT response changed')
                final=(attempt/'final.txt').read_text().strip().removeprefix('```json').removesuffix('```').strip()
                decoded[h]={v['id']:v for v in json.loads(final,strict=False)['ratings']}
            require(decoded[h][study.code_for(sid,a)]==label, 'Counted grade differs from the authored response')
            bound[sid+'/'+a]=h
    freeze(parent/'grading_verification.json',dict(unique_pairs=len(bound),gpt_sessions=len(decoded),
           pair_receipts=digest(bound),model=study.author.MODEL,rankings_hidden=True,original_responses_replayed=True))


def grade_union(base, jobs):
    parent=study.location(base)
    lexical, first, recovered=(read(parent/name) for name in ('bm25.json','model.json','model_dedup.json'))
    require(set(lexical)==set(first)==set(recovered),'Rankings have different target sets')
    combined={s:sorted(set(lexical[s]) | set(first[s]) | set(recovered[s])) for s in first}
    freeze(parent/'gpt_candidate_union.json',combined)
    study.gpt_review(parent,'gpt_candidate_union',jobs)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=['prepare','run','confirm','verify','gpt','score'])
    cli.add_argument('--base',type=Path,default=study.BASE)
    cli.add_argument('--jobs',type=int,default=4)
    args=cli.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='confirm':
        rank.transport.confirm(OUT,sha(OUT/'plan.json'))
    elif args.action=='gpt':
        grade_union(args.base,args.jobs)
    elif args.action=='score':
        score(args.base)
    else:
        run(args.action=='run')
