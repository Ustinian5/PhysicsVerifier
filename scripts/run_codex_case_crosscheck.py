"""Run one target-bound step check per arm on the independently paired Codex case cohort."""
import argparse
from collections import Counter
from contextlib import ExitStack
from difflib import SequenceMatcher
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import author_codex_crosscheck as authors
from scripts import run_single_pass_expert_rag as old

study, judge, line, en = old.study, old.judge, old.line, old.en
read, freeze, sha, digest, require = old.read, old.freeze, old.sha, old.digest, old.require
OUT = old.OUT.with_name(authors.NAME)
PHYSICS_REVIEW = authors.SPEC.with_name('codex_case_physics_review.json')
ARMS = old.ARMS
CODE = (*old.CODE, Path(__file__), Path(authors.__file__), authors.SPEC)
PROMPT = en.STEP_DIRECT.replace('Check the complete physics solution in the first user message.',
    'Check only the current student answer in target_submission.prediction, using target_submission.question '
    'and target_submission.context. A historical_example, when present, belongs to a different problem. '
    'Use it only as a possible checking method. Every reported error and its quoted evidence must belong '
    'to target_submission.prediction.')
ENDPOINT = f'http://127.0.0.1:{old.PORT}/v1'


def messages(row, case=None):
    data = {} if case is None else {'historical_example':case}
    data['target_submission'] = {k:row[k] for k in ('question','context','prediction')}
    return [dict(role='system',content=PROMPT),
            dict(role='user',content=json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|'))]


def benchmark():
    return judge.benchmark(Path(read(old.PURE/'plan.json')['configuration']['step_benchmark']))[0]


def prepare():
    register = read(OUT/'registration.json')
    require(register['spec']==sha(authors.SPEC),'Registration changed')
    registry = read(authors.SPEC)['pairs']
    choices = read(PHYSICS_REVIEW)
    by_target = {r['id']:r for r in benchmark()}
    catalog = read(study.prior.PARENT/'catalog.json')
    corpus = study.t.historical.corpus()
    screens = study.get_screens()
    public, banks, routes = {}, {}, {}
    historic_targets = {r['target'] for name in ('mechanism_screen','mechanism_reserves')
                        for r in read(old.OUT/(name+'.json'))['rows'] if r['candidates']}
    historical_bench = study.t.audit.FamilyScreen([old.public_row(by_target[s]) for s in historic_targets])
    new_targets = study.t.audit.FamilyScreen([old.public_row(by_target[r['target']]) for r in registry])
    prior_studies = {r['id'] for k,x in read(study.t.OUT/'cohorts.json')['splits'].items()
                     if k in ('development','confirmation') for r in x}
    prior_studies.update(x['id'] for x in read(study.SPEC)['targets'])
    require(set(choices)==set(authors.sources()),'Every source needs a reviewed decision')
    files = [PHYSICS_REVIEW, OUT/'registration.json',old.PURE/'plan.json']
    for entry in registry:
        sid=entry['target']
        row=by_target[sid]
        require(row['gt'] and entry['root'] in {r['root_id'] for r in row['roots']} and
                not historical_bench.matches(old.public_row(row)) and
                all(z['heldout_id']==sid for z in new_targets.matches(old.public_row(row))) and
                not study.t.p.SENSITIVE.search(str(old.public_row(row))), 'Ineligible target family')
        available=[]
        for source in entry['candidates']:
            card=choices[source]
            expert_file=OUT/'authors'/source/'review.json'
            production_file=OUT/'production'/(source+'.json')
            first=OUT/'inputs'/(source+'.json')
            require(card['target']==sid and sha(first)==register['inputs'][source] and
                    sha(production_file)==register['production'][source], 'Historical input binding changed')
            if card['grade']=='unused_reserve':
                require(any(choices[s]['grade']=='explicit' for s in available),
                        'A pending review could still change the assigned case')
                files.extend([production_file,first])
                continue
            require(sha(expert_file)==card['audit_sha256'], 'Historical audit binding changed')
            ex=read(expert_file)
            require(ex['source']==source and card['grade'] in ('explicit','indirect','unsound')
                    and card['physics'].strip(), 'Missing physical assessment')
            body=read(first)
            sessions=[]
            for stage in ('first','qa'):
                receipt=expert_file.parent/stage/'receipt.json'
                rr=read(receipt)
                reqfile=receipt.with_name('request.json')
                request=read(reqfile)
                response=receipt.parent/'attempts'/rr['attempt']/'final.txt'
                require(sha(receipt)==ex[stage] and rr['model_requested']==authors.MODEL
                        and rr['route']=='codex_cli_chatgpt' and rr['reasoning_effort']=='medium' and
                        request['source_request']==body and rr['source_request']==digest(body) and
                        digest(request['prompt'])==rr['prompt_sha256'] and rr['final_sha256']==sha(response) and
                        rr['events_sha256']==sha(receipt.parent/'attempts'/rr['attempt']/'events.jsonl'),
                        'Unbound Codex author')
                sessions.append(rr['session_id'])
                answer=response.read_text().strip()
                if stage=='first':
                    body=authors.qa_request(body,answer)
                else:
                    decoded=json.loads(answer.removeprefix('```json').removesuffix('```').strip())
                    require(old.old.visible_review(decoded)==ex['review'],'QA text differs from the visible audit')
                files.extend([receipt,reqfile,response])
            require(len(set(sessions))==2,'Source QA shared the first author session')
            if card['grade']=='explicit':
                fragments=[ex['review']['summary']]
                fragments += [e[k] for e in ex['review']['key_errors'] for k in ('message','correction')]
                for note in ex['review']['uncertain']:
                    fragments.extend(note.values() if isinstance(note,dict) else [note])
                require(len(card['quote'])>=12 and any(isinstance(t,str) and card['quote'] in t for t in fragments),
                        'Designated test missing from the historical review')
            if card['grade']!='unsound':
                available.append(source)
            files.extend([expert_file,production_file,first])
        if not available:
            continue
        source=next((s for s in available if choices[s]['grade']=='explicit'),available[0])
        raw=corpus[source]
        first=read(OUT/'inputs'/(source+'.json'))
        evidence=json.loads(first['input'][0]['content'])
        require(raw['question']==evidence['question'] and raw['prediction'].splitlines()==[
            l['text'].rstrip('\r\n') for l in evidence['prediction_lines']], 'Historical paper changed')
        bank={}
        for arm,record in [('expert',read(OUT/'authors'/source/'review.json')),
                           ('production',read(OUT/'production'/(source+'.json')))]:
            packet=dict(question=raw['question'], original_student_solution=raw['prediction'],
                        historical_review=old.old.visible_review(record['review']))
            visible=json.dumps(packet,ensure_ascii=False)
            require(not study.t.p.SENSITIVE.search(visible) and not study.screen(screens,source,
                    dict(id=source,question='',context='',answer='',prediction=visible),
                    json.dumps(packet['historical_review'],ensure_ascii=False)), 'Historical isolation failed')
            bank[arm]=packet
        public[sid]=old.public_row(row)
        banks[source]=bank
        routes[sid]=dict(source=source,root=entry['root'],family=catalog[source]['family'],
                         explicit=choices[source]['grade']=='explicit', previously_unpaired=sid not in prior_studies)
    require(public,'No physically eligible historical records')
    for name, value in (('public',public),('banks',banks),('routes',routes)):
        path=OUT/(name+'.json')
        freeze(path,value)
        files.append(path)
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(study.t.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    cfg=read(old.PURE/'plan.json')['configuration']
    budgets={}
    for sid,row in public.items():
        budgets[sid]={}
        for arm in ARMS:
            case=None if arm=='pure' else banks[routes[sid]['source']][arm]
            msg=messages(row,case)
            rendered=tok.apply_chat_template(msg,tokenize=False,add_generation_prompt=True,reasoning_effort='medium')
            n=len(tok.encode(rendered,add_special_tokens=False))
            require(n+cfg['limits']['max_tokens_per_response']<=cfg['limits']['context_window'],'Input too long')
            budgets[sid][arm]=n
    freeze(OUT/'plan.json', dict(code={p.name:sha(p) for p in CODE},public=sha(OUT/'public.json'),
           files={str(p):sha(p) for p in files},judge=line.contract(),order=list(public),arms=list(ARMS),
           max_tokens=cfg['limits']['max_tokens_per_response'],prompt=PROMPT,input_tokens=budgets))


def check(plan,ctx):
    public,banks,routes=(read(OUT/(s+'.json')) for s in ('public','banks','routes'))
    original=read(old.PURE/'plan.json')['configuration']
    cfg=dict(original,model=original['model']['model'],api_base=ENDPOINT)
    opts=dict(configuration=cfg,configuration_sha256=digest(cfg))
    timeout=cfg['limits']['request_timeout_seconds']
    publication={}
    for sid in plan['order']:
        publication[sid]={}
        for arm in sorted(ARMS,key=lambda a:digest([sid,a])):
            case=None if arm=='pure' else banks[routes[sid]['source']][arm]
            msg=messages(public[sid],case)
            path=OUT/'checks'/arm/sid
            args=(path,msg,plan['max_tokens'],old.validate,opts)
            if (path/'result.json').exists():
                val=judge.transport.saved_request(*args,available=timeout)
            else:
                require(ctx.client is not None,'Missing original first response')
                val=judge.transport.request_once(OUT,*args,ctx.tokenizer,ctx.client,available=timeout)
            raw=read(path/'raw.json')
            verify=ctx.tokenizer.decode(raw['prompt_token_ids'],skip_special_tokens=False)
            judge.transport.validate_effective_input(raw,ctx.tokenizer,original['fixed_harmony_date'])
            en.verify_visible_users(verify,msg)
            require(PROMPT in verify and read(path/'request.json')['request']['messages']==msg,
                    'Actual prompt or user payload changed')
            publication[sid][arm]=dict(status=val['status'],failed=val['status']!='complete',
                       diagnostics=val['value'] or [],reason=val['reason'],request=sha(path/'request.json'),
                       raw=sha(path/'raw.json'),input_tokens=val['effective_input']['token_count'])
    freeze(OUT/'publication.json',publication)
    return publication


def binding_audit(publication):
    public,banks,routes=(read(OUT/(k+'.json')) for k in ('public','banks','routes'))
    normalize=lambda text:' '.join(text.casefold().split())
    def witness(q,doc):
        if not doc or not q:
            return ''
        match=SequenceMatcher(None,q,doc,autojunk=False).find_longest_match()
        return q[match.a:match.a+match.size]
    evidence={}
    for sid,arms in publication.items():
        target=normalize(public[sid]['prediction'])
        for arm,record in arms.items():
            history=''
            if arm!='pure':
                case=banks[routes[sid]['source']][arm]
                audit=case['historical_review']
                strings=[case['question'],case['original_student_solution'],audit['summary']]
                strings.extend(e[k] for e in audit['key_errors'] for k in ('message','correction'))
                history=normalize('\n'.join(strings)+'\n'+str(audit['uncertain']))
            items=[]
            for d in record['diagnostics']:
                q=normalize(d['evidence']['quote'])
                t=witness(q,target)
                h=witness(q,history)
                te=len(t)>=20 and t not in history
                he=len(h)>=20 and h not in target
                if q and q in target and q not in history:
                    attribution='target'
                elif q and q in history and q not in target:
                    attribution='historical'
                elif te and not he:
                    attribution='target'
                elif he and not te:
                    attribution='historical'
                else:
                    attribution='needs_reading'
                items.append(dict(attribution=attribution,target_witness=t,historical_witness=h))
            evidence[sid+'/'+arm]=items
    freeze(OUT/'object_binding.json',evidence)
    return evidence


def score(plan,ctx,publication):
    routes=read(OUT/'routes.json')
    all_rows={r['id']:r for r in benchmark()}
    rows=[all_rows[s] for s in plan['order']]
    released={(s,a):dict(v,sha256=digest(v)) for s,arms in publication.items() for a,v in arms.items()}
    data=(rows,released,dict(evaluated_questions=len(rows),evaluated_active_roots=sum(len(r['gt']) for r in rows)),
          dict(arms=list(ARMS),trial=sha(OUT/'plan.json'),publication=sha(OUT/'publication.json')))
    report=OUT/'scoring'
    outcome=line.evaluate(report,data,OUT/'blind_judge',endpoint=ENDPOINT,client=ctx.client,tokenizer=ctx.tokenizer)
    evidence=binding_audit(publication)
    details=read(report/'details.json')
    def subset(ids):
        group={a:[r for r in details[a] if r['id'] in ids] for a in ARMS}
        if not ids:
            return None
        scores={a:judge.match.summarize(v) for a,v in group.items()}
        designated={}
        matched={}
        for a,rs in group.items():
            matched[a]={(r['id'],m['root_id']) for r in rs for m in r['matches']}
            designated[a]=sorted(s for s in ids if (s,s+'/'+routes[s]['root']) in matched[a])
        contrasts={}
        for a,b in (('expert','pure'),('expert','production'),('production','pure')):
            contrasts[a+'_vs_'+b]=dict(old.paired.paired_f1(group[b],group[a]),
                gained=sorted(set(designated[a])-set(designated[b])),lost=sorted(set(designated[b])-set(designated[a])),
                all_gained=sorted(list(x) for x in matched[a]-matched[b]),all_lost=sorted(list(x) for x in matched[b]-matched[a]))
        return dict(targets=sorted(ids),metrics=scores,designated=designated,contrasts=contrasts)
    freeze(OUT/'readout.json',dict(full=subset(set(routes)),
           explicit=subset({s for s,r in routes.items() if r['explicit']}),
           previously_unpaired=subset({s for s,r in routes.items() if r['previously_unpaired']}),
           fresh_checks=len(rows)*len(ARMS),judge_unique=outcome['unique'],first_pass=outcome['first_pass'],
           binding={a:dict(Counter(v['attribution'] for s in routes for v in evidence[s+'/'+a])) for a in ARMS},
           human_gold=False))


def run(offline):
    from transformers import AutoTokenizer
    study.t.node.node()
    plan=read(OUT/'plan.json')
    require(plan['code']=={p.name:sha(p) for p in CODE} and plan['judge']==line.contract() and
            all(sha(Path(p))==h for p,h in plan['files'].items()), 'Frozen cross-check drift')
    with ExitStack() as stack:
        if offline:
            ctx=SimpleNamespace(client=None,tokenizer=AutoTokenizer.from_pretrained(
                    study.t.node.host.HOT/'models/gpt-oss-120b',local_files_only=True))
        else:
            stack.enter_context(patch.object(study.merge.trial,'TRIAL_FILES',CODE))
            ctx,start=stack.enter_context(study.merge.trial.runtime(OUT,(7,6,5,4),old.PORT))
            if not (OUT/'readout.json').exists():
                start()
        publication=check(plan,ctx)
        score(plan,ctx,publication)
    if offline:
        path=max(OUT.glob('service_run_*/release.json'),key=lambda p:int(p.parent.name.rsplit('_',1)[1]))
        release=read(path)
        require(release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids'] and
                not release['session_workers'] and not release['port_listeners'],'Service release incomplete')
        freeze(OUT/'verification.json',dict(plan=sha(OUT/'plan.json'),publication=sha(OUT/'publication.json'),
               readout=sha(OUT/'readout.json'),node='node14',gpu=read(path.parent/'deployment.json')['gpu_index'],
               released_unix=release['unix'],release=sha(path),offline_replay=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','confirm','verify'))
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='confirm':
        study.t.p.final.confirm(OUT,sha(OUT/'plan.json'))
    else:
        run(args.action=='verify')
