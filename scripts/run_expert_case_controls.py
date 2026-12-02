"""Single-pass same-submission positive control and preassigned cross-submission physics cases."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import prepare_expert_case_controls as source
from scripts import run_codex_case_crosscheck as cross

old, study, line, judge = cross.old, cross.study, cross.line, cross.judge
read, sha, digest, require, freeze = cross.read, cross.sha, cross.digest, cross.require, cross.freeze
SPEC = source.REPO / 'experiments/expert_case_controls.json'
ROOT = old.OUT.with_name(source.STUDY)
CODE = (*cross.CODE, Path(source.__file__), Path(__file__), SPEC)
PROMPT = cross.en.STEP_DIRECT.replace('Check the complete physics solution in the first user message.',
    'Check the solution in target_submission.prediction against target_submission.question and its context. '
    'If review_material is present, its scope identifies the submission it concerns. Use its reasoning where '
    'applicable. Every reported diagnosis must be justified for the target question and supported by the target answer.')


def messages(row, case=None):
    visible = {} if case is None else {'review_material':case}
    visible['target_submission'] = {k:row[k] for k in ('question','context','prediction')}
    return [dict(role='system',content=PROMPT),
            dict(role='user',content=json.dumps(visible,ensure_ascii=False).replace('<|','\\u003c|'))]


def same_material(out, public):
    register = read(out/'registration.json')
    require(set(register['inputs']) == set(public) and register['dataset'] == source.archive.DATA_SHA,
            'Changed same-paper registration')
    banks, routes, paths = {}, {}, [out/'registration.json']
    for sid, row in public.items():
        path = out/'inputs'/(sid+'.json')
        body = read(path)
        fields = json.loads(body['input'][0]['content'])
        require(fields['sample_id'] == sid and fields['question'] == row['question'] and
                ''.join(x['text'] for x in fields['prediction_lines']) == row['prediction'] and
                source.extraction.MARKING in fields and source.extraction.BACKGROUND in fields and
                register['inputs'][sid] == sha(path) and
                register['locations'][sid]['input_sha256'] == digest(row), 'Wrong same-submission expert input')
        rev = out/'authors'/sid/'review.json'
        record = read(rev)
        require(record['source'] == sid, 'Wrong same-submission author')
        paths.extend([path,rev])
        sessions = []
        for stage in ('first','qa'):
            receipt = rev.parent/stage/'receipt.json'
            raw = read(receipt)
            reply = receipt.parent/'attempts'/raw['attempt']/'final.txt'
            events = reply.with_name('events.jsonl')
            request = receipt.with_name('request.json')
            req = read(request)
            require(sha(receipt) == record[stage] and req['source_request'] == body and
                    raw['source_request'] == digest(body) and raw['route'] == 'codex_cli_chatgpt' and
                    raw['model_requested'] == source.author.MODEL and raw['reasoning_effort'] == 'medium' and
                    sha(reply) == raw['final_sha256'] and sha(events) == raw['events_sha256'] and
                    digest(req['prompt']) == raw['prompt_sha256'], 'Expert receipt changed')
            paths.extend([receipt,request,reply,events])
            sessions.append(raw['session_id'])
            answer = reply.read_text().strip()
            if stage == 'first':
                body = source.author.qa_request(body,answer)
            else:
                parsed = json.loads(answer.removeprefix('```json').removesuffix('```').strip())
                require(old.old.visible_review(parsed) == record['review'], 'Expert QA differs from material')
        require(len(set(sessions)) == 2, 'Nonindependent source QA')
        banks[sid] = dict(expert=dict(scope='review of this target submission',review=record['review']))
        routes[sid] = dict(source=sid)
    return banks, routes, paths


def transfer_material(spec, rows):
    archive = old.OUT/'author_runs/remaining_sources'
    index_file, verification = archive/'partial_labels.json', archive/'partial_verification.json'
    require(sha(index_file) == read(verification)['label_file'] == spec['source_index_sha256'],
            'Historical source-only expert bank changed')
    reviews = read(index_file)['reviewed']
    catalog = read(study.prior.PARENT/'catalog.json')
    construction = study.prior.SOURCE
    config, taxonomy = read(construction/'plan.json')['configuration'], read(construction/'taxonomy.json')
    corpus, screens = study.t.historical.corpus(), study.get_screens()
    require(len({catalog[e['source']]['family'] for e in spec['transfer']}) == len(spec['transfer']),
            'Repeated historical family')
    banks, routes, paths = {}, {}, [index_file, verification, construction/'plan.json', construction/'taxonomy.json']
    for e in spec['transfer']:
        src, sid = e['source'], e['target']
        row, hist = rows[sid], corpus[src]
        _, msgs, result = study.historical_request(hist,config,taxonomy)
        body = study.prior.api_request(msgs,config)
        record = reviews[src]
        exp = old.old.visible_review(record['review'])
        require(record['source'] == src and record['first_request'] == digest(body) and
                e['source_excerpt'] in json.dumps(exp,ensure_ascii=False) and
                e['target_excerpt'] in row['prediction'] and
                any(r['root_id'] == e['root'] and r['quote'] == e['target_excerpt'] for r in row['roots']),
                'Missing specific author or target witness')
        raw = construction/'experiences'/(src+'.json')
        require(sha(raw) == catalog[src]['experience_sha256'] and result['value']['semantic_audit']['status']=='error_found',
                'Historical production case changed')
        paths.append(raw)
        prod = old.old.visible_review(result['value']['semantic_audit'])
        bank = {}
        for arm, review in [('expert',exp),('production',prod)]:
            packet = dict(scope='review of a different submission',question=hist['question'],
                          original_student_solution=hist['prediction'],review=review)
            text = json.dumps(packet,ensure_ascii=False)
            require(hist['question'] != row['question'] and not study.t.p.SENSITIVE.search(text) and not
                    study.screen(screens,src,dict(id=src,question=hist['question'],context=hist['context'],
                                 answer='',prediction=text),json.dumps(review,ensure_ascii=False)),
                    'Ineligible historical item '+src)
            bank[arm] = packet
        banks[src] = bank
        routes[sid] = dict(source=src,root=e['root'],source_family=catalog[src]['family'])
    return banks, routes, paths


def prepare(phase):
    from transformers import AutoTokenizer
    study.t.node.node()
    spec, out = read(SPEC), ROOT/phase
    order = spec['same_targets'] if phase=='same' else [e['target'] for e in spec['transfer']]
    require(len(order) == len(set(order)) and not set(spec['same_targets']).intersection(
            e['target'] for e in spec['transfer']), 'Overlapping cohorts')
    bench = {r['id']:r for r in cross.benchmark()}
    public = {s:old.public_row(bench[s]) for s in order}
    require(all(bench[s]['gt'] and not study.t.p.SENSITIVE.search(str(row)) for s,row in public.items()),
            'Ineligible target')
    if phase=='same':
        banks, routes, paths = same_material(out,public)
        arms = ['pure','expert']
    else:
        banks, routes, paths = transfer_material(spec,bench)
        arms = list(old.ARMS)
    paths.extend([SPEC, old.PURE/'plan.json'])
    for stem,value in [('public',public),('banks',banks),('routes',routes)]:
        f=out/(stem+'.json')
        freeze(f,value)
        paths.append(f)
    cfg = read(old.PURE/'plan.json')['configuration']
    limits = cfg['limits']
    tok = AutoTokenizer.from_pretrained(study.t.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    budgets = {}
    for sid, row in public.items():
        budgets[sid] = {}
        for arm in arms:
            m = messages(row,None if arm=='pure' else banks[routes[sid]['source']][arm])
            rendered = tok.apply_chat_template(m,tokenize=False,add_generation_prompt=True,reasoning_effort='medium')
            n = len(tok.encode(rendered,add_special_tokens=False))
            require(n+limits['max_tokens_per_response'] <= limits['context_window'],'Input over budget')
            budgets[sid][arm] = n
    freeze(out/'plan.json',dict(code={p.name:sha(p) for p in CODE},public=sha(out/'public.json'),
           files={str(p):sha(p) for p in paths},judge=line.contract(),order=order,arms=arms,prompt=PROMPT,
           input_tokens=budgets,max_tokens=limits['max_tokens_per_response'],human_gold=False))


def analyze(out, plan, ctx, publication):
    routes, arms = read(out/'routes.json'), plan['arms']
    bench = {r['id']:r for r in cross.benchmark()}
    rows = [bench[s] for s in plan['order']]
    records = {(s,a):dict(v,sha256=digest(v)) for s,by_arm in publication.items() for a,v in by_arm.items()}
    data = (rows,records,dict(evaluated_questions=len(rows),evaluated_active_roots=sum(len(r['gt']) for r in rows)),
            dict(arms=arms,trial=sha(out/'plan.json'),publication=sha(out/'publication.json')))
    report = line.evaluate(out/'scoring',data,out/'blind_judge',endpoint=cross.ENDPOINT,client=ctx.client,tokenizer=ctx.tokenizer)
    details = read(out/'scoring/details.json')
    def subset(ids):
        scores, matched, designated, subset_rows = {}, {}, {}, {}
        for a in arms:
            group = [r for r in details[a] if r['id'] in ids]
            subset_rows[a] = group
            scores[a] = judge.match.summarize(group)
            matched[a] = {(r['id'],m['root_id']) for r in group for m in r['matches']}
            designated[a] = sorted(s for s in ids if 'root' in routes[s] and
                                   (s,s+'/'+routes[s]['root']) in matched[a])
        contrasts = {}
        for a,b in [('expert','pure'),('expert','production'),('production','pure')]:
            if b in arms and a in arms:
                contrasts[a+'_vs_'+b] = dict(old.paired.paired_f1(subset_rows[b],subset_rows[a]),
                      gained=sorted(list(k) for k in matched[a]-matched[b]),
                      lost=sorted(list(k) for k in matched[b]-matched[a]))
        return dict(metrics=scores,designated=designated,contrasts=contrasts)
    r = dict(full=subset(plan['order']),first_pass=report['first_pass'],unique=report['unique'],
             judge_passed={k:v['total']>0 and v['technical_failure_rate']<=.05 for k,v in report['first_pass'].items()},
             human_gold=False)
    if out.name=='transfer':
        near = read(SPEC)['near_analogue']
        r['without_near_analogue'] = subset([s for s in plan['order'] if s!=near])
    freeze(out/'readout.json',r)


def run(phase, offline):
    from transformers import AutoTokenizer
    study.t.node.node()
    out = ROOT/phase
    plan = read(out/'plan.json')
    require(plan['code'] == {p.name:sha(p) for p in CODE} and plan['judge'] == line.contract() and
            all(sha(Path(p)) == h for p,h in plan['files'].items()),'Frozen inputs or code changed')
    with ExitStack() as stack:
        for key,value in [('OUT',out),('ARMS',plan['arms']),('PROMPT',PROMPT),('messages',messages)]:
            stack.enter_context(patch.object(cross,key,value))
        if offline:
            ctx = SimpleNamespace(client=None,tokenizer=AutoTokenizer.from_pretrained(
                study.t.node.host.HOT/'models/gpt-oss-120b',local_files_only=True))
        else:
            stack.enter_context(patch.object(study.merge.trial,'TRIAL_FILES',CODE))
            ctx,start = stack.enter_context(study.merge.trial.runtime(out,(4,6,5,7),old.PORT))
            if not (out/'readout.json').exists():
                start()
        publication = cross.check(plan,ctx)
        analyze(out,plan,ctx,publication)
    if offline:
        path = max(out.glob('service_run_*/release.json'),key=lambda f:int(f.parent.name.rsplit('_',1)[1]))
        release = read(path)
        require(release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids'] and
                not release['session_workers'] and not release['port_listeners'],'Service release incomplete')
        freeze(out/'verification.json',dict(plan=sha(out/'plan.json'),publication=sha(out/'publication.json'),
               readout=sha(out/'readout.json'),node='node14',gpu=read(path.parent/'deployment.json')['gpu_index'],
               released_unix=release['unix'],release=sha(path),offline_replay=True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','confirm','verify'))
    parser.add_argument('phase',choices=('same','transfer'))
    args=parser.parse_args()
    if args.action=='prepare':
        prepare(args.phase)
    elif args.action=='confirm':
        folder=ROOT/args.phase
        study.t.p.final.confirm(folder,sha(folder/'plan.json'))
    else:
        run(args.phase,args.action=='verify')
