"""Distil historical reviews without test access, then assign fixed rules before 120B checks."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

from scripts import author_codex_crosscheck as author
from scripts import run_step_match_judge as judge
from scripts.pilot_blind_supplement import SENSITIVE

read, sha, digest, freeze, require = author.read, author.sha, author.digest, author.freeze, author.require
REPO = Path(__file__).resolve().parents[1]
BASE = REPO / 'results/qwen30b_step_verifier'
ENGLISH = BASE / 'english_blind_verifier'
OUT = ENGLISH / 'gold_principle_trial'
API = ENGLISH / 'single_pass_expert_rag'
CODEX = ENGLISH / 'codex_case_crosscheck'
BENCH = BASE / 'aligned_old99/evaluation'
TRANSFER = REPO / 'experiments/expert_case_controls.json'
DISTIL = '''Build a small bank of transferable physics checks using only the historical submission, its official rubric and its independently reviewed audit. Identify up to six distinct physical operations actually used, misused or omitted in that problem. Prioritize operations that explain the historic mistake. A rule should allow another physicist to perform a specific test on a different calculation. State the physical conditions and a concrete relation, sign, count, inequality or limiting test; define symbols where necessary. Verify it by derivation, especially sign, frame, geometry, boundary condition and units. Keep only correct, generalizable operations. A method is not obligatory if another derivation is equivalent. No historical object names, numerical data, final answers, verdicts, or simulated target. Each visible card has exactly two short English strings: conditions and check (together at most 90 words). Also give a verbatim historical support_quote from the enclosed audit, question, or official material and one sentence explaining the derivation or boundary. Return one JSON object {"cards":[{"conditions":"...","check":"...","support_quote":"...","justification":"..."}]}. An empty list is allowed.'''
SELECT = '''Act as an independent physics examiner matching already-written historical physics rules to a separate target paper. You may select an existing card by number; never rewrite it or generate hints. Verify the rule from its source support and derivation, independently check the target error against the supplied problem and actual student solution, including any official reference supplied. A direct match requires all of: (i) the historical card is physically correct with sufficient conditions, (ii) it applies under the actual target assumptions, (iii) carrying out its stated operation would distinguish a concrete wrong step from a correct one for the designated root. Shared topic, a generic reminder, other possible errors, a different required output, or an ambiguous reference are insufficient. If the historical operation is sound but this particular target root is unjustified or contradicted by an official answer, reject that match. Prefer the most operational direct match, then the earlier candidate in an exact tie. Return JSON {"choice": integer or null, "source_check":"...", "target_check":"...", "reason":"..."}. choice must be an index supplied here. Do not assume a listed pair ought to match. Your prose is never shown to the verifier.'''
ANALYSIS = ('All pre-registered target families with a directly applicable, source-derived rule. One fresh 120B medium direct check per arm. '
            'Only the rule payload differs. Designated-root gains/losses and step F1 with paired interval and permutation; also full-publication F1, '
            'prior-single-pass vs new-to-single-pass strata, blind audit of discordant diagnoses. No prompt or sampling search. '
            'Multiple verified family gains and positive net F1 are required to advance; claim reliable improvement only if the paired interval excludes zero. '
            'Explicitly report technical failures, uncertainty, and whether the effect generalizes beyond ideal assignment.')


def structured(path, prompt, inputs):
    body = dict(model=author.MODEL, reasoning={'effort':'medium'}, tools=[], instructions=prompt,
                input=[{'role':'user', 'content':json.dumps(inputs, ensure_ascii=False)}])
    raw = author.codex_call(path, body)
    text = raw.removeprefix('```json').removeprefix('```').removesuffix('```').strip()
    return json.loads(text, strict=False)


def get_sources():
    idx = API/'author_runs/remaining_sources/partial_labels.json'
    require(sha(idx) == read(TRANSFER)['source_index_sha256'], 'Historical review index changed')
    bank = {}
    for sid, row in read(idx)['reviewed'].items():
        path = API/'historical_inputs'/(sid+'.json')
        data = read(path)
        require(row['first_request']==digest(data), 'Unbound historical author input')
        bank[sid] = (data, row['review'], {'input':sha(path), 'audit':digest(row['review'])})
    reg = read(CODEX/'registration.json')
    for sid, h in reg['inputs'].items():
        path = CODEX/'inputs'/(sid+'.json')
        review = CODEX/'authors'/sid/'review.json'
        if not review.exists():
            continue
        obj = read(review)
        require(h == sha(path) and obj['source']==sid, 'Codex source identity changed')
        bank[sid] = (read(path),obj['review'],{'input':h,'audit':digest(obj['review'])})
    return bank


def register():
    rows = {r['id']:r for r in judge.benchmark(BENCH)[0]}
    sources = get_sources()
    options = {}
    # These lists were archived before the corresponding verifier runs. Preserve their order within target.
    for item in read(TRANSFER)['transfer']:
        options.setdefault(item['target'],[]).append((item['source'],item['root']))
    for item in read(author.SPEC)['pairs']:
        options[item['target']] = [(src,item['root']) for src in item['candidates']]
    for name in ('mechanism_screen','mechanism_reserves'):
        for item in read(API/(name+'.json'))['rows']:
            choices = options.setdefault(item['target'],[])
            for c in item['candidates']:
                key = (c['source'],c['root'])
                if key not in choices:
                    choices.append(key)
    old_ids = set(read(API/'pairs.json')) | set(read(CODEX/'routes.json')) | {r['target'] for r in read(TRANSFER)['transfer']}
    pairs, histories = {}, {}
    for sid,row in rows.items():
        if not row['gt'] or SENSITIVE.search(str(row)):
            continue
        roots = {r['root_id']:r for r in row['roots']}
        for src,key in options.get(sid,[]):
            if src not in sources or key not in roots:
                continue
            body,audit,origin = sources[src]
            hist = json.loads(body['input'][0]['content'])
            require(hist['sample_id']==src, 'Historical question identity changed')
            if audit['status']!='error_found' or SENSITIVE.search(str(hist)+str(audit)):
                continue
            require(hist['question']!=row['question'],'Identical historical and target question')
            history = {k:v for k,v in hist.items() if k not in ('topics','max_rules_per_sample','sample_id')}
            histories[src] = dict(historical_submission=history, historical_audit=audit)
            pairs.setdefault(sid,[]).append(dict(source=src,root=key,origin=origin))
    for src,hist in histories.items():
        freeze(OUT/'source_inputs'/(src+'.json'),hist)
    freeze(OUT/'registration.json',dict(pairs=pairs,history={s:digest(v) for s,v in histories.items()},
           prior_single_pass=sorted(old_ids),distil=DISTIL,selection=SELECT,analysis=ANALYSIS,
           bench_files=judge.BENCH_FILES,model=author.MODEL,human_gold=False))
    print('Registered',len(pairs),'targets,',len(histories),'historical papers',flush=True)


def all_strings(value):
    if isinstance(value, dict):
        for v in value.values():
            yield from all_strings(v)
    elif isinstance(value,list):
        for v in value:
            yield from all_strings(v)
    elif isinstance(value,str):
        yield value


def distil(src):
    folder = OUT/'authors'/src
    inp = read(OUT/'source_inputs'/(src+'.json'))
    require(digest(inp)==read(OUT/'registration.json')['history'][src],'Historical packet changed')
    reply = structured(folder, DISTIL, inp)
    store_cards(src,inp,reply['cards'],folder/'receipt.json')


def store_cards(src,inp,candidates,receipt):
    require(isinstance(candidates,list) and len(candidates)<=6, 'Invalid historical card bank')
    supports = [' '.join(s.split()) for s in all_strings(inp)]
    accepted = []
    for c in candidates:
        if set(c)!={'conditions','check','support_quote','justification'} or not all(isinstance(t,str) and t.strip() for t in c.values()):
            continue
        quote = ' '.join(c['support_quote'].split())
        if len(quote)>=6 and any(quote in s for s in supports) and not SENSITIVE.search(str(c)):
            accepted.append(c)
    freeze(OUT/'authors'/src/'cards.json',dict(source=src,cards=accepted,submitted=len(candidates),receipt=sha(receipt)))
    print(src[:12],len(accepted),flush=True)


def selection_inputs(row,labels,official):
    options = []
    for entry in labels:
        source = entry['source']
        packet = read(OUT/'authors'/source/'cards.json')
        root = next(x for x in row['roots'] if x['root_id']==entry['root'])
        for index,card in enumerate(packet['cards']):
            options.append(dict(index=len(options),source=source,card_index=index,card=card,designated=root))
    inputs = dict(question=row['question'], context=row['context'], student_solution=row['prediction'],
                  official_material=official, candidates=options)
    return inputs


def save_pick(sid,inputs,pick,receipt=None):
    options=inputs['candidates']
    i=pick['choice']
    require(i is None or (type(i) is int and 0<=i<len(options)), 'Selection index outside frozen cards')
    selection=options[i] if i is not None else None
    result=dict(choice=selection,assessment=pick,packet=digest(inputs))
    if receipt is not None:
        result['batch_receipt']=sha(receipt)
    freeze(OUT/'selector'/sid/'selection.json',result)
    print(sid,'direct' if selection else 'no direct match',flush=True)


def select(sid,row,labels,official):
    inputs=selection_inputs(row,labels,official)
    options=inputs['candidates']
    if options:
        pick = structured(OUT/'selector'/sid, SELECT, inputs)
    else:
        pick=dict(choice=None,reason='No source-supported cards available')
    save_pick(sid,inputs,pick)


def pool_run(items, fn, jobs):
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        list(pool.map(fn,items))


def prepare_selector_references():
    from scripts import run_step_exam_reference as archive
    reg = read(OUT/'registration.json')
    rows = {r['id']:r for r in judge.benchmark(BENCH)[0]}
    index = read(BASE/'step_exam_reference/source_answers.json')
    dataset = REPO/'data/combined_language_only.json'
    require(sha(dataset)==index['dataset_sha256']==archive.DATA_SHA, 'Official source changed')
    pending, references = {}, {}
    for sid in reg['pairs']:
        ref = index['answers'][sid]
        pending.setdefault(ref['rollout'],[]).append((sid,ref))
    for batch in archive.iter_rollout_batches(dataset):
        for sid,ref in pending.pop(batch['rollout_id'],[]):
            raw=batch['samples'][ref['position']]
            require(ref['index']==raw['index'] and ref['label']==raw['label'] and archive.question_key(
                    archive.extract_question(raw))==archive.question_key(rows[sid]['question']), 'Wrong official target reference')
            meta=raw['metadata']
            references[sid]=dict(label=raw['label'],marking=meta['marking'],background=meta['context'],unit=meta.get('unit'))
        if not pending:
            break
    require(set(references)==set(reg['pairs']), 'Incomplete target references')
    freeze(OUT/'selector_references.json',references)


def eligible_pairs():
    from rule_framework.organization_bench99 import FamilyScreen
    reg = read(OUT/'registration.json')
    rows = {r['id']:r for r in judge.benchmark(BENCH)[0]}
    screen = FamilyScreen([rows[s] for s in reg['pairs']])
    excluded = {}
    for src in reg['history']:
        hist = read(OUT/'source_inputs'/(src+'.json'))['historical_submission']
        found = screen.matches(dict(id=src,question=hist['question'],prediction=''.join(x['text'] for x in hist['prediction_lines'])))
        if found:
            excluded[src] = found
    freeze(OUT/'source_isolation_exclusions.json',excluded)
    return {s:[x for x in values if x['source'] not in excluded] for s,values in reg['pairs'].items()}, rows


def choose(jobs):
    eligible,rows=eligible_pairs()
    official=read(OUT/'selector_references.json')
    pending = set(eligible)
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures=[]
        while pending:
            ready=sorted(s for s in pending if all((OUT/'authors'/e['source']/'cards.json').is_file() for e in eligible[s]))
            for s in ready:
                futures.append(pool.submit(select,s,rows[s],eligible[s],official[s]))
            pending.difference_update(ready)
            if pending:
                time.sleep(5)
        for job in futures:
            job.result()
    finish_selection()


def finish_selection():
    reg=read(OUT/'registration.json')
    selected = {}
    for sid in reg['pairs']:
        x = read(OUT/'selector'/sid/'selection.json')['choice']
        if x:
            selected[sid] = dict(source=x['source'],root=x['designated']['root_id'],conditions=x['card']['conditions'],
                check=x['card']['check'],support_quote=x['card']['support_quote'],prior_single_pass=sid in reg['prior_single_pass'],
                source_packet=reg['history'][x['source']],source_card_index=x['card_index'])
    freeze(OUT/'assigned.json',dict(registration=sha(OUT/'registration.json'),selections=selected,
           screened=len(reg['pairs']),excluded=sorted(set(reg['pairs'])-set(selected)),analysis=ANALYSIS, human_gold=False))
    print('Assigned',len(selected),'of',len(reg['pairs']),flush=True)


BATCH_NOTE = ('Independent source packets are bundled only with other historical sources. Each rule must be supported by a verbatim quote '
              'in its own source. Historical student lines at the sealed audit errors plus one adjacent line are retained, alongside the entire '
              'question, official materials and sealed review. The selector sees immutable cards and target papers only after authorship. '
              'Freeze completed individual calls and batch all pending cases before any 120B output. Model, prompts, target selection and endpoints stay fixed.')


def chunks(ids,size):
    return [ids[start:start+size] for start in range(0,len(ids),size)]


def register_batches():
    reg=read(OUT/'registration.json')
    completed={s:sha(OUT/'authors'/s/'cards.json') for s in reg['history'] if (OUT/'authors'/s/'cards.json').exists()}
    selected={s:sha(OUT/'selector'/s/'selection.json') for s in reg['pairs'] if (OUT/'selector'/s/'selection.json').exists()}
    path=OUT/'batches.json'
    if path.exists():
        return read(path)
    require(not (OUT/'publication.json').exists() and not (OUT/'checks').exists(),'Cannot change author batching after checks')
    manifest=dict(registration=sha(OUT/'registration.json'),note=BATCH_NOTE,completed_authors=completed,completed_selectors=selected,
                  authors=chunks(sorted(set(reg['history'])-set(completed)),8),selectors=chunks(sorted(set(reg['pairs'])-set(selected)),6))
    freeze(path,manifest)
    return manifest


def shorten_source(packet):
    src=packet['historical_submission'];audit=packet['historical_audit'];lines=src['prediction_lines']
    indices={i for e in audit['key_errors'] for i in range(max(1,e['line_start']-1),min(len(lines),e['line_end']+1)+1)}
    return dict(historical_submission=dict(src,prediction_lines=[l for l in lines if l['line'] in indices]),historical_audit=audit)


def batch_response(stage,n,prompt,packets):
    folder=OUT/'batches'/stage/str(n)
    instruction=(prompt+' Process each numbered packet separately using evidence only from that packet. '
                 'Return one JSON object with each packet key mapped to its required result object. Every key must appear exactly once.')
    reply=structured(folder,instruction,packets)
    require(set(reply)==set(packets),'Batch reply changed the registered cases')
    return reply,folder/'receipt.json'


def batch_author(job):
    n,ids=job
    packets={f'S{i+1}':shorten_source(read(OUT/'source_inputs'/(s+'.json'))) for i,s in enumerate(ids)}
    reply,receipt=batch_response('author',n,DISTIL,packets)
    for key,s in zip(packets,ids):
        store_cards(s,packets[key],reply[key]['cards'],receipt)


def batch_select(job,eligible,rows,official):
    n,ids=job
    payloads={s:selection_inputs(rows[s],eligible[s],official[s]) for s in ids}
    available=[s for s in ids if payloads[s]['candidates']]
    for s in set(ids)-set(available):
        save_pick(s,payloads[s],dict(choice=None,reason='No source-supported cards available'))
    if not available:
        return
    packets={f'T{i+1}':payloads[s] for i,s in enumerate(available)}
    reply,receipt=batch_response('selector',n,SELECT,packets)
    for key,s in zip(packets,available):
        save_pick(s,payloads[s],reply[key],receipt)


def batch_run(stage,jobs):
    manifest=read(OUT/'batches.json')
    require(manifest['registration']==sha(OUT/'registration.json'),'Unbound batching plan')
    if stage=='author':
        pool_run(list(enumerate(manifest['authors'],1)),batch_author,jobs)
    else:
        eligible,rows=eligible_pairs(); official=read(OUT/'selector_references.json')
        pool_run(list(enumerate(manifest['selectors'],1)),lambda job:batch_select(job,eligible,rows,official),jobs)
        finish_selection()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','author','references','select','freeze-batches','batch-author','batch-select'))
    parser.add_argument('--jobs',type=int,default=5)
    args=parser.parse_args()
    if args.action=='register':
        register()
    elif args.action=='references':
        prepare_selector_references()
    elif args.action=='freeze-batches':
        register_batches()
    elif args.action.startswith('batch-'):
        batch_run(args.action.removeprefix('batch-'),args.jobs)
    elif args.action=='author':
        pool_run(read(OUT/'registration.json')['history'],distil,args.jobs)
    else:
        choose(args.jobs)
