"""Prepare source-only historical packets and review them in fresh Codex conversations."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import tempfile

from scripts import author_single_pass_rag as prior
from scripts.complete_single_pass_reviews import qa_request

SPEC = prior.REPO / 'experiments/codex_case_crosscheck.json'
NAME = 'codex_case_crosscheck'
read, freeze, digest, sha, require = prior.read, prior.freeze, prior.digest, prior.sha, prior.require
MODEL = prior.EXPERT
WRAPPER = ('You are the independent physics reviewer for a single historical submission. '
           'Use only the enclosed review instructions and source packet. Work without tools. '
           'Return only the requested JSON in your final answer.\n\n')


def sources():
    return [s for row in read(SPEC)['pairs'] for s in row['candidates']]


def prepare(out):
    from scripts import run_single_pass_expert_rag as old
    study = old.study
    study.t.node.node()
    ids = sources()
    require(len(ids) == len(set(ids)) and not set(ids).intersection(old.combined('historical_request_keys')),
            'A source is repeated or overlaps the API batch')
    registered = {r['target'] for stem in ('mechanism_screen', 'mechanism_reserves')
                  for r in read(old.OUT / (stem + '.json'))['rows'] if r['candidates']}
    questions = {r['target'] for r in read(SPEC)['pairs']}
    require(not (registered & questions), 'API target reused')
    catalog = read(study.prior.PARENT / 'catalog.json')
    previous_families = {catalog[s]['family'] for s in old.combined('historical_request_keys')}
    families = [catalog[s]['family'] for s in ids]
    require(len(set(families)) == len(ids) and not previous_families.intersection(families),
            'Historical family already registered')
    corpus = study.t.historical.corpus()
    cfg = read(study.prior.SOURCE / 'plan.json')['configuration']
    taxonomy = read(study.prior.SOURCE / 'taxonomy.json')
    screens = study.get_screens()
    for sid in ids:
        row = corpus[sid]
        _, messages, result = study.historical_request(row, cfg, taxonomy)
        receipt = study.prior.SOURCE / 'experiences' / (sid + '.json')
        require(catalog[sid]['experience_sha256'] == sha(receipt) and
                result['value']['semantic_audit']['status'] == 'error_found', 'Production audit is not bound')
        body = study.prior.api_request(messages, cfg)
        require(not study.t.p.SENSITIVE.search(str(body)) and not study.screen(
            screens, sid, dict(id=sid, question=row['question'], context=row['context'],
                               answer='', prediction=row['prediction'])), 'Ineligible source')
        freeze(out / 'inputs' / (sid + '.json'), body)
        freeze(out / 'production' / (sid + '.json'), dict(review=old.old.visible_review(
            result['value']['semantic_audit']), receipt=sha(receipt), family=catalog[sid]['family']))
    freeze(out / 'registration.json', dict(spec=sha(SPEC), inputs={
        s:sha(out/'inputs'/(s+'.json')) for s in ids}, production={
        s:sha(out/'production'/(s+'.json')) for s in ids}, previous_api_targets=len(registered),
        previous_api_sources=len(old.combined('historical_request_keys'))))


def codex_call(dest, body):
    dest.mkdir(parents=True, exist_ok=True)
    require(body['model'] == MODEL and body['reasoning']['effort'] == 'medium' and not body['tools'] and
            len(body['input']) == 1 and body['input'][0]['role'] == 'user', 'Unexpected author contract')
    prompt = WRAPPER + body['instructions'] + '\n\nSource packet\n' + body['input'][0]['content']
    freeze(dest/'request.json', dict(model=MODEL, effort='medium', source_request=body, prompt=prompt))
    result = dest/'receipt.json'
    if not result.exists():
        attempts = dest/'attempts'
        attempts.mkdir(exist_ok=True)
        attempt = attempts/str(1+len(list(attempts.iterdir())))
        attempt.mkdir()
        env = {k:v for k,v in os.environ.items() if k not in
               ('OPENAI_API_KEY','OPENAI_BASE_URL','CODEX_API_KEY','OPENAI_API_BASE','BACKUP')}
        with tempfile.TemporaryDirectory(prefix='pv-source-only-') as cwd, \
             (attempt/'events.jsonl').open('w') as log, (attempt/'stderr.log').open('w') as errors:
            args = ['codex','exec','--ignore-user-config','--skip-git-repo-check','--ephemeral',
                    '-s','read-only','-m',MODEL,'-c','model_reasoning_effort="medium"',
                    '-c','forced_login_method="chatgpt"','-c','model_provider="openai"',
                    '-c','web_search="disabled"','-c','features.shell_tool=false',
                    '--json','-C',cwd,'-o',str((attempt/'final.txt').resolve()),'-']
            proc = subprocess.run(args,input=prompt,text=True,cwd=cwd,env=env,stdout=log,stderr=errors,timeout=1500)
        require(proc.returncode == 0, 'Codex author failed: '+str(attempt))
        events = [json.loads(x) for x in (attempt/'events.jsonl').read_text().splitlines() if x.strip()]
        items = [e['item'] for e in events if e.get('type') == 'item.completed']
        final = (attempt/'final.txt').read_text().strip()
        require(any(e.get('type') == 'turn.completed' for e in events) and
                all(i['type'] in {'reasoning','agent_message'} for i in items) and
                any(i['type']=='agent_message' and i['text'].strip()==final for i in items),
                'Missing final author response or unexpected tool use')
        freeze(result, dict(model_requested=MODEL, reasoning_effort='medium', route='codex_cli_chatgpt',
               session_id=next(e['thread_id'] for e in events if e['type']=='thread.started'),
               source_request=digest(body), prompt_sha256=digest(prompt), final_sha256=sha(attempt/'final.txt'),
               events_sha256=sha(attempt/'events.jsonl'), attempt=attempt.name))
    rec = read(result)
    f = dest/'attempts'/rec['attempt']/'final.txt'
    require(rec['source_request']==digest(body) and rec['prompt_sha256']==digest(prompt)
            and rec['final_sha256']==sha(f), 'Author provenance changed')
    return f.read_text().strip()


def review(out, sid):
    body = read(out/'inputs'/(sid+'.json'))
    source = json.loads(body['input'][0]['content'])
    require(source['sample_id']==sid and sha(out/'inputs'/(sid+'.json'))==read(out/'registration.json')['inputs'][sid],
            'Source identity changed')
    dest = out/'authors'/sid
    draft = codex_call(dest/'first',body)
    checked = codex_call(dest/'qa',qa_request(body,draft))
    audit = json.loads(checked.removeprefix('```json').removesuffix('```').strip())
    from scripts.run_verified_case_delivery import visible_review
    view = visible_review(audit)
    require(all(1 <= e['line_start'] <= e['line_end'] <= len(source['prediction_lines']) and
                e['message'].strip() and e['correction'].strip() for e in view['key_errors']),
            'Invalid historical evidence range')
    require(read(dest/'first/receipt.json')['session_id'] != read(dest/'qa/receipt.json')['session_id'],
            'Source QA must use a fresh session')
    freeze(dest/'review.json', dict(source=sid, review=view, first=sha(dest/'first/receipt.json'),
                                    qa=sha(dest/'qa/receipt.json')))
    print(sid[:12],view['status'],flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','author'))
    parser.add_argument('output',type=Path)
    parser.add_argument('--jobs',type=int,default=3)
    parser.add_argument('--source')
    args=parser.parse_args()
    if args.action=='prepare':
        prepare(args.output)
    else:
        from scripts.run_final_answer_revision import base
        out=args.output.resolve()
        with base.r.run_lock(out/'codex_author.lock'):
            ids=[args.source] if args.source else sources()
            require(set(ids)<=set(sources()),'Unregistered author source')
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                list(pool.map(lambda s:review(out,s),ids))
