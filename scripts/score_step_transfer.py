"""Blind one-pass judge and paired score of the prespecified step-transfer pilot."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from pathlib import Path
import time

import httpx

from scripts import audit_step_transfer as audit, run_step_line_judge as judge

OUT, vr, write, require = audit.OUT, audit.vr, audit.write, audit.require
policy, old = audit.p.policy, audit.old
_client = _tokenizer = None


def initialize():
    from transformers import AutoTokenizer
    global _client, _tokenizer
    _tokenizer = AutoTokenizer.from_pretrained(audit.p.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    _client = httpx.Client(trust_env=False)


def evaluate(job):
    key, row, messages, cfg, url = job
    shared = OUT/'blind_judge'
    saved = judge.request(shared,key,row,messages,cfg,url,_client,_tokenizer)
    if saved is None:
        return key,None
    if saved['status']=='complete':
        return key,saved['value']
    require(saved['status']=='content_failure','Unclassified judge outcome')
    value = policy.release.revise_empty_root(row,saved,shared/'judgments'/key)
    if value is None:
        value = dict(location_status='content_failure',span=None,reason=saved['reason'],
                     effective_decision=dict(disposition='unclear',root_ids=[],source_quote='',rationale='No usable first-round judgment.'))
    return key,value


def run(stage,url,open_service):
    folder = OUT/stage
    release = vr.read(folder/'publication.json')
    require(release['design']==vr.sha(OUT/'design.json'),'Unbound new diagnoses')
    cfg = vr.read(OUT/'design.json')['judge']
    require(cfg==judge.contract(),'Different step judge')
    source = release['questions']
    order = [r['id'] for r in vr.read(OUT/'cohorts.json')['splits'][stage]]
    require(set(order)==set(source),'Incomplete publication')
    original, predictions = old.originals()
    archive,_ = audit.legacy()
    archived, verdicts = archive.amended_decisions(old.SOURCE,original)
    registered = {x['id']:x for x in archived['bindings'] if x['arm']=='pure'}
    options, jobs, values = {}, {}, {}
    names = ('pure','empty',*policy.ARMS)
    for sid in order:
        row, baseline = original[sid],predictions[sid,'pure']
        b = registered[sid]
        require(vr.sha(Path(baseline['source']))==b['result_sha256'],'Different pure checks')
        for arm in names:
            ds = baseline['diagnostics'] if arm=='pure' else policy.append_diagnoses(baseline['diagnostics'],source[sid][arm]['diagnoses'])
            keys = []
            for diagnosis in ds:
                msgs = judge.lines.messages(row,diagnosis)
                key = vr.digest([sid,msgs])
                keys.append(key)
                if key in verdicts:
                    values[key]=verdicts[key]
                else:
                    jobs[key]=(key,row,msgs,cfg,url)
            require(keys[:len(b['keys'])]==b['keys'], 'Frozen pure judgments changed')
            options[sid,arm] = ds,keys
    write(folder/'judge_bindings.json',{sid:{arm:options[sid,arm][1] for arm in names} for sid in order})
    todo=[]
    for item in jobs.values():
        key,value=evaluate(item)
        if value is None:
            todo.append(item)
        else:
            values[key]=value
    if todo:
        open_service()
        with ProcessPoolExecutor(max_workers=min(4,len(todo)),mp_context=multiprocessing.get_context('spawn'),
                                 initializer=initialize) as pool:
            for key,value in pool.map(evaluate,todo):
                require(value is not None,'Missing blind judgment')
                values[key]=value
                vr.atomic(folder/'judge_progress.json',dict(terminal=len(values),updated=time.time()))
    write(folder/'decisions.json',values)
    details,counts = {},{}
    for arm in names:
        group,all_values=[],[]
        for sid in order:
            ds,keys=options[sid,arm]
            result=predictions[sid,'pure']
            vals=[values[k] for k in keys]
            row=judge.reuse.location.score_row(original[sid],dict(result,diagnostics=ds),
                                              [v['effective_decision'] for v in vals],[v['span'] for v in vals])
            if arm!='pure':
                require(row['hits']>=details['pure'][len(group)]['hits'],'Previously detected root count decreased')
            group.append(row)
            all_values.extend(vals)
        details[arm]=group
        counts[arm]=judge.counts(all_values)
    scores={}
    for arm in names:
        rate=counts[arm]['technical_failure_rate']
        s=dict(old.step.judge.match.summarize(details[arm]),first_pass=counts[arm],passed=rate is not None and rate<=.05)
        for ref in ('pure','empty'):
            if (ref=='pure' and arm!='pure') or (ref=='empty' and arm in policy.ARMS):
                s['vs_'+ref]=policy.paired_f1(details[ref],details[arm])
        scores[arm]=s
    write(folder/'details.json',details)
    write(folder/'results.json',dict(questions=len(order),scores=scores,publication=vr.sha(folder/'publication.json'),
                                   details=vr.sha(folder/'details.json'),decisions=vr.sha(folder/'decisions.json')))
