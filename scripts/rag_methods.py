"""Source-only method extraction, then paired, one-method-per-call omission checks."""
import json
from scripts import rag_trace as t

read, write, sha, require = t.read, t.write, t.sha, t.require


def messages(prompt, data):
    text = json.dumps(data, ensure_ascii=False, sort_keys=True).replace('<|','\\u003c|')
    return [dict(role='system',content=prompt),dict(role='user',content=text)]


def prepare(results):
    old, rows, pub = t.audit.archive(results)
    out = old.parents[1]/'rag_methods_20261206'
    prompts = {k:(t.audit.DESIGN/(k+'.txt')).read_text() for k in ('extract','execute')}
    cases, targets = {'empty':None}, {}
    for sid in t.PILOT:
        _, history, target = read(old/'checks/expert'/sid/'request.json')['request']['messages']
        cases[sid] = json.loads(history['content'])['historical_library_case']['historical_review']
        targets[sid] = json.loads(target['content'])['current_submission']
    write(out/'freeze.json',dict(prompts=prompts,cases=t.digest(cases),targets=t.digest(targets),
          source=sha(old/'publication.json'),sample=list(t.PILOT),protocol=sha(t.base.DESIGN/'protocol.json'),
          code=sha(t.audit.Path(__file__)),runner=sha(t.audit.Path(t.__file__)),checks_per_arm=2))
    return out, (cases,targets,prompts), old, rows, pub


def methods(data):
    items = data['methods']
    if not isinstance(items,list) or len(items)!=2:
        raise ValueError('Expected two methods')
    for item in items:
        if not isinstance(item,dict) or any(not isinstance(item.get(k),str) or not item[k].strip()
                                           for k in ('trigger','operation','criterion')):
            raise ValueError('Incomplete method')
    return items


def check(data):
    ds = data['diagnoses']
    if (not isinstance(ds,list) or len(ds)>1 or bool(ds)!=(data.get('verdict')=='new_error')
            or (ds and not all(isinstance(x,str) and x.strip() for x in (ds[0],data.get('quote'))))):
        raise ValueError('Inconsistent diagnosis')
    return data


def measure(batch, endpoint, tokenizer=None, client=None):
    out, (cases,targets,prompts), old, rows, pub = batch
    cfg = read(t.base.DESIGN/'protocol.json')
    cfg = {k:cfg[k] for k in ('model','limits','fixed_harmony_date','max_tokens')}
    cfg.update(api_base=endpoint,online_reference_visible=False,freeze=read(out/'freeze.json'))
    plan = dict(configuration=cfg,configuration_sha256=t.digest(cfg))

    def call(stage,name,payload,validator):
        folder = out/stage/name
        require(client is not None or (folder/'result.json').is_file(),'Missing response')
        result = t.base.transport.request_once(out,folder,messages(prompts[stage],payload),cfg['max_tokens'],
            validator,plan,tokenizer,client,available=cfg['limits']['request_timeout_seconds'])
        print(stage,name,result['status'],flush=True)
        return result['value']

    plans = {key:call('extract',key,dict(historical_review=case),methods) for key,case in cases.items()}
    write(out/'plans.json',plans)
    extra = {}
    for sid in t.PILOT:
        for arm in t.ARMS:
            items = plans[sid if arm=='rag' else 'empty']
            added, records = [], []
            for i,item in enumerate(items or []):
                method = {k:item[k] for k in ('trigger','operation','criterion')}
                payload = dict(method=method,current_submission=targets[sid],
                               earlier_findings=pub[sid]['pure']['diagnostics']+added)
                result = call('execute',f'{sid}-{arm}-{i+1}',payload,check)
                records.append(result)
                if result and result['diagnoses']:
                    added.append(dict(message=result['diagnoses'][0],evidence=dict(quote=result['quote'])))
            failed = not items or not all(records)
            write(out/'records'/f'{sid}-{arm}.json',records)
            extra[sid,arm] = dict(diagnostics=added,failed=failed,sha256=t.digest(records),
                                  status='content_failure' if failed else 'complete')
    t.score_extra(batch,extra,endpoint,tokenizer,client)
    merged = read(out/'merged.json')
    hits = {a:{m['root_id'] for row in v for m in row['matches']} for a,v in merged.items()}
    write(out/'difference.json',{arm:sorted(hits[arm]-hits[other]-hits['pure'])
                                 for arm,other in [('rag','empty'),('empty','rag')]})
