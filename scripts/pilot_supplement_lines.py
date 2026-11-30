"""Confirm line-grounded challenges and the original empty-material counterfactual on fresh families."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import re
from unittest.mock import patch

import httpx

from scripts import pilot_blind_supplement as first

vr, final, native, node, wire = first.vr, first.final, first.native, first.node, first.wire
OUT = first.OUT/'line_confirmation'
SALT = 'line-grounding-confirmation-20261130'
PROMPT = first.CHALLENGE.split('If a requested result is absent')[0] + (
    'The submission is numbered by original lines. Return the finding, the first and last '
    'line numbers of a continuous passage in the submission, the requested result and your '
    'self-contained check. For a missing result, locate the submitted conclusion. '
    'When no error is demonstrated return no_error, line numbers 0, and empty evidence fields.')
LINE = first.schema('finding',['error','no_error'],['requested_result','check'])
for field in ['line_start','line_end']:
    LINE['properties'][field]={'type':'integer'}
    LINE['required'].append(field)


def prepare():
    parent=vr.read(first.OUT/'design.json')
    final.require(vr.sha(first.SOURCE/'metrics.json')==parent['archive_sha256'],'Different formal release')
    files=vr.read(first.SOURCE/'metrics.json')['files']
    cfg=vr.read(first.SOURCE/'plan.json')['configuration']
    labels=vr.read(first.SOURCE/'labels_private.json')
    rows=final.eligible_inputs(vr.read(first.SOURCE/'inputs.json'),cfg)
    famfile=first.archive.family.original.RESULTS/first.archive.family.FAMILIES
    final.require(vr.sha(famfile)==first.archive.family.FAMILIES_SHA,'Different family registry')
    fam={q:g['id'] for g in vr.read(famfile)['components'] for q in g['members']}
    used=set(vr.read(first.archive.OUT/'cohort.json')['final_structured'])
    used.update(s for ids in parent['cohorts'].values() for s in ids)
    sample=vr.read(first.OUT/'material_sample.json')
    used.update(e['id'] for bank in sample.values() for items in bank['examples'].values() for e in items)
    families={fam[s] for s in used}
    cohort=[]
    for row in sorted(rows,key=lambda v:vr.digest([SALT,v['id']])):
        sid=row['id']
        if fam[sid] in families or labels[sid]['verdict']!=('incorrect','correct')[len(cohort)%2]:
            continue
        if first.SENSITIVE.search(wire.compact(row)):
            continue
        banks={a:first.packet(row,a,files) for a in first.policy.ARMS}
        if any(first.SENSITIVE.search(wire.compact(m)) for m,_ in banks.values()):
            continue
        pure=first.source_path(sid,'pure')
        final.require(first.policy.verdict(first.frozen(pure,files)) in ('correct','incorrect'),'Missing original baseline')
        cohort.append(dict(id=sid,family=fam[sid],row=vr.digest(row),pure=vr.sha(pure),
                           packets={a:h for a,(_,h) in banks.items()}))
        families.add(fam[sid])
        if len(cohort)==64:
            break
    final.require(len(cohort)==64,'Incomplete confirmation set')
    final.immutable(OUT/'design.json',dict(cohort=cohort,salt=SALT,code=vr.sha(Path(__file__)),
        parent=vr.sha(first.OUT/'design.json'),previous_result=vr.sha(first.OUT/'results.json'),
        material_audit=vr.sha(first.OUT/'material_sample.json'),archive=parent['archive_sha256'],
        prompt=PROMPT,schema=LINE,cap=6144,previously_seen_families_excluded=len({fam[i] for i in used}),
        decision='Preserve every frozen incorrect verdict. For the line prompt require a valid continuous nonblank '
        'passage, requested result, and independent check. For the archived protocol use its original published verdict.',
        control='Line prompt: identical across four deliveries. Archived protocol: replace only the material array '
        'in each original CHECK with []; reuse identical requests. Keep original English queries, role, model, and cap.',
        comparison='Both methods fixed before inference. Report all three banks vs pure and matched empty; differences '
        'conditional on this exploratory benchmark. No selection or retuning on this confirmation set.'))


def empty_request(body):
    result=deepcopy(body)
    message=result['messages'][-1]
    s=message['content']
    offset=re.match(r'\{"stage"\s*:\s*"CHECK"\s*,\s*"Reference material"\s*:\s*',s)
    final.require(offset is not None,'Unknown material envelope')
    start=offset.end()
    materials,length=json.JSONDecoder().raw_decode(s[start:])
    final.require(isinstance(materials,list),'Malformed historical materials')
    message['content']=s[:start]+'[]'+s[start+length:]
    final.require(json.JSONDecoder().raw_decode(message['content'])[0]=={'stage':'CHECK','Reference material':[]},
                  'Empty control changed another field')
    return result


def outcomes(row, arms, actual):
    result={}
    for name,binding in arms.items():
        if binding.get('reuse') is not None:
            result[name]=dict(upgrade=binding['reuse'],state='reused')
            continue
        record=actual(binding['key'])
        data=record.get('output',{})
        if name.startswith('line/'):
            if data.get('finding')!='error':
                result[name]=dict(upgrade=False,state='no_error' if data else 'content_failure')
                continue
            start,end=data['line_start'],data['line_end']
            lines=row['prediction'].splitlines()
            passage='\n'.join(lines[start-1:end]) if 1<=start<=end<=len(lines) else ''
            ok=bool(passage.strip() and data['check'].strip() and data['requested_result'].strip())
            result[name]=dict(upgrade=ok,state='grounded' if ok else 'unusable_evidence',line_start=start,line_end=end,
                              source_sha256=vr.digest(passage) if ok else None)
        else:
            result[name]=dict(upgrade=data.get('verdict')=='incorrect',state=data.get('verdict','content_failure'))
    return result


def jobs(row, spec, files):
    sid=row['id']
    original=first.source_path(sid,'pure')
    final.require(vr.digest(row)==spec['row'] and vr.sha(original)==spec['pure'],'Candidate or pure output changed')
    bases=first.policy.verdict(vr.read(original))
    if bases=='incorrect':
        return {},{}
    final.require(bases=='correct','Invalid protected baseline')
    banks={'empty':[]}
    bindings, bodies={},{}
    for arm in first.policy.ARMS:
        materials,sha=first.packet(row,arm,files)
        final.require(sha==spec['packets'][arm],'Different frozen delivery')
        banks[arm]=materials
        path=first.source_path(sid,arm)
        wrong=first.policy.verdict(first.frozen(path,files))=='incorrect'
        bindings['archive/'+arm]=dict(reuse=wrong)
        if not materials:
            bindings['empty_archive/'+arm]=dict(reuse=wrong)
            continue
        body=empty_request(first.frozen(path.parent/'check/request.json',files)['request'])
        key=vr.digest(body)
        bodies[key]=body
        bindings['empty_archive/'+arm]=dict(key=key)
    for arm,materials in banks.items():
        data=dict(question=row['question'],context=row['context'],
                  prediction_lines=list(enumerate(row['prediction'].splitlines(),1)),historical_material=materials)
        final.require(not first.SENSITIVE.search(wire.compact(data)), 'Restricted input')
        body=wire.make_body(PROMPT,data,LINE,6144)
        key=vr.digest(body)
        bodies[key]=body
        bindings['line/'+arm]=dict(key=key)
    return bindings,bodies


def worker(slot):
    node.node()
    folder=OUT/f'worker{slot}'
    folder.mkdir(exist_ok=True)
    signature=vr.sha(OUT/'design.json')
    design=vr.read(OUT/'design.json')
    final.require(design['code']==vr.sha(Path(__file__)) and design['archive']==vr.sha(first.SOURCE/'metrics.json'),
                  'Registered trial changed')
    with final.base.r.run_lock(folder/'active.lock'):
        final.base.runtime.wait_detached(folder,signature)
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
        files=vr.read(first.SOURCE/'metrics.json')['files']
        rows={r['id']:r for r in vr.read(first.SOURCE/'inputs.json')}
        tasks={}
        for i,spec in enumerate(design['cohort']):
            if i%4!=slot:
                continue
            sid=spec['id']
            bindings,bodies=jobs(rows[sid],spec,files)
            final.immutable(folder/'bindings'/(sid+'.json'),bindings)
            tasks.update(bodies)
        def call(key,url):
            body=tasks[key]
            def validate(output):
                spec=body['structured_outputs']['json']
                final.require(set(output)==set(spec['properties']),'Malformed answer')
                for k,v in spec['properties'].items():
                    expected=int if v['type']=='integer' else str
                    final.require(type(output[k]) is expected and ('enum' not in v or output[k] in v['enum']),'Bad field')
            return wire.one(folder,(key,body),client,url,tok,validate,OUT/'STOP')
        gpu=4+slot
        port=18348+slot
        plan=dict(configuration_sha256=signature,configuration=dict(api_base=f'http://127.0.0.1:{port}/v1',
                                                                      fixed_harmony_date=node.CHECK_DATE))
        with patch.object(wire,'DATE',node.CHECK_DATE),httpx.Client(trust_env=False) as client:
            pending=[]
            for key in tasks:
                try:
                    call(key,'')
                except wire.MissingResponse:
                    pending.append(key)
            if pending:
                with patch.object(native,'OUT',folder),patch.object(native,'PORT',port),native.service(plan,gpu),ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(lambda key:call(key,plan['configuration']['api_base']),pending))
        final.immutable(folder/'complete.json',dict(actual_requests=len(tasks),design=signature))


def score():
    signature=vr.sha(OUT/'design.json')
    design=vr.read(OUT/'design.json')
    labels=vr.read(first.SOURCE/'labels_private.json')
    rows={r['id']:r for r in vr.read(first.SOURCE/'inputs.json')}
    gold,base=[],[]
    names=['line/'+a for a in first.ARMS]+[k+'/'+a for k in ('archive','empty_archive') for a in first.policy.ARMS]
    pred={name:[] for name in names}
    statuses={name:Counter() for name in names}
    details={}
    actual=0
    for slot in range(4):
        proof=vr.read(OUT/f'worker{slot}/complete.json')
        final.require(proof['design']==signature,'Incomplete worker')
        actual+=proof['actual_requests']
    for i,spec in enumerate(design['cohort']):
        sid=spec['id']
        pure=first.policy.verdict(vr.read(first.source_path(sid,'pure')))
        gold.append(labels[sid]['verdict'])
        base.append(pure)
        folder=OUT/f'worker{i%4}'
        bindings=vr.read(folder/'bindings'/(sid+'.json'))
        result=outcomes(rows[sid],bindings,lambda k:vr.read(folder/'items'/k/'result.json'))
        final.require((pure=='incorrect' and not result) or set(result)==set(names),'Missing paired arm')
        details[sid]=result
        for name in names:
            data=result.get(name,dict(state='baseline_incorrect',upgrade=False))
            statuses[name][data['state']]+=1
            pred[name].append('incorrect' if data['upgrade'] else pure)
    def compare(left,right):
        a=[first.paired.f1_terms(g,v) for g,v in zip(gold,left)]
        b=[first.paired.f1_terms(g,v) for g,v in zip(gold,right)]
        return dict(first.paired.exact_swap(a,b),ci95_pp=first.paired.bootstrap(gold,a,b))
    result={'pure':first.metrics(gold,base)}
    for name in names:
        data=first.metrics(gold,pred[name])
        arm=name.split('/')[1]
        control='empty_archive/'+arm if name.startswith('archive/') else 'line/empty' if name.startswith('line/') else name
        data.update(vs_pure=compare(base,pred[name]),vs_matched_empty=compare(pred[control],pred[name]),states=dict(statuses[name]))
        result[name]=data
    final.immutable(OUT/'decisions.json',details)
    final.immutable(OUT/'results.json',dict(design=signature,total=len(base),actual_new_requests=actual,
                    decisions_sha256=vr.sha(OUT/'decisions.json'),scores=result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','confirm','run','score'])
    parser.add_argument('--slot',type=int,choices=range(4),default=0)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
    elif args.action=='confirm':
        node.confirm(OUT/f'worker{args.slot}',vr.sha(OUT/'design.json'))
    elif args.action=='run':
        worker(args.slot)
    else:
        score()
