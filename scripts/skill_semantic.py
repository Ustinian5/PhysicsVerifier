"""Blind two independent physics referees to methods, groups and previous verdicts."""
import argparse
import json
import re
import time
from threading import Lock
from concurrent.futures import ThreadPoolExecutor
import httpx
from dotenv import dotenv_values
from scripts import skill_causality as c, author_skill_supplements as author
from scripts.response_stream import read_response_stream

read, write, sha, digest, require = c.read,c.write,c.sha,c.digest,c.require
_QUOTA_LOCK = Lock()
MODELS = [('gpt-6.2-astra','medium'),('gpt-6.1-sol','high')]


def focus_entries(source):
    from scripts import skill_focus as focus
    focus.prepare(source)
    require(sha(source/'published.json')==read(source/'readout.json')['published'],'Changed findings')
    pub=read(source/'published.json')
    bykey={(x['id'],x['arm']):x['diagnostics'] for x in pub}
    entries=[]
    for paper,marks,items,_ in focus.selection(source):
        row=paper['row']
        sid=row['id']
        steps=c.app.study.claim_passages(row['prediction'])
        target={steps[x['target']-1].strip():x['root'] for x in items}
        excerpts={steps[m-1].strip() for m in marks}
        require(len(excerpts)==len(marks),'Ambiguous excerpt')
        arms={g:bykey[sid,g] for g in c.ARMS}
        pool={digest(x):x for findings in arms.values() for x in findings}
        order=sorted(pool)
        candidates=[dict(id=i+1,**pool[key]) for i,key in enumerate(order)]
        require(all(x['evidence']['quote'] in excerpts for x in candidates),'Unknown passage')
        data={k:row[k] for k in ('question','context','prediction')}
        data.update(roots=[r for r in row['roots'] if r['root_id'] in target.values()],candidates=candidates)
        require(len(data['roots'])==len(items),'Incorrect reference set')
        entries.append(dict(id=sid,panel=paper['panel'],data=data,
                            expected=[target.get(x['evidence']['quote']) for x in candidates],
                            arms={g:[order.index(digest(x))+1 for x in dx] for g,dx in arms.items()}))
    require(len(entries)*len(c.ARMS)==len(bykey)==len(pub),'Coverage drift')
    return entries


def previous_claims(folder,entries):
    """Keep only the 39 single-claim decisions, excluding all shared first-pass calls."""
    record=read(folder/'attempts/1/replay.json')
    require(record==dict(result=sha(folder/'scores.json'),freeze=sha(folder/'freeze.json')) and
            record['result']=='21ee97927d172706c61ff537f5b6f9d943950f60b95795904d930065278f5769' and
            record['freeze']=='5296843e4292111611d2f6afe935da1fb80481a7bab1586c4e402a8d3950c753' and
            read(folder/'freeze.json')['bindings']==sha(folder/'bindings.json'),'Changed prior review')
    previous=read(folder/'bindings.json')
    for mode in [m for m,_ in MODELS]+['consensus','location']:
        path=folder/(mode+'.json')
        expected=('ec421148ea4e3ef1c9cabe79e441e0155f48523ab451c988f969ed1b4b5ee7f7' if mode=='location'
                  else '470b8f31f59be1e04b9cbab8ad4fb5895e1af4d7349e2027688c1d53ae211cff')
        require(sha(path)==expected,'Changed per-paper decisions')
        scores=read(path)
        for pos,(e,old) in enumerate(zip(entries,previous,strict=True)):
            require(e['id']==old['id'] and e['data']['roots']==old['data']['roots'],'Changed paper')
            first=old['locked'][mode]
            saved=e.setdefault('carried',{}).setdefault(mode,{})
            for g in c.ARMS:
                score=scores[g][pos]
                count=len(old['arms'][g])
                roots=set(score['roots'])-set(first['roots'])
                available={old['expected'][k-1] for k in old['arms'][g]}
                require(score['id']==e['id'] and score['locatable']==count+first['count']
                        and set(first['roots'])<=set(score['roots']) and roots<=available
                        and not available.intersection(e['expected'])-{None},'Overlapping claim sets')
                saved[g]=dict(count=count,roots=sorted(roots))


def isolate_entries(source):
    from scripts import skill_isolate as isolate, skill_focus as focus
    complete=source.name=="causal-complete"
    jobs=isolate.prepare(source)
    require(sha(source/'published.json')==read(source/'readout.json')['published'],'Changed proposals')
    records=read(source/'published.json')
    require([(v['id'],v['arm']) for v in records]==list(jobs),'Unpaired isolated proposals')
    bykey={(v['id'],v['arm']):v['diagnostics'] for v in records}
    prior=source.parent/focus.NAME/'semantic-focus'
    require(sha(prior/'scores.json')=='8e74fcce4ac731afaed6df7e517c865dd93c378872dd8f9cbfac6eea0bf27c39','Original score changed')
    entries=focus_entries(source.parent/focus.NAME)
    require(read(prior/'bindings.json')==entries,'Original binding changed')
    for pos,(e,(p,marks,items,_)) in enumerate(zip(entries,focus.selection(source),strict=True)):
        sid=e['id']
        require(p['row']['id']==sid,'Changed order')
        steps=c.app.study.claim_passages(p['row']['prediction'])
        roots={steps[x['target']-1].strip():x['root'] for x in items}
        locked=[e['data']['candidates'][idx-1] for idx in e['arms']['empty']]
        seen={z['evidence']['quote'] for z in locked}
        arms={g:[] for g in c.ARMS}
        for n in marks:
            q=steps[n-1].strip()
            if (q in seen)!=complete:
                continue
            for g in c.ARMS:
                ds=bykey[sid+'_'+str(n),g]
                require(len(ds)<=1 and all(dx['evidence']['quote']==q for dx in ds),'Unbound diagnostic')
                arms[g].extend(ds)
        pool={digest(x):x for ds in arms.values() for x in ds}
        order=sorted(pool)
        candidates=[dict(id=i+1,**pool[key]) for i,key in enumerate(order)]
        e['data']['candidates']=candidates
        e['expected']=[roots.get(x['evidence']['quote']) for x in candidates]
        e['arms']={g:[order.index(digest(x))+1 for x in ds] for g,ds in arms.items()}
        if complete:
            continue
        e['locked']={m:dict(roots=read(prior/(m+'.json'))['empty'][pos]['roots'],
                            count=len(locked)) for m in [k for k,_ in MODELS]+['consensus','location']}
    if complete:
        previous_claims(source.parent/'causal-quote/semantic-quote',entries)
    return entries


def independent_entries(source):
    from scripts.skill_independent_run import D,VERSION
    scope=read(D/'binding.json')
    require(scope['segments'] in (['a'],['a','b']) and scope['review']==sha(D/'review.json')
            and scope['scope']==sha(D/'partition.json'),'Incomplete or altered selection')
    papers=[]
    entries=[]
    for segment in scope['segments']:
        folder=source.parent/(VERSION+'-'+segment)
        freeze=read(D/(folder.name+'.json'))
        require(sha(folder/'visible.json')==freeze['visible'] and read(folder/'freeze.json')==freeze,
                'Incorrect test binding')
        group=read(folder/'judging_only.json')
        visible=[dict(row={k:p['row'][k] for k in ('id','question','context','prediction')},
                      cards=p['cards']) for p in group]
        require(read(folder/'visible.json')==visible,'Mismatched private and visible papers')
        if segment=='a':
            require(read(D/'sealed_a.json')==dict(result=sha(folder/'readout.json'),freeze=sha(folder/'freeze.json')),
                    'Changed sealed first segment')
            require(digest(group)==read(D/'initial.json')['reference'],'Changed early cohort')
        papers.extend(group)
        entries.extend(independent_segment(folder,group))
    require(digest(papers)==scope['reference'] and len({e['id'] for e in entries})==len(papers),
            'Missing or repeated paper')
    return entries


def independent_segment(source,papers):
    report=read(source/'readout.json')
    require(sha(source/'published.json')==report['published']==report['verify']['published'],
            'Unverified diagnostics')
    ids=[p['row']['id'] for p in papers]
    selected={}
    for step,arms in [('first',['pure']),('discover',c.ARMS),('verify',c.ARMS)]:
        path=source/step/'published.json'
        require(sha(path)==report[step]['published'],'Changed proposals')
        items=read(path)
        mapping={(x['id'],x['arm']):x['diagnostics'] for x in items}
        require(len(mapping)==len(items) and set(mapping)=={(sid,g) for sid in ids for g in arms},
                'Incomplete paired review')
        selected[step]=mapping
    entries=[]
    for p in papers:
        row=p['row']
        sid=row['id']
        first=selected['first'][sid,'pure']
        arms={'pure':first}
        for g in c.ARMS:
            arms[g]=first+selected['verify'][sid,g]
            arms['draft_'+g]=first+selected['discover'][sid,g]
        pool={digest(x):x for items in arms.values() for x in items}
        order=sorted(pool)
        data={k:row[k] for k in ('question','context','prediction','roots')}
        data['candidates']=[dict(id=n+1,**pool[h]) for n,h in enumerate(order)]
        entries.append(dict(id=sid,panel='independent',data=data,
                            arms={g:[order.index(digest(x))+1 for x in items] for g,items in arms.items()}))
    return entries


def prepare(source, batch):
    if batch=='independent':
        return independent_entries(source)
    if batch in ('isolate','quote','complete'):
        return isolate_entries(source)
    if batch=='focus':
        return focus_entries(source)
    papers = read(source/'bundle.json')
    require(sha(source/'bundle.json')==read(c.DESIGN/'original.json')['bundle'],'Cohort changed')
    labels = {}
    for version in (['parallel','reverse'] if batch=='prior' else [batch]):
        path = source/(version+'.json' if batch=='prior' else 'published.json')
        if batch=='prior':
            expected = read(c.app.DESIGN/'stability_results.json')[version]['files']['published.json']
        else:
            expected = read(source/'readout.json')['published']
        require(sha(path)==expected,'Unverified proposals')
        for q in read(path):
            key = (version+'_' if batch=='prior' else '')+q['arm']
            labels.setdefault(key,{})[q['id']]=q['diagnostics']
    require(len(labels)==(4 if batch=='prior' else 3),'Missing comparison')
    entries = []
    for p in papers:
        row=p['row']
        first=p['first']['diagnostics']
        arms={g:first+byid[row['id']] for g,byid in labels.items()}
        arms['pure']=first
        pool={digest(x):x for items in arms.values() for x in items}
        ordered=sorted(pool)
        candidates=[dict(id=i+1,**pool[k]) for i,k in enumerate(ordered)]
        data={k:row[k] for k in ('question','context','prediction','roots')}
        data['candidates']=candidates
        entries.append(dict(id=row['id'],panel=p['panel'],data=data,
                  arms={g:[ordered.index(digest(x))+1 for x in items] for g,items in arms.items()}))
    return entries


def packet(data,model,effort):
    items=data['candidates']
    if model==MODELS[1][0]:
        items=list(reversed(items))
    return dict(model=model,reasoning=dict(effort=effort),tools=[],stream=True,store=False,
                max_output_tokens=16384,instructions=(c.DESIGN/'judge.txt').read_text().strip(),
                input=[dict(role='user',content=json.dumps(dict(data,candidates=items),ensure_ascii=False))])


def parse(response,body,data):
    require(response.get('model')==body['model'] and response.get('status')=='completed' and
            response.get('reasoning',{}).get('effort')==body['reasoning']['effort'],'Invalid referee response')
    content=''.join(p['text'] for m in response['output'] if m['type']=='message'
                    for p in m['content'] if p['type']=='output_text')
    # A stored response duplicated a null token between a numeric ID and its root.
    # Only remove the malformed delimiter. The full sequence and all fields must validate.
    content=re.sub(r'("id":\d+)":null,"root":null,',r'\1,"root":null,',content)
    content=re.sub(r'("id":\d+)":,"root":',r'\1,"root":',content)
    grades=c.base.checker.parse_json(content)['grades']
    roots={x['root_id'] for x in data['roots']}
    require(sorted(g['id'] for g in grades)==list(range(1,len(data['candidates'])+1)),'Missing grade')
    for g in grades:
        # A named topic on a negative verdict is not a credited refutation.
        if g['status'] in ('invalid','other','uncertain') and g['root'] in roots:
            g['rejected_root']=g['root']
            g['root']=None
        require(type(g['id']) is int and g['status'] in ('correct','other','invalid','uncertain') and
                (g['root'] in roots if g['status']=='correct' else g['root'] is None) and
                isinstance(g['reason'],str) and g['reason'].strip(),'Invalid grade')
    return sorted(grades,key=lambda g:g['id'])


def grade(job,settings):
    folder,body,data=job
    write(folder/'request.json',body)
    quota_flag=folder.parent.parent/'primary_quota_failed.json'
    for attempt in range(8):
        slot = ('OPENAI_API_KEY','BACKUP')[attempt%2]
        if not settings.get(slot):
            continue
        suffix = '' if attempt<2 else '-retry'+str(attempt//2)
        path=folder/(slot+suffix+'.json')
        if not path.exists():
            if slot=='OPENAI_API_KEY' and quota_flag.exists():
                continue
            if attempt>=2:
                time.sleep(min(90,10*2**(attempt//2)))
            rec=dict(request=digest(body),started=time.time(),slot=slot)
            write(path,rec)
            with httpx.Client(headers={'Authorization':'Bearer '+settings[slot]},follow_redirects=False) as client:
                try:
                    with client.stream('POST',author.URL+'/responses',json=body,timeout=1200) as response:
                        read_response_stream(response,rec,path,started=time.monotonic(),timeout=1200,save=author.node.host.vr.atomic)
                except httpx.HTTPStatusError:
                    pass
        rec=read(path)
        require(rec['request']==digest(body),'Referee input changed')
        err=((rec.get('response') or {}).get('error') or {}).get('code')
        if rec.get('http_status')==429 or err=='rate_limit_exceeded':
            continue
        if (rec.get('http_status')==402 or err=='pre_consume_token_quota_failed') and slot=='OPENAI_API_KEY':
            with _QUOTA_LOCK:
                write(quota_flag,dict(unavailable=True))
            continue
        grades=parse(rec.get('response') or {},body,data)
        write(folder/'grades.json',dict(grades=grades,receipt=sha(path)))
        return
    raise ValueError('No available project credential')


def summarize(entries,out):
    scores={}
    arms=list(entries[0]['arms'])
    modes=[m for m,_ in MODELS]+['consensus']
    if 'expected' in entries[0]:
        modes.append('location')
    for mode in modes:
        rows={g:[] for g in arms}
        for i,entry in enumerate(entries):
            decisions=[]
            if entry['data']['candidates']:
                for m,_ in MODELS:
                    if mode in ('consensus',m):
                        decisions.append(read(out/m/str(i)/'grades.json')['grades'])
            for g,indices in entry['arms'].items():
                locked=entry.get('locked',{}).get(mode,dict(roots=[],count=0))
                if 'carried' in entry:
                    locked=entry['carried'][mode][g]
                keys=set(locked['roots'])
                for idx in indices:
                    votes={q[idx-1]['root'] for q in decisions}
                    if 'expected' in entry:
                        expected=entry['expected'][idx-1]
                        if mode=='location':
                            votes={expected}
                        elif votes!={expected}:
                            continue
                    if len(votes)==1 and None not in votes:
                        keys.update(votes)
                rows[g].append(dict(id=entry['id'],gt=len(entry['data']['roots']),locatable=len(indices)+locked['count'],
                                    hits=len(keys),roots=sorted(keys)))
        write(out/(mode+'.json'),rows)
        panels={}
        for panel in (['all'] if entries[0]['panel']=='independent' else ['all','fresh-operations','pooled-operations']):
            subset={g:[z for z,e in zip(items,entries,strict=True) if panel=='all' or e['panel']==panel]
                    for g,items in rows.items()}
            summary={}
            for g,items in subset.items():
                h,n,b=(sum(r[k] for r in items) for k in ('hits','locatable','gt'))
                summary[g]=dict(hits=h,published=n,gt=b,precision=h/n if n else 0,recall=h/b,f1=2*h/(n+b))
            comparisons={g+'_vs_'+other:c.base.paired_f1(subset[other],subset[g]) for g in arms
                    if g.endswith('skill') for other in (g[:-5]+'empty',g[:-5]+'title') if other in arms}
            panels[panel]=dict(scores=summary,comparisons=comparisons)
        scores[mode]=panels
    write(out/'scores.json',scores)


def reuse_grades(source,out,entries):
    # The merger only selects from the sealed proposals, so no referee may be resampled.
    sources=[]
    for batch in ('original','execute'):
        previous=source.parent/('causal-'+batch)
        folder=previous/('semantic-'+batch)
        require(sha(previous/'published.json')==read(source/'freeze.json')['sources'][batch],
                'Proposal source drift')
        require(read(folder/'freeze.json')['bindings']==sha(folder/'bindings.json'),'Changed grading entries')
        require((folder/'scores.json').is_file(),'Original grading incomplete')
        sources.append((folder,read(folder/'bindings.json')))
    for i,entry in enumerate(entries):
        if not entry['data']['candidates']:
            continue
        for model,_ in MODELS:
            evidence={}
            for folder,records in sources:
                prior=records[i]
                require(prior['id']==entry['id'] and prior['data']['roots']==entry['data']['roots'],
                        'Unpaired semantic review')
                if not prior['data']['candidates']:
                    continue
                grades=read(folder/model/str(i)/'grades.json')['grades']
                for item,grade in zip(prior['data']['candidates'],grades,strict=True):
                    require(grade['id']==item['id'],'Incorrect judgment reference')
                    key=digest({k:v for k,v in item.items() if k!='id'})
                    evidence.setdefault(key,[]).append(grade['root'])
            retained=[]
            for item in entry['data']['candidates']:
                decisions=evidence[digest({k:v for k,v in item.items() if k!='id'})]
                retained.append(dict(id=item['id'],root=decisions[0] if len(set(decisions))==1 else None,
                                     decisions=decisions))
            write(out/model/str(i)/'grades.json',dict(grades=retained))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['run','confirm'])
    parser.add_argument('--batch',choices=['prior','original','execute','combine','local','focus','isolate','quote','complete','independent'],required=True)
    parser.add_argument('--attempt',type=int,required=True)
    args=parser.parse_args()
    node=author.node
    node.check_host()
    source=node.RUNS/'skill_transfer_inputs'/'english_blind_verifier'/c.app.study.AREA/(c.NAME if args.batch=='prior' else 'causal-'+args.batch)
    if args.batch=='independent':
        from scripts.skill_independent_run import VERSION
        source=source.parent/VERSION
    out=source/('semantic-'+args.batch)
    entries=prepare(source,args.batch)
    write(out/'bindings.json',entries)
    jobs=[] if args.batch=='combine' else [(out/m/str(i),packet(e['data'],m,f),e['data']) for i,e in enumerate(entries)
          if e['data']['candidates'] for m,f in MODELS]
    write(out/'freeze.json',dict(bindings=sha(out/'bindings.json'),method=sha(c.DESIGN/'judging.md'),
                                   requests=[digest(b) for _,b,_ in jobs]))
    def run(folder):
        if args.batch=='combine':
            reuse_grades(source,out,entries)
            summarize(entries,out)
            write(folder/'replay.json',dict(result=sha(out/'scores.json'),freeze=sha(out/'freeze.json')))
            return
        settings=dotenv_values(c.base.cohort.PROJECT/'.env',interpolate=False)
        require(settings['OPENAI_BASE_URL'].rstrip('/')==author.URL,'Endpoint changed')
        for i in range(0,len(jobs),2):
            with ThreadPoolExecutor(max_workers=2) as executor:
                fs=[executor.submit(grade,job,settings) for job in jobs[i:i+2]]
                for f in fs:
                    f.result()
            node.host.vr.atomic(out/'progress.json',dict(done=i+len(fs),total=len(jobs),unix=time.time()))
        summarize(entries,out)
        write(folder/'replay.json',dict(result=sha(out/'scores.json'),freeze=sha(out/'freeze.json')))
    author.detached(out,args.attempt,sha(out/'freeze.json'),run,args.action=='confirm',check_host=node.check_host)


if __name__=='__main__':
    main()
