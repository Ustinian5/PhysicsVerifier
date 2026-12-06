"""Join public test receipts to actual publications and score each retained diagnostic once."""
from pathlib import Path
from collections import Counter
import json

from scripts.skill_route_trace import NAME, ARMS, read, digest, sha, require, base, a


def before_merge(directory, papers, records, arm):
    decisions = read(directory/'scoring/decisions.json')
    rows = []
    for p in papers:
        row = p['row']
        ds = [d for q in ('witness','compact') for d in records[row['id'],arm,q]['diagnostics']]
        votes = [decisions[digest([row['id'],base.judge.lines.messages(row,d)])] for d in ds]
        item = dict(p['first'],diagnostics=p['first']['diagnostics']+ds)
        rows.append(a.score(row,item,p['votes']+votes))
    return base.judge.judge.match.summarize(rows)


def links(directory):
    papers = read(directory/'data.json')['papers']
    details = read(directory/'details.json')
    merged = read(directory/'merged.json')
    records = {(x['id'], x['arm'], x['route']): x for x in read(directory/'proposals.json')}
    require(len(records)==4*len(papers)==132, 'Missing route output')
    for (sid,arm,route),rec in records.items():
        folder=directory/route/arm/sid
        require(sha(folder/'result.json')==rec['sha256'],'Changed response')
        if rec['diagnostics'] and not rec['trace']:
            # Recover public fields using the same JSON escape handling as inference.
            content=base.transport.base.r.parse_json(read(folder/'response.json')['content'])
            tests=content['tests' if route=='witness' else 'additions']
            require(all(x.get('source')=='independent' and not x.get('operation') for x in tests),
                    'Recovered card needs verification')
            rec['trace']=[dict(x,verified_quote=False) for x in tests]
    stats, gains = {}, {}
    for label, rows in details.items():
        scores = read(directory/'readout.json')['scores'][label]
        require(scores == base.judge.judge.match.summarize(rows), 'Score drift')
        totals = Counter()
        retained = []
        for i,(p,row) in enumerate(zip(papers, rows, strict=True)):
            sid = p['row']['id']
            require(row['id']==sid, 'Incorrect row')
            if label=='pure':
                continue
            mode,arm = label.split('_')
            selected = {}
            for route in (('witness','compact') if mode=='dual' else [mode]):
                rec = records[sid,arm,route]
                totals['failed_inputs'] += rec['failed']
                for diag in rec['diagnostics']:
                    matches=[x for x in rec['trace'] if str(x.get('message','')).strip()==diag['message']]
                    trace=matches[0] if len(matches)==1 else {}
                    selected.setdefault(digest(diag),(route,trace))
            ds = merged[2*i+ARMS.index(arm)] if mode=='dual' else records[sid,arm,mode]['diagnostics']
            n0=len(p['first']['diagnostics'])
            require(n0+len(ds)==row['published'],'Unbound publication')
            prior = {m['root_id'] for m in details['pure'][i]['matches']}
            require(prior.issubset({m['root_id'] for m in row['matches']}),'Lost first-review match')
            for d in ds:
                _,tr=selected[digest(d)]
                totals['reports']+=1
                totals['claimed']+=tr.get('source')=='skill'
                totals['quoted']+=bool(tr.get('verified_quote'))
                totals['missing_trace']+=tr.get('source') not in ('skill','independent')
            for match in row['matches']:
                root=match['root_id']
                if root in prior:
                    continue
                idx=int(match['review_id'])-n0
                require(0<=idx<len(ds),'Unexpected reassignment')
                diag=ds[idx]
                route,tr=selected[digest(diag)]
                retained.append(dict(i=i,root=root,source=tr.get('source'),route=route,card=tr.get('card'),
                                     operation=tr.get('operation'),comparison=tr.get('comparison'),
                                     quoted=tr.get('verified_quote'),index=idx,report=digest(diag)))
        gains[label]=retained
        stats[label]=dict(counts=dict(totals),scores=scores)
        if label!='pure':
            stats[label]['vs_direct']=base.paired_f1(details['pure'],rows)
            if label.endswith('_skill'):
                stats[label]['vs_empty']=base.paired_f1(details[label.replace('_skill','_empty')],rows)
    for label,items in gains.items():
        if label.endswith('_skill'):
            for item in items:
                item['also_empty']=[k for k,v in gains.items() if k.endswith('_empty')
                                    and any(m['root']==item['root'] for m in v)]
    unfiltered={arm:before_merge(directory,papers,records,arm) for arm in ARMS}
    return dict(stats=stats,gains=gains,unfiltered=unfiltered,sha256={k:sha(directory/k) for k in
                ['data.json','freeze.json','details.json','readout.json','merged.json','proposals.json']})


if __name__=='__main__':
    out=Path('results/qwen30b_step_verifier/english_blind_verifier')/NAME
    print(json.dumps(links(out),ensure_ascii=False,sort_keys=True,indent=2))
