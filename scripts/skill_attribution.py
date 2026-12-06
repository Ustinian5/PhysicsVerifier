"""Retrospective audit of frozen semantic votes. No model calls or selection for production."""
import argparse
import re
from scripts import skill_semantic as sem

c = sem.c
read, write, sha, digest, require = c.read, c.write, c.sha, c.digest, c.require
FIT = c.DESIGN/'fit.md'


def targets(papers):
    keys = sorted(read(c.app.study.DESIGN/'operation_inputs.json'))
    selected = {}
    for line in FIT.read_text().splitlines():
        if not re.match(r'^\| \d', line):
            continue
        i, rid, index, status, note = [v.strip() for v in line.strip('|').split('|')]
        p = papers[int(i)]
        key = (p['row']['id'], rid)
        require(key not in selected and note and status in ('直接','迁移','不符'), 'Invalid fit row')
        require(keys[int(index)] in [digest({k:v[k] for k in ('title','text')}) for v in p['cards']],
                'Unseen rule')
        require(rid in {r['root_id'] for r in p['row']['roots']}, 'Unknown root')
        selected[key] = status
    for panel in ('fresh-operations','pooled-operations'):
        group = {p['row']['id']:sorted(r for sid,r in selected if sid==p['row']['id'])
                 for p in papers if p['panel']==panel}
        require(digest(group)==read(c.app.study.DESIGN/(panel+'.json'))['designated'], 'Changed targets')
    return selected


def hits(rows):
    return {g:{(r['id'],rid) for r in items for rid in r['roots']} for g,items in rows.items()}


def audit(rows, selected):
    matched = hits(rows)
    result = {}
    for g,roots in matched.items():
        delta = (roots-matched['pure']) & selected.keys()
        result[g] = dict(new_targets=len(delta), direct=sum(selected[x]=='直接' for x in delta))
        if g.endswith('skill'):
            unique = delta - matched[g[:-5]+'empty'] - matched.get('title',set())
            result[g]['exclusive_targets'] = sorted('/'.join(x) for x in unique)
    return result


def ceiling(rows):
    # Perfect access to the blinded grades is unavailable at inference time.
    answer = {}
    for g,items in rows.items():
        gt, kept, n = 0, 0, 0
        for r,first in zip(items,rows['pure'],strict=True):
            require(r['id']==first['id'] and r['gt']==first['gt'] and
                    set(first['roots'])<=set(r['roots']), 'Missing locked diagnosis')
            gt += r['gt']
            kept += first['locatable'] + len(set(r['roots'])-set(first['roots']))
            n += len(set(r['roots']))
        answer[g] = dict(hits=n, kept=kept, gt=gt, f1=2*n/(gt+kept))
    return answer


def proposals(root):
    source = root/'causal-combine'
    combined = sem.prepare(source,'combine')
    originals = [sem.prepare(root/('causal-'+v),v) for v in ('original','execute')]
    for entry,left,right in zip(combined,*originals,strict=True):
        require(entry['id']==left['id']==right['id'],'Unpaired proposals')
        pooled = {}
        arms = {g:[] for g in entry['arms']}
        for part in [left,right]:
            for g,ids in part['arms'].items():
                for i in ids:
                    obj={k:v for k,v in part['data']['candidates'][i-1].items() if k!='id'}
                    k=digest(obj)
                    pooled[k]=obj
                    if k not in arms[g]:
                        arms[g].append(k)
        order=sorted(pooled)
        entry['data']['candidates']=[dict(id=i+1,**pooled[k]) for i,k in enumerate(order)]
        entry['arms']={g:[order.index(k)+1 for k in ids] for g,ids in arms.items()}
        require(len(entry['arms']['pure'])==len(left['arms']['pure']), 'Duplicate first finding')
    return combined


def run(root,out,batches,signature):
    selected=targets(read(root/'causal-original/bundle.json'))
    report=dict(fit=sha(FIT), batches={})
    for name in batches:
        source=root/('causal-original' if name=='prior' else 'causal-'+name)
        folder=source/('semantic-'+name)
        require(read(folder/'freeze.json')['bindings']==sha(folder/'bindings.json') and
                sem.prepare(source,name)==read(folder/'bindings.json'), 'Drifting evidence')
        result=read(folder/'scores.json')
        require(any(read(p)['result']==sha(folder/'scores.json') for p in (folder/'attempts').glob('*/replay.json')),
                'Missing server readout')
        report['batches'][name]=dict(scores=sha(folder/'scores.json'), freeze=sha(folder/'freeze.json'),
            all={k:v['all'] for k,v in result.items()}, targets=audit(read(folder/'consensus.json'),selected),
            panels={k:v['comparisons'] for k,v in result['consensus'].items() if k!='all'},
            calls=len(read(folder/'freeze.json')['requests']),
            generation=None if name=='prior' else read(source/'readout.json'))
    entries=proposals(root)
    write(out/'bindings.json',entries)
    sem.reuse_grades(root/'causal-combine',out,entries)
    sem.summarize(entries,out)
    report['original_execute_union']={}
    for mode in ['consensus']+[m for m,_ in sem.MODELS]:
        rows=read(out/(mode+'.json'))
        report['original_execute_union'][mode]=dict(oracle=ceiling(rows),targets=audit(rows,selected))
    report['input']=signature
    write(out/'report.json',report)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=['run','confirm'])
    parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--final',action='store_true')
    args=parser.parse_args()
    node=sem.author.node
    node.check_host()
    root=node.RUNS/'skill_transfer_inputs'/'english_blind_verifier'/c.app.study.AREA
    batches=['prior','original','execute','combine']+(['local'] if args.final else [])
    signature=digest([sha(FIT),sha(c.DESIGN.parent.parent/'scripts/skill_attribution.py'),batches,
            [sha(root/('causal-original' if v=='prior' else 'causal-'+v)/('semantic-'+v)/'scores.json') for v in batches]])
    dest=root/('attribution-final' if args.final else 'attribution-pool')
    def work(folder):
        run(root,dest,batches,signature)
        write(folder/'replay.json',dict(result=sha(dest/'report.json'),input=signature))
    sem.author.detached(dest,args.attempt,signature,work,args.action=='confirm',check_host=node.check_host)


if __name__=='__main__':
    main()
