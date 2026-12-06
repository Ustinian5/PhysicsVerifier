"""Offline server-side comparison, after model release. No dependency on model endpoints."""
import argparse
from pathlib import Path
from scripts.pure_union import digest, hits, read, require, sha, write


def compare(out):
    frame = read(out/'data.json')
    freeze = read(out/'freeze.json')
    claimed = read(out/'historical_roots.json')
    result = read(out/'readout.json')
    require(sha(out/'data.json')==freeze['input'] and result['freeze']==sha(out/'freeze.json')
            and claimed['inventory']==digest(freeze['inventory']), 'Unbound inputs')
    ids = {g['error_id'] for r in frame['rows'] for g in r['gt']}
    require(len(ids)==freeze['roots'],'Duplicated root')
    first = hits(frame['scores'])
    seen = set(first)
    experts = {arm:set(claimed[arm])-first for arm in ('skill','rag')}
    experts['both'] = experts['skill'] | experts['rag']
    require(experts['both']<=ids,'Unpaired expert reference')
    rounds = []
    sources = {}
    for i,inc in enumerate(result['increments']):
        if i:
            p = out/f'round{i:02}'
            d = read(p/'scoring/details.json')['empty']
            require({x['id'] for x in d}==set(frame['first']) and len(d)==freeze['papers']
                    and hits(d)-seen==set(inc),'Scoring consistency failure')
            sources[p.name] = {f:sha(p/f) for f in ('published.json','scoring/details.json','scoring/decisions.json')}
            seen.update(hits(d))
        else:
            require(first==set(inc),'Initial score drift')
        rounds.append(dict(review=i,new=len(inc),cumulative=len(seen),recall=len(seen)/len(ids),
                           covered={a:len(seen&x) for a,x in experts.items()}))
    require(seen==set(result['union']) and seen<=ids,'Inconsistent union')
    n = len(rounds)-1
    stable = sum(x['new'] for x in rounds[-2:])<=freeze['max_last_two']
    require(freeze['min_reviews']<=n<=freeze['max_reviews'] and (stable or n==freeze['max_reviews']),
            'Stopped early')
    controls = set(claimed['prior_no_material'])
    report = dict(data=sha(out/'data.json'),registered=sha(out/'freeze.json'),raw=sha(out/'readout.json'),
                  history=sha(out/'historical_roots.json'),sources=sources,rounds=rounds,stable=stable,
                  total=len(ids),papers=len(frame['first']),panels={})
    for a,x in experts.items():
        report['panels'][a] = dict(new=len(x),inside=len(seen&x),outside=sorted(x-seen),
                                    outside_including_prior=sorted(x-seen-controls))
    write(out/'comparison.json',report)
    print('Done',digest(report))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    compare(p.parse_args().out)
