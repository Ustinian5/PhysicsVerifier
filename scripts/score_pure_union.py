"""Pair all historical candidate hits with the no-material search. No rescoring by label alone."""
from collections import defaultdict
from scripts.pure_union import NAME, DESIGN, old, read, digest, require, sha, archives, hits, write, Path


def published(p,arm):
    for name in ('published_checks.json','published.json'):
        if (p/name).is_file():
            return {v['id']:v['diagnostics'] for v in read(p/name) if v['arm']==arm}
    stored = read(p/'publication.json')
    if 'grounded_skill_trial' in p.parts:
        public = read((p.parent if p.name=='decoded' else p)/'public.json')
        return {sid:public[sid]['anchor']+([v[arm]['diagnosis']] if v[arm]['diagnosis'] else [])
                for sid,v in stored.items()}
    return {sid:v[arm].get('diagnostics',v[arm].get('diagnoses')) for sid,v in stored.items()}


def collect(root):
    f = read(DESIGN/'freeze.json')
    out = root/NAME
    require(sha(out/'data.json')==f['input'], 'Changed scoring frame')
    data = read(out/'data.json')
    refs = {g['error_id']:g for r in data['rows'] for g in r['gt']}
    evidence = defaultdict(list)
    pools = defaultdict(dict)
    accepted = read(DESIGN.parent/'fixed_step_direct.json')['comparisons']
    def add(label,records,diags,skip=None):
        for r in records:
            sid = r['id']
            if sid not in data['first']:
                continue
            ds = diags[sid]
            require(len(ds)==r['published'], 'Public count mismatch '+label+' '+sid)
            for d in ds:
                pools[sid].setdefault(digest(d),dict(item=d,sources=[]))['sources'].append(label)
            for m in r['matches']:
                key = m['root_id']
                require(key in refs and key.startswith(sid+'/'),'Root drift')
                i = int(m['review_id'])
                if skip and i < skip[sid]:
                    continue
                evidence[key].append([label,digest(ds[i])])
    add('first',data['scores'],data['first'])
    for info,(k,n,arm,records) in zip(f['inventory'],archives(root),strict=True):
        require(info==dict(kind=k,name=n,arm=arm,hash=digest(records)),'Changed archive')
        p = root/n.removesuffix('/scoring')
        skip = None
        if 'grounded_skill_trial' in n:
            skip = {x['id']:x['published'] for x in read(p/'scoring/details.json')['anchor']}
        label = k+('/' if accepted.get(n,{}).get('accepted',True) else '?/')+n+'/'+arm
        add(label,records,published(p,arm),skip)
        d = read(root/n/('scoring/details.json' if k=='skill' else 'details.json'))
        for control in ('pure','empty','anchor'):
            if control in d and control!='anchor':
                add('control/'+n+'/'+control,d[control],published(p,control))
    for part in ('calibration','replication'):
        p = root/'two_level_blind_rescue/semantic_merge'/part
        ds = {sid:v['unmerged']['empty'] for sid,v in read(p/'publication.json').items()}
        add('historical/'+part,read(p/'details.json')['unmerged']['empty'],ds)
    for p in sorted(out.glob('round*')):
        if (p/'scoring/details.json').exists():
            add(p.name,read(p/'scoring/details.json')['empty'],published(p,'empty'))
    return evidence,pools,refs


def select(evidence,*prefix):
    return {k for k,v in evidence.items() if any(a.startswith(prefix) for a,b in v)}


if __name__=='__main__':
    root = Path('results/qwen30b_step_verifier/english_blind_verifier')
    e,p,r = collect(root)
    first = select(e,'first')
    pure = first | select(e,'round')
    control = select(e,'control','historical')
    for name in ('skill','rag','skill/','skill?','historical','control'):
        x = select(e,name)
        print(name,len(x),len(x-first),len(x-pure),len(x-pure-control))
    all_new = select(e,'skill','rag')-first
    print('new, outside, outside all',len(all_new),len(all_new-pure),len(all_new-pure-control))
    print('outside all',sorted(all_new-pure-control))
    require(select(e,'skill')-first==select(e,'skill/')-first,'Unaccepted-only root')
    write(root/NAME/'historical_roots.json',dict(inventory=digest(read(DESIGN/'freeze.json')['inventory']),
          skill=sorted(select(e,'skill/')),rag=sorted(select(e,'rag')),prior_no_material=sorted(control)))
