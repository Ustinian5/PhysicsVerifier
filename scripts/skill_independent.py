"""Offline family registration. Never send the private annotations to a verifier."""
import hashlib
import json
from scripts import replicate_expert_skill as rep
from collections import defaultdict

read, write, sha, digest, require=rep.read,rep.write,rep.sha,rep.digest,rep.require
D=rep.DESIGN.parent/'skill_independent'
NAME='independent-dev1'
CANDIDATES=(245,255,296,194,163,404,115,98,157,320,35,91,43,100,381,421)


def prepare(results):
    area=results/'english_blind_verifier'/rep.study.AREA
    pool=read(area/'confirmation_pool_screen.json')
    inventory=read(area/'witness_pool_audit.json')
    require(inventory['parent']==sha(area/'confirmation_pool_screen.json'),'Inventory changed')
    for name,signature in pool['inputs'].items():
        require(sha(results/name)==signature,'Source drift '+name)
    src=results/'corrected/source_screen'
    split=read(src/'split.json')
    family={m:c['id'] for c in read(src/'family_components.json')['components'] for m in c['members']}
    reserved={x['id']:x['question'] for x in split['reserve']}
    blocked={family[x['id']] for x in split['build']}
    survivors=pool['survivors']
    blocked.update(survivors[n]['component'] for n in inventory['prior_indices'])
    base=results/'aligned_old99/final_revision_balanced'
    answers={x['id']:x for x in read(base/'inputs.json')}
    raw={x['id']:x for x in read(base/'candidates.json')}
    refs={x['id']:x['variants'] for x in read(src/'references_private.json')['references']}
    groups=defaultdict(list)
    for entry in inventory['remaining']:
        n=entry['index']
        spec=survivors[n]
        sid,srcid=spec['id'],spec['source_id']
        comp=family[srcid]
        row=answers[sid]
        require(comp==spec['component']==entry['component'] and comp not in blocked,'Exposure')
        require(row['question']==reserved[srcid] and digest(row)==entry['answer'] and
                raw[sid]['generation_status']=='complete' and row['prediction']==raw[sid]['prediction']
                and len(refs[srcid])==1,'Wrong source')
        groups[comp].append(n)
    families=sorted(groups,key=lambda k:hashlib.sha256(('transfer-dec06-v1/'+k).encode()).hexdigest())
    require(len(families)==240 and sum(map(len,groups.values()))==357,'Pool changed')
    partition={label:{c:groups[c] for c in families[80*i:80*(i+1)]}
               for i,label in enumerate(('dev','replica1','replica2'))}
    previous=read(results/'aligned_old99/evaluation/inputs.json')+read(base/'pilot_inputs.json')+read(results/'hipho_overlap_audit.json')['question_references']
    previous+=[answers[survivors[n]['id']] for n in inventory['prior_indices']]
    selected=[]
    for n in CANDIDATES:
        spec=survivors[n]
        require(n in partition['dev'].get(spec['component'],[]),'Reserve breach')
        row=answers[spec['id']]
        ref=refs[spec['source_id']][0]
        item=dict(row,answer=json.dumps(ref['value'],ensure_ascii=False))
        require(not rep.base.FamilyScreen(previous+selected).matches(item),'Prior overlap '+str(n))
        selected.append(item)
    require(len(set(survivors[i]['component'] for i in CANDIDATES))==len(selected),'Shared family')
    out=area/NAME
    write(out/'annotation_inputs.json',selected)
    write(D/'neighbors.json',neighbors(split['build'],selected))
    write(D/'partition.json',dict(groups=partition,inventory=sha(area/'witness_pool_audit.json'),
                                  prior=inventory['parent'],candidates=list(CANDIDATES),
                                  annotations=sha(out/'annotation_inputs.json'),
                                  refs=sha(src/'references_private.json'),original=sha(base/'candidates.json')))


def neighbors(build,targets,k=6):
    """Rank for content review only. Numerical substitutions should not hide shared stems."""
    from collections import Counter
    from math import log,sqrt
    import re
    def tokens(row):
        words=re.findall('[a-z]{3,}',row['question'].lower())
        return Counter(words+[' '.join(pair) for pair in zip(words,words[1:])])
    sources=[tokens(z) for z in build]
    df=Counter(w for group in sources for w in group)
    def vector(tf):
        weights={w:(1+log(n))*log((1+len(build))/(1+df[w])) for w,n in tf.items()}
        length=sqrt(sum(t*t for t in weights.values())) or 1
        return {w:t/length for w,t in weights.items()}
    bank=list(map(vector,sources))
    result={}
    for row in targets:
        v=vector(tokens(row))
        matches=[(sum(x*v.get(w,0) for w,x in u.items()),z['id']) for z,u in zip(build,bank,strict=True)]
        result[row['id']]=[dict(id=sid,cosine=round(score,6)) for score,sid in sorted(matches,reverse=True)[:k]]
    return result


if __name__=='__main__':
    prepare(rep.base.cohort.PROJECT/'results/qwen30b_step_verifier')
