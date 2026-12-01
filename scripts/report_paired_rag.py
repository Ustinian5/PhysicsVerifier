"""Verify the case actually delivered in each paired CHECK and report root gains/losses."""
from collections import Counter
import json

from scripts import paired_rag_study as study


def report():
    root, read, sha, digest, require = study.OUT, study.read, study.sha, study.digest, study.require
    plan=study.verify()
    pairs, publication=read(root/'pairs.json'),read(root/'publication.json')
    require(set(plan['targets'])==set(pairs) and set(publication)=={s for s,p in pairs.items() if p['source']},
            'Enrolled questions do not reconcile with case delivery')
    outcomes=Counter(step['status'] for pair in pairs.values() for step in pair['history'])
    ranks=Counter(len(pairs[s]['history']) for s in publication)
    receipts={}
    for sid,groups in publication.items():
        pair=pairs[sid]
        path=root/'sources'/(pair['source']+'.json')
        require(sha(path)==pair['evidence'], 'Source evidence drift')
        notes=read(path)['notes']
        controls=[]
        receipts[sid]={}
        for arm in study.ARMS:
            item=groups[arm]
            folder=root/'check/items'/item['check']
            body=read(folder/'request.json')
            result=read(folder/'result.json')
            require(result['request_sha256']==sha(folder/'request.json') and
                    result['raw_sha256']==sha(folder/'raw.json') and item['check']==digest(body) and
                    notes[arm].strip() and item['source']==pair['source'] and item['case_sha256']==digest(notes[arm]),
                    'Check or source receipt changed')
            packet=json.loads(body['messages'][1]['content'])
            require(packet.pop('historical_notes')==[notes[arm]], 'Full single case did not reach the checker')
            controls.append(dict(body, messages=[body['messages'][0],dict(role='user',content=packet)]))
            receipts[sid][arm]=dict(check=item['check'],case=item['case_sha256'],response=result['raw_sha256'])
        require(controls[0]==controls[1], 'Paired CHECK inputs differ outside the case')
    catalog=read(study.PARENT/'catalog.json')
    families={catalog[pairs[s]['source']]['family'] for s in publication}
    require(len(families)==len(publication),'Historical family reused')
    details=read(root/'details.json')
    complete=set(publication)
    controls=read(study.pilot.CAL/'details.json')['arms']['empty']
    def hits(rows):
        return {(r['id'],m['root_id']) for r in rows if r['id'] in complete for m in r['matches']}
    found={a:hits(v) for a,v in details.items()}
    found['empty']=hits(controls)
    changes={}
    for other,base in [('expert','production'),('expert','empty'),('production','empty')]:
        new,lost=found[other]-found[base],found[base]-found[other]
        changes[other+'_vs_'+base]=dict(gained=[list(v) for v in sorted(new)],lost=[list(v) for v in sorted(lost)])
    sensitivity=None
    review=root/'public_pair_review.json'
    if review.is_file():
        spec=read(review)
        require(spec['plan']==sha(root/'plan.json') and spec['assignment']==sha(root/'pairs.json') and
                spec['review_uses_new_scores'] is False, 'Different public pair review')
        remaining=complete-set(spec['sensitivity_exclude'])
        samples={a:[r for r in rows if r['id'] in remaining] for a,rows in details.items()}
        reference={r['id']:r for r in controls}
        samples['empty']=[reference[r['id']] for r in samples['expert']]
        sensitivity=dict(excluded=spec['sensitivity_exclude'],scores={
            a:study.t.old.step.judge.match.summarize(rows) for a,rows in samples.items()},
            expert_vs_production=study.paired.paired_f1(samples['production'],samples['expert']))
    study.write(root/'delivery.json',dict(plan=sha(root/'plan.json'),paired_results=sha(root/'paired.json'),
        enrolled=len(pairs),both_received=len(publication),distinct_historical_families=len(families),
        source_outcomes=dict(outcomes),selected_rank={str(i):n for i,n in sorted(ranks.items())},
        paired_requests_equal_outside_case=True,receipts=receipts,roots=changes,sensitivity=sensitivity))


if __name__=='__main__':
    report()
