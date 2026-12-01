"""Verify the case actually delivered in each paired CHECK and report root gains/losses."""
from collections import Counter
import json

from scripts import paired_rag_study as study


def verify_transfers(root, pairs):
    from scripts import run_paired_rag_workers as workers
    exchange=workers.bridge.Exchange(root/'node13_handoff',1)
    require, read, digest=study.require,study.read,study.digest
    archive={}
    counts={}
    for stage,subdir in [('check','items'),('merge','items'),('blind_judge','judgments')]:
        files=list((root/stage/subdir).glob('*/raw.json'))
        counts[stage]=len(files)
        for path in files:
            saved=read(path.parent/'request.json')
            key=digest(saved.get('request',saved))
            require(key not in archive,'Duplicate archived verifier request')
            archive[key]=digest(read(path))
    transferred={}
    for path in workers.REQUESTS.glob('request-*.bin'):
        req=exchange.get(path)
        require(path.name=='request-'+workers.bridge.signed(req)+'.bin','Transferred verifier request changed')
        response=exchange.get(workers.RESPONSES/path.name.replace('request-','response-',1))
        raw=json.loads(response['text'])
        require(response['status']==200 and raw['model']==exchange.manifest['model'],'Unknown verifier response')
        transferred[digest(req)]=digest(raw)
    require(archive==transferred and len(archive)==len(list(workers.RESPONSES.glob('response-*.bin'))),
            'Two-node verifier responses do not reconcile')
    traced={}
    for pair in pairs.values():
        for candidate in pair['history']:
            path=root/'sources'/(candidate['source']+'.json')
            if path.is_file():
                for item in read(path)['traces']:
                    traced[item['request']]=item.get('response',item.get('transport_receipt'))
    source_requests={}
    for path in workers.REQUESTS.glob('author-*.bin'):
        key=digest(exchange.get(path))
        require(path.name=='author-'+key+'.bin','Transferred expert request changed')
        source_requests[key]=digest(exchange.get(workers.RESPONSES/path.name))
    require(traced==source_requests,'Source evidence does not match the expert API transfers')
    return dict(verifier=counts,expert=len(traced))


def report():
    root, read, sha, digest, require = study.OUT, study.read, study.sha, study.digest, study.require
    plan=study.verify()
    pairs, publication=read(root/'pairs.json'),read(root/'publication.json')
    require(set(plan['targets'])==set(pairs) and set(publication)=={s for s,p in pairs.items() if p['source']},
            'Enrolled questions do not reconcile with case delivery')
    outcomes=Counter(step['status'] for pair in pairs.values() for step in pair['history'])
    ranks=Counter(len(pairs[s]['history']) for s in publication)
    receipts={}
    historical=Counter()
    check_states={arm:Counter() for arm in study.ARMS}
    for sid,groups in publication.items():
        pair=pairs[sid]
        path=root/'sources'/(pair['source']+'.json')
        require(sha(path)==pair['evidence'], 'Source evidence drift')
        source=read(path)
        notes=source['notes']
        ordinary=read(study.SOURCE/'experiences'/(pair['source']+'.json'))['value']['semantic_audit']['key_errors']
        expert=source['expert_audit']['key_errors']
        historical['production_findings']+=len(ordinary)
        historical['expert_findings']+=len(expert)
        historical['pairs_with_any_overlapping_lines']+=any(
            a['line_start']<=b['line_end'] and b['line_start']<=a['line_end'] for a in ordinary for b in expert)
        controls=[]
        receipts[sid]={}
        for arm in study.ARMS:
            item=groups[arm]
            check_states[arm][item['state']]+=1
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
        check_states={arm:dict(counts) for arm,counts in check_states.items()},
        historical_findings=dict(historical),
        paired_requests_equal_outside_case=True,transfers=verify_transfers(root,pairs),
        receipts=receipts,roots=changes,sensitivity=sensitivity))


if __name__=='__main__':
    report()
