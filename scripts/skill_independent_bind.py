"""Resolve each selected test to its accepted model response and each root to the four-pass record."""
from scripts.skill_independent import NAME,D,CANDIDATES,rep,read,write,require,sha,digest,prepare
from scripts import skill_history_checks as history
from scripts import skill_independent_run as runner


def expert_card(area,pair,targets):
    sid=pair['source_id']
    if 'skill_job' in pair:
        bank=rep.base.historical_cards(area.parents[1],[pair],targets)
        card=bank[pair['skill_job']]
    else:
        version=pair['bank']
        require(version in (history.LIB,'independent-marking1'),'Unknown library')
        folder=area/version
        spec=read(D/('history.json' if version==history.LIB else 'marking.json'))
        require(read(folder/'freeze.json')==spec,'Changed historical manifest')
        job=spec['jobs'][sid]
        request=read(folder/'requests'/(sid+'.json'))
        require(digest(request)==job['request'],'Changed historical request')
        file=folder/'cards'/(sid+'.json')
        require(sha(file)==read(folder/'complete.json')[sid],'Changed author output')
        record=read(file)
        require(record['request']==job['request'] and record['source']==sid and record['reason'] is None,
                'Unverified source')
        raw,=[read(p) for p in (folder/'responses'/sid).glob('*.json') if sha(p)==record['receipt']]
        answer=raw['response']
        require(raw['body']==job['request'] and answer['status']=='completed' and
                answer['model']==history.author.MODEL and answer['reasoning']['effort']=='medium','Bad receipt')
        content=''.join(p['text'] for m in answer['output'] if m['type']=='message'
                        for p in m['content'] if p['type']=='output_text')
        require(rep.base.checker.parse_json(content)['skills']==record['skills'],'Author text not reproduced')
        item=record['skills'][pair['index']]
        card={k:item[k] for k in ('title','text')}
    require(digest(card)==pair['skill_sha256'],'Different expertise')
    return card


def bind(area,*,partial=False):
    plan=read(D/'review.json')
    require(set(plan)<=set(map(str,CANDIDATES)) and (partial or len(plan)==len(CANDIDATES)),'Incomplete review')
    source=area/NAME/'annotation'
    require(sha(source.parent/'annotation_inputs.json')==read(D/'partition.json')['annotations'] and
            read(source/'inputs.json')==read(source.parent/'annotation_inputs.json'),'Annotation cohort drift')
    inputs=dict(zip(map(str,CANDIDATES),read(source/'inputs.json'),strict=True))
    targets={row['id']:dict(target_submission={k:row[k] for k in ('question','context','prediction')})
             for i,row in inputs.items() if plan.get(i,{}).get('pairs')}
    papers=[]
    for i,item in inputs.items():
        if i not in plan:
            continue
        design=plan[i]
        if not design['pairs']:
            require(design['reason'].strip(),'Missing exclusion reason')
            continue
        require(int(i) not in (35,115,404),'Excluded family')
        receipts=[]
        for stage in rep.teacher.STAGES:
            prior=rep.teacher.previous_annotations(source,stage,item['id'])
            saved=rep.teacher.validate_saved(source,stage,item,prior)
            receipts.append(saved['response_record_sha256'])
        row=rep.reference(item,saved['annotation'],design.get('exclusions',{}))
        cards=[]
        for pair in design['pairs']:
            require(pair['check'].strip() and pair['roots'] and set(pair['roots'])<={x['root_id'] for x in row['roots']},
                    'Missing operational check')
            card=expert_card(area,pair,targets)
            require(card not in cards,'Duplicate method')
            cards.append(card)
        papers.append(dict(row=row,cards=cards,receipts=receipts,pairs=design['pairs'],candidate=int(i)))
    if not partial:
        require(papers,'No eligible transfer')
        out=area/runner.VERSION
        write(out/'judging_only.json',papers)
        write(out/'visible.json',[dict(row={k:p['row'][k] for k in ('id','question','context','prediction')},
                                      cards=p['cards']) for p in papers])
        write(D/'binding.json',dict(reference=sha(out/'judging_only.json'),review=sha(D/'review.json'),
                                    visible=sha(out/'visible.json'),scope=sha(D/'partition.json')))
    return papers


if __name__=='__main__':
    results=rep.base.cohort.PROJECT/'results/qwen30b_step_verifier'
    prepare(results)
    for variant in (False,True):
        history.prepare(results,variant)
    bind(results/'english_blind_verifier'/rep.study.AREA)
