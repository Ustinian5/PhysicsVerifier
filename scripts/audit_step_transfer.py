"""Freeze disjoint step-pilot families and expose the historical material actually read by checkers."""
import importlib.util
import json
from pathlib import Path
from scripts import pilot_step_supplement_veto as old
from scripts import run_final_exam_reference as source
from rule_framework.verifier_english import review_text
from rule_framework.organization_bench99 import FamilyScreen

p=old.pilot
vr,write,require=p.vr,p.final.immutable,p.final.require
OUT=p.archive.BASE/'step_transfer_pilot'
SALT='step-transfer-split-20261130'


def families():
    settings=p.archive.family
    fp=settings.original.RESULTS/settings.FAMILIES
    require(vr.sha(fp)==settings.FAMILIES_SHA,'Different family registry')
    ids={source.question_key(r['question']):r['id'] for r in vr.read(settings.original.RESULTS/'source_question_inventory.json')['questions']}
    fam={s:g['id'] for g in vr.read(fp)['components'] for s in g['members']}
    return ids,fam


def cohorts():
    public=vr.read(old.SOURCE/'inputs.json')
    allowed=set(vr.read(old.SOURCE/'plan.json')['configuration']['sample_ids'])
    public=[r for r in public if r['id'] in allowed]
    # The construction-side family registry intentionally excludes the held-out step benchmark.
    # Apply its established lexical/embedded screen within the step benchmark itself.
    registry=FamilyScreen(public)
    related={r['id']:{m['heldout_id'] for m in registry.matches(r) if m['heldout_id'] in allowed} for r in public}
    for key,members in list(related.items()):
        for other in list(members):
            related[other].add(key)
    fam={}
    for key in related:
        if key in fam:
            continue
        found={key}
        pending=[key]
        while pending:
            fresh=related[pending.pop()]-found
            found.update(fresh)
            pending.extend(fresh)
        fam.update(dict.fromkeys(found,vr.digest(sorted(found))))
    unique={}
    for row in sorted(public,key=lambda r:vr.digest([SALT,r['id']])):
        if row['id'] not in allowed or p.SENSITIVE.search(p.wire.compact(row)):
            continue
        family=fam[row['id']]
        unique.setdefault(family,row)
    ordered=sorted(unique.items(),key=lambda v:len(v[1]['prediction']))
    bins=[ordered[i*len(ordered)//4:(i+1)*len(ordered)//4] for i in range(4)]
    for split in bins:
        split.sort(key=lambda pair:vr.digest([SALT,pair[0]]))
    interleaved=[item for i in range(max(map(len,bins))) for subset in bins for item in subset[i:i+1]]
    require(len(interleaved)>=88,'Insufficient distinct safe step families')
    design={}
    for name,subset in [('audit',interleaved[:40]),('development',interleaved[40:52]),('confirmation',interleaved[52:88])]:
        design[name]=[dict(id=r['id'],family=f,public_sha256=vr.digest(r)) for f,r in subset]
    write(OUT/'cohorts.json',dict(salt=SALT,selection='Public response-length quartiles, hashed family order, one answer per family.',
          eligible_families=len(unique),splits=design,source_inputs_sha256=vr.sha(old.SOURCE/'inputs.json')))
    return design


def legacy():
    path=p.archive.BASE/'optional_knowledge_replay/replay.py'
    receipt=vr.read(path.with_name('summary.json'))
    require(vr.sha(path)==receipt['script_sha256'],'Wrong archived scorer')
    spec=importlib.util.spec_from_file_location('published_union',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod,receipt


def substance(arm, item):
    if arm=='case_rag':
        audit=json.loads(review_text(item['text']))
        return [{'message':e['message'],'correction':e['correction']} for e in audit.get('key_errors',[])]
    if arm=='rule_tree':
        rule=json.loads(item['text'])
        return {k:rule[k] for k in ('trigger','check_logic')}
    return item['text']


def run():
    split=cohorts()
    rows,pred=old.originals()
    mod,receipt=legacy()
    released=p.policy.release.replay_step(old.SOURCE,include_details=True)
    from scripts import release_label_only_results as release
    step_result=vr.read(old.SOURCE/'label_only_release.json')['step']
    require(released['details_sha256']==step_result['details_sha256'],'Archived detailed scores changed')
    target=receipt['label_only_step']
    expected={arm:old.step.judge.match.summarize(released['details'][arm]) for arm in ('pure',*p.policy.ARMS)}
    new=mod.step_replay(old.SOURCE,expected)
    require(new==target,'Original full-cohort publication or score changed')
    write(OUT/'baseline.json',dict(questions=99,roots=163,release_sha256=vr.sha(old.SOURCE/'label_only_release.json'),
          full_replay_sha256=vr.digest(new),scores={k:v for k,v in new['scores'].items() if 'only_when_empty' not in k}))
    detail={a:{r['id']:r for r in rs} for a,rs in released['details'].items()}
    documents={}
    targets=[]
    for item in split['audit']:
        sid=item['id']
        row=rows[sid]
        arms={}
        for arm in p.policy.ARMS:
            path=Path(pred[sid,arm]['source'])
            rec=vr.read(path)
            require(vr.sha(path)==target['source_sha256'][sid][arm],'Wrong checker result')
            request=path.parent/'turn_02/request.json'
            materials=[]
            request_sha=None
            if request.is_file():
                raw=vr.read(request)
                body=raw['request']
                require(raw['request_sha256']==p.final.base.r.sha256_value(body),'Archived request drift')
                payload=json.JSONDecoder().raw_decode(body['messages'][-1]['content'])[0]
                materials=payload['Reference material']
                require([m['id'] for m in materials]==rec['retrieval']['provided_complete_ids'],'Material order changed')
                request_sha=vr.sha(request)
            accessible=[]
            for m in materials:
                if p.SENSITIVE.search(p.wire.compact(m)):
                    continue
                key=m['id']
                d=dict(arm=arm,id=key,title=m['title'],text_sha256=vr.digest(m['text']),content=substance(arm,m))
                require(documents.get(key,d)==d,'Inconsistent repeated material')
                documents[key]=d
                accessible.append(key)
            arms[arm]=dict(sent=len(materials),ids=accessible,request_sha256=request_sha,
                reported=[d['message'] for d in rec['diagnostics']],hits=[m['root_id'] for m in detail[arm][sid]['matches']])
        targets.append(dict(id=sid,question=row['question'],roots=row['roots'],pure_hits=[m['root_id'] for m in detail['pure'][sid]['matches']],arms=arms))
    write(OUT/'material_audit.json',dict(cohort_sha256=vr.sha(OUT/'cohorts.json'),questions=targets,materials=documents))


if __name__=='__main__':
    run()
