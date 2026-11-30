"""Blindly screen optional step diagnoses on the remaining pilot questions, before original root scoring."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib.util
from pathlib import Path
import time
from unittest.mock import patch

import httpx

from scripts import pilot_blind_supplement as pilot
from scripts import step_judge_release as gate

vr, final, wire, native, node = pilot.vr,pilot.final,pilot.wire,pilot.native,pilot.node
step=pilot.policy.step
SOURCE=pilot.archive.BASE/'step_formal'
OUT=pilot.OUT/'step_confirmation'
PROMPT="""Decide whether to add this proposed diagnosis to an existing review of a physics solution. Check the claim against the question and the student's actual solution. Allow alternative valid derivations. Return add only for a demonstrable error with a different underlying cause from every existing diagnosis. Identify a continuous passage of the student's solution by its numbered first and last lines, and explain what fails there. Return covered for a cause already diagnosed or unproven if the objection is unsupported, with line numbers 0. Your decision affects only the proposed addition."""
SCHEMA=pilot.schema('decision',['add','covered','unproven'],['reason'])
for k in ('line_start','line_end'):
    SCHEMA['properties'][k]={'type':'integer'}
    SCHEMA['required'].append(k)


def originals():
    cfg=vr.read(pilot.archive.BASE/'step_pure/plan.json')['configuration']
    rows,predictions,_,_=step.judge.production(Path(cfg['step_benchmark']),pilot.archive.BASE/'step_pure')
    step.reuse.add_knowledge_checks(SOURCE,vr.read(SOURCE/'plan.json'),rows,predictions)
    return {r['id']:r for r in rows},predictions


def prepare():
    rows,predictions=originals()
    public={r['id']:r for r in vr.read(SOURCE/'inputs.json')}
    earlier=vr.read(pilot.OUT/'step_design.json')['cohorts']
    seen=set(earlier['dev']+earlier['confirm'])
    receipts={(v['id'],v['arm']):v for v in vr.read(SOURCE/'step_judge_first_pass/publication.json')['bindings']}
    cohort={}
    def claim(d):
        return dict(message=d['message'],quote=d['evidence']['quote'])
    for sid in sorted(set(rows)-seen):
        row=public[sid]
        final.require(set(row)=={'id','question','context','prediction'},'Unexpected public input')
        records={}
        for arm in ('pure',*pilot.policy.ARMS):
            rec=predictions[sid,arm]
            final.require(vr.sha(Path(rec['source']))==receipts[sid,arm]['result_sha256'],'Wrong original checker')
            records[arm]=rec['diagnostics']
        if pilot.SENSITIVE.search(wire.compact([row,records])):
            continue
        baseline=records['pure']
        already=[claim(d) for d in baseline]
        bindings={}
        for arm in pilot.policy.ARMS:
            extra=pilot.policy.append_diagnoses(baseline,records[arm])[len(baseline):]
            keys=[]
            for d in extra:
                data=dict(question=row['question'],context=row['context'],prediction_lines=list(enumerate(row['prediction'].splitlines(),1)),
                          existing_diagnoses=already,proposed_diagnosis=claim(d))
                body=wire.make_body(PROMPT,data,SCHEMA,4096)
                key=vr.digest(body)
                final.immutable(OUT/'public_requests'/(key+'.json'),body)
                keys.append(key)
            bindings[arm]=keys
        cohort[sid]=dict(bindings=bindings,source_sha256=vr.digest(row))
    final.immutable(OUT/'design.json',dict(code=vr.sha(Path(__file__)),cohort=cohort,previously_used=len(seen),
            previous_result=vr.sha(pilot.OUT/'step_results.json'),prompt=PROMPT,schema=SCHEMA,cap=4096,
            archive=vr.sha(SOURCE/'step_judge_first_pass/publication.json'),
            policy='Freeze pure. Test append vs independent blind physically substantiated novel error screening. '
                   'Only retain add with a nonblank valid original line range and explanation. Retain exact archived '
                   'diagnoses and original independent root decisions. Compare both policies to pure on every eligible residual question.'))


def run():
    node.node()
    signature=vr.sha(OUT/'design.json')
    config=vr.read(OUT/'design.json')
    final.require(vr.sha(Path(__file__))==config['code'],'Different blind pilot')
    keys=sorted({k for specs in config['cohort'].values() for seq in specs['bindings'].values() for k in seq})
    with final.base.r.run_lock(OUT/'active.lock'):
        final.base.runtime.wait_detached(OUT,signature)
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
        def call(key,url):
            body=vr.read(OUT/'public_requests'/(key+'.json'))
            final.require(vr.digest(body)==key,'Changed visible request')
            def validate(o):
                final.require(set(o)==set(SCHEMA['properties']) and o['decision'] in ('add','covered','unproven')
                              and isinstance(o['reason'],str) and type(o['line_start']) is type(o['line_end']) is int,
                              'Invalid supplementary recommendation')
            return wire.one(OUT,(key,body),client,url,tok,validate,OUT/'STOP')
        with patch.object(wire,'DATE',node.CHECK_DATE), httpx.Client(trust_env=False) as client:
            pending=[]
            for key in keys:
                try:
                    call(key,'')
                except wire.MissingResponse:
                    pending.append(key)
            if pending:
                while True:
                    final.require(not (OUT/'STOP').exists(),'Stop requested')
                    snap=node.host.resources()
                    gpu=next((g for g in (4,6,7,5) if node.host.idle_card(dict(snap,gpus=[c for c in snap['gpus'] if int(c[0])==g]))),None)
                    if gpu is not None:
                        break
                    time.sleep(20)
                port=18356
                plan=dict(configuration_sha256=signature,configuration=dict(api_base=f'http://127.0.0.1:{port}/v1',fixed_harmony_date=node.CHECK_DATE))
                with patch.object(native,'OUT',OUT),patch.object(native,'PORT',port),native.service(plan,gpu),ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(lambda k:call(k,plan['configuration']['api_base']),pending))
        final.immutable(OUT/'inference.json',dict(design=signature,completed=len(keys)))
    score()


def score():
    design=vr.read(OUT/'design.json')
    final.require(vr.read(OUT/'inference.json')['design']==vr.sha(OUT/'design.json'),'Incomplete screening')
    old_file=pilot.archive.BASE/'optional_knowledge_replay/replay.py'
    final.require(vr.sha(old_file)==vr.read(old_file.with_name('summary.json'))['script_sha256'],'Scorer changed')
    spec=importlib.util.spec_from_file_location('frozen_union',old_file)
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    rows,predictions=originals()
    publication,decisions=old.amended_decisions(SOURCE,rows)
    final.require(vr.sha(SOURCE/'step_judge_first_pass/publication.json')==design['archive'],'Original judge changed')
    bindings={(v['id'],v['arm']):v for v in publication['bindings']}
    details,first,choices={},{},{}
    for sid,registered in design['cohort'].items():
        row=rows[sid]
        baseline=predictions[sid,'pure']['diagnostics']
        options={'pure':baseline}
        choices[sid]={}
        for arm in pilot.policy.ARMS:
            donor=predictions[sid,arm]['diagnostics']
            added=pilot.policy.append_diagnoses(baseline,donor)[len(baseline):]
            keys=registered['bindings'][arm]
            final.require(len(keys)==len(added),'Changed candidate list')
            accepted=[]
            choices[sid][arm]=[]
            for d,key in zip(added,keys):
                r=vr.read(OUT/'items'/key/'result.json').get('output',{})
                lines=row['prediction'].splitlines()
                keep=(r.get('decision')=='add' and bool(r['reason'].strip()) and 1<=r['line_start']<=r['line_end']<=len(lines)
                      and any(s.strip() for s in lines[r['line_start']-1:r['line_end']]))
                choices[sid][arm].append(dict(key=key,published=keep))
                if keep:
                    accepted.append(d)
            options[arm+'/append']=baseline+added
            options[arm+'/screen']=baseline+accepted
        for name,ds in options.items():
            keys=[vr.digest([sid,step.lines.messages(row,d)]) for d in ds]
            valid=set(bindings[sid,'pure']['keys']) | set(bindings[sid,name.split('/')[0]]['keys'])
            final.require(set(keys)<=valid,'Unknown archived diagnosis')
            vals=[decisions[k] for k in keys]
            v=step.reuse.location.score_row(row,dict(predictions[sid,'pure'],diagnostics=ds),[r['effective_decision'] for r in vals],[r['span'] for r in vals])
            if name!='pure':
                final.require(pilot.policy.root_ids(details['pure'][-1])<=pilot.policy.root_ids(v),'Original root lost')
            details.setdefault(name,[]).append(v)
            first.setdefault(name,[]).extend(vals)
    scores={}
    for name,ds in details.items():
        counts=gate.lines.counts(first[name])
        item=dict(step.judge.match.summarize(ds),first_pass=counts,passed=bool(first[name]) and counts['technical_failure_rate']<=.05)
        if name!='pure':
            item['vs_pure']=pilot.policy.paired_f1(details['pure'],ds)
        scores[name]=item
    final.immutable(OUT/'choices.json',choices)
    final.immutable(OUT/'results.json',dict(total=len(choices),design=vr.sha(OUT/'design.json'),scores=scores,
                    choices_sha256=vr.sha(OUT/'choices.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','confirm','score'])
    action=parser.parse_args().action
    if action=='prepare':
        prepare()
    elif action=='confirm':
        node.confirm(OUT,vr.sha(OUT/'design.json'))
    elif action=='run':
        run()
    else:
        score()
