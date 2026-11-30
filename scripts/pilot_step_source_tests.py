"""Test compact two-sided historical operations on the same blind step checks and controls."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time
from unittest.mock import patch

from rule_framework import step_transfer as method
from scripts import pilot_step_transfer as trial, score_step_transfer as scorer

ROOT=trial.OUT
OUT=ROOT/'source_relation'
vr, write, require=trial.vr,trial.write,trial.require
PROMPT="""Use the official solution of this historical physics problem to extract one useful test of a student's intermediate step. The numbered historical submission and its earlier review are fallible. Focus on the highlighted transition. Work out the relation from the original problem and reference. State precisely when it applies, how to recompute it with a new solution's quantities, and an alternative or exception that must be accepted. Then say what the historical student actually did in this example, including any later correction. Write a usable test even when the historical student ultimately satisfied the relation. If the physics or context does not establish a defensible test, return insufficient. Never invent a student error.

Return one English JSON object. The comparison is one short sentence about the concrete historical example. The condition, operation and exception are each one short sentence. Give the decisive equation or physical operation in the operation field. Use the category violated, satisfied, unresolved or insufficient."""
SCHEMA=method.obj(comparison=method.TEXT,condition=method.TEXT,operation=method.TEXT,exception=method.TEXT,
                  category={'type':'string','enum':['violated','satisfied','unresolved','insufficient']})
FILES=(*trial.CODE,Path(__file__))
ARMS=trial.ARMS


def freeze():
    trial.node.node()
    OUT.mkdir(exist_ok=True)
    for name in ('catalog.json','public.json','cohorts.json','blind_judge'):
        link=OUT/name
        target=ROOT/name
        if not link.is_symlink():
            link.symlink_to(target)
        require(link.readlink()==target,'Different frozen input or judge store')
    parent=vr.read(ROOT/'plan.json')
    cards=vr.read(ROOT/'development/cards.json')
    require(len(cards)==39 and sum(c['kept'] for c in cards.values())==2,'Different calibration material')
    plan=dict(parent,files={path.name:vr.sha(path) for path in FILES},first_experiment=vr.sha(ROOT/'plan.json'),
        selection_evidence=vr.sha(ROOT/'development/cards.json'),source_test_prompt=PROMPT,schema=SCHEMA,
        source_budget=4096,design_note='Use the identical public checkpoints, retrieval routes, checker prompt and empty responses. Build a single source-grounded operation per primary from the highlighted historical finding, full original answer and complete official material. Render it as a case, a procedure, and a conditional rule. Accept a defendable test even when the historical answer satisfied it. No new claim that the student failed.',
        development_gate='Continue all three banks on the fixed 36 only if a bank supplies notes to at least half the 12, passes the frozen judge gate, and gains at least two more total roots and positive F1 versus the equal-budget empty control. Otherwise record the development result and stop this variant.')
    write(OUT/'plan.json',plan)


def source_input(sid,catalog,rows):
    pack=trial.source_packet(sid,catalog,rows)
    candidate=pack['previous_findings'][0]
    return dict(problem=pack['problem'],context=pack['context'],official_source=pack['official_source'],
                numbered_submission=list(enumerate(pack['submission'].splitlines(),1)),highlighted_transition=candidate)


def representations(value):
    if value.get('category') in (None,'insufficient'):
        return {}
    if not all(value[k].strip() for k in ('comparison','condition','operation','exception')):
        return {}
    cond,op,exc=(value[k] for k in ('condition','operation','exception'))
    return dict(case_rag=dict(historical_example=value['comparison'],assessment=value['category'],check_in_context=op),
                flat_skills=' '.join((cond,op,exc)),rule_tree=dict(when=cond,test=op,exception=exc))


def generate(stage,ctx):
    parent=ROOT/stage
    folder=OUT/stage
    original=vr.read(parent/'publication.json')['questions']
    public=vr.read(ROOT/'public.json')
    catalog=vr.read(ROOT/'catalog.json')
    rows=trial.historical.corpus()
    routes=vr.read(parent/'routes.json')
    outlines=vr.read(parent/'checkpoints.json')
    all_ids=sorted({sid for loc in routes.values() for r in loc.values() for sid in r['ids']})
    def build(sid):
        entry=trial.emit(OUT,'build',source_input(sid,catalog,rows),PROMPT,SCHEMA,ctx,4096)
        return dict(entry,materials=representations(entry['output']))
    with ThreadPoolExecutor(max_workers=5) as pool:
        cards=dict(zip(all_ids,pool.map(build,all_ids)))
        write(folder/'cards.json',cards)
        requests,bindings={},{}
        for sid in original:
            row=public[sid]
            for arm in ARMS:
                selected=[] if arm=='empty' else routes[sid]['tree' if arm=='rule_tree' else 'flat']['ids']
                selected=[k for k in selected if cards[k]['materials']]
                notes=[cards[k]['materials'][arm] for k in selected]
                body=dict(problem=row['question'],public_context=row['context'],
                    numbered_student_solution=list(enumerate(row['prediction'].splitlines(),1)),
                    previous_findings=row['earlier'],independent_checkpoints=outlines[sid]['output'].get('checkpoints',[]),
                    historical_notes=notes)
                key=vr.digest(body)
                requests[key]=body
                bindings[sid,arm]=(key,selected)
        def check(key):
            return trial.emit(parent,'check',requests[key],method.CHECK,method.CHECK_SCHEMA,ctx)
        reviews=dict(zip(requests,pool.map(check,requests)))
    publication={}
    for (sid,arm),(key,selected) in bindings.items():
        rec=reviews[key]
        if not selected:
            require(rec['key']==original[sid]['empty']['call'],'Changed control request')
        ds,bad=method.publish(rec['output'],public[sid]['prediction'])
        publication.setdefault(sid,{})[arm]=dict(request_key=key,materials=selected,call=rec['key'],status=rec['status'],diagnoses=ds,rejected=bad)
    write(folder/'publication.json',dict(design=vr.sha(OUT/'plan.json'),questions=publication))


def gate():
    scores=vr.read(OUT/'development/results.json')['scores']
    pub=vr.read(OUT/'development/publication.json')['questions']
    qualified=[]
    for arm in trial.p.policy.ARMS:
        exposed=sum(bool(r[arm]['materials']) for r in pub.values())
        if (2*exposed>=len(pub) and scores[arm]['passed'] and scores[arm]['hits']-scores['empty']['hits']>=2
                and scores[arm]['f1']>scores['empty']['f1']):
            qualified.append(arm)
    return dict(qualified=qualified,passed=bool(qualified),source=vr.sha(OUT/'development/results.json'))


def wait_file(path):
    while not path.exists():
        require(not (OUT/'STOP').exists(),'Stop requested')
        time.sleep(10)


def run(stage):
    trial.node.node()
    if stage=='confirmation':
        wait_file(OUT/'development_gate.json')
        if not vr.read(OUT/'development_gate.json')['passed']:
            write(OUT/'confirmation_stop.json',dict(gate=vr.sha(OUT/'development_gate.json'),new_confirmation_requests=0))
            return
    # Let the original worker publish all shared judgments and release this port.
    wait_file(ROOT/'workers'/stage/'completed.json')
    with patch.multiple(trial,OUT=OUT,PLAN=OUT/'plan.json',CODE=FILES,generate=generate),patch.object(scorer,'OUT',OUT):
        trial.execute(stage)
    if stage=='development':
        write(OUT/'development_gate.json',gate())


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','run','confirm'))
    parser.add_argument('stage',nargs='?',choices=('development','confirmation'))
    args=parser.parse_args()
    if args.action=='freeze':
        freeze()
    elif not args.stage:
        parser.error('run and confirm require a stage')
    elif args.action=='confirm':
        trial.node.confirm(OUT/'workers'/args.stage,vr.sha(OUT/'plan.json'))
    else:
        run(args.stage)
