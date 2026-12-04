"""Test the same historical skills after separating operation choice from operand binding."""
import argparse
import fcntl
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from rule_framework import bound_skill_check as method
from scripts import run_grounded_skill_trial as trial


read, sha, digest, freeze, require = trial.read, trial.sha, trial.digest, trial.freeze, trial.require
SPEC_PATH=trial.SPEC_PATH.with_name('bound_skill_trial.json')
SPEC=read(SPEC_PATH)
CODE=(*trial.CODE,Path(__file__),Path(method.__file__),SPEC_PATH)


def setup(base, cohort):
    root=base/'grounded_skill_trial'
    folder=root/'bound_operation'/cohort
    if cohort in ('development','confirmation'):
        parent=root/cohort
        public=read(parent/'public.json')
        assignments=read(parent/'assignments.json')
        expected={'development':'61140b83560ef299f1c801463c9e153e865e402a3d958a78a0e00bfc9be12014',
                  'confirmation':'69239384b5aab7e22a3e6a2ee8d7645f7b494695318494ccc691fc0dd101f658'}
        require(sha(parent/'assignments.json')==expected[cohort] and sha(parent/'public.json')==read(parent/'plan.json')['public'],
                'Frozen papers or assignments changed')
    else:
        rows,docs,_,_=trial.select(base)
        routes=read(base/'expert_skill_trial/routes.json')
        assessed=read(base/'gold_principle_trial/applicability_review.json')['assessments']
        ids=sorted((s for s in routes if s not in trial.SPEC['development_ids'] and assessed[s]['grade']=='direct'),
                   key=lambda s:digest([trial.SPEC['confirmation_salt'],'half',s]))
        require(len(ids)==9,'Direct application cohort changed')
        bindings=trial.anchor_rows(base)
        public={s:dict(target=rows[s],anchor=trial.anchor_record(base,bindings[s])) for s in ids}
        assignments={}
        for i,sid in enumerate(ids):
            job=routes[sid]['job']
            assignments[sid]=dict(job=job,historical_source=routes[sid]['source'],source='prior direct assignment',
                                  topic=trial.SPEC['subjects_by_bank_id_prefix'][job[:5]],
                                  skill={k:docs[job][k] for k in ('title','text')},half=1 if i<5 else 2)
    freeze(folder/'public.json',public)
    freeze(folder/'assignments.json',assignments)
    freeze(folder/'plan.json',dict(code={p.name:sha(p) for p in CODE},public=sha(folder/'public.json'),
           assignments=sha(folder/'assignments.json'),base_spec=sha(trial.SPEC_PATH),spec=sha(SPEC_PATH),
           bank=trial.SPEC['bank_sha256'],judge=trial.line.contract(),cohort=cohort,require_extra_hits=True,
           pure_config=sha(base/'step_pure/plan.json'),port=SPEC['ports'][cohort],
           phase='development' if cohort=='development' else 'confirmation',
           natural_ids=sorted(s for s in public if s!=trial.TWIN)))
    return folder


def inspect_case(job, *, folder, config):
    sid,arm,record,assigned=job
    ctx=SimpleNamespace(tokenizer=trial.prior.tok,client=trial.prior.client)
    row=record['target']
    before=dict(question=row['question'],context=row['context'])
    if arm!='empty':
        before['historical_subject']=assigned['topic']
    if arm=='skill':
        before['historical_skill']=assigned['skill']
    msg=trial.method.messages(method.PLAN,before)
    path=folder/'operations'/digest(msg)
    path.mkdir(parents=True,exist_ok=True)
    with (path/'operation.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prep=trial.infer(folder,path,msg,method.operation,config,ctx)
    operation=prep['value']
    lines=row['prediction'].splitlines()
    hints=method.passages(lines,operation['terms']) if operation else []
    data=dict(registered_operation=operation,search_windows=hints,**trial.method.target(row,record['anchor']))
    worker=folder/'checks'/sid/arm
    extract=trial.infer(folder,worker/'bind',trial.method.messages(method.BIND,data),
                        partial(method.binding,lines=lines),config,ctx)
    bound=extract['value']
    calculator=method.execute(operation,bound)
    data=dict(data,operand_binding=bound,calculator=calculator)
    verdict=trial.infer(folder,worker/'decide',trial.method.messages(method.DECIDE,data),trial.method.verdict,config,ctx)
    reason=verdict['value'] or {}
    diagnosis=None
    if reason.get('decision')=='contradiction' and operation and bound and bound['status']=='bound':
        diagnosis=dict(message=reason['reason'],evidence=dict(quote=bound['student_quote']),reference_ids=[])
    failed=any(r['status']!='complete' for r in (prep,extract,verdict)) or (reason.get('decision')=='contradiction' and not diagnosis)
    paths=(path,worker/'bind',worker/'decide')
    return sid,arm,dict(failed=bool(failed),diagnosis=diagnosis,registered_operation=operation,binding=bound,
                        calculator=calculator,decision=reason,request_hashes=[sha(p/'request.json') for p in paths],
                        raw_hashes=[sha(p/'raw.json') for p in paths])


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','confirm','run','verify'))
    cli.add_argument('cohort',choices=tuple(SPEC['ports']))
    cli.add_argument('--base',type=Path,default=trial.prior.OUT.parent)
    args=cli.parse_args()
    if args.action=='prepare':
        dest=setup(args.base,args.cohort)
        print(args.cohort,read(dest/'plan.json')['natural_ids'])
    elif args.action=='confirm':
        dest=args.base/'grounded_skill_trial/bound_operation'/args.cohort
        trial.prior.study.t.p.final.confirm(dest,sha(dest/'plan.json'))
    else:
        cards=(6,4,5,7) if args.cohort=='direct' else (7,5,4,6)
        trial.run(args.base,args.cohort,args.action=='run',prepare_trial=setup,checker=inspect_case,
                  files=CODE,port=SPEC['ports'][args.cohort],cards=cards)
