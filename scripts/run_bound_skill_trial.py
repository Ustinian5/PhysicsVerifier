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
SOURCE_PROTOCOL = (
    "The same target-question self-plan is generated once for topic and complete skill, and the empty arm "
    "generates its own. Use exactly one operation in each arm. In the complete-skill arm the source-only "
    "120B-compiled historical operation fills that slot unchanged; if compilation failed use the same topic "
    "plan. All arms then bind their one operation against the same answer, execute with the same calculator "
    "and judge the recovered passage. Reuse exact existing target calls. Count matched-only and actual BM25 "
    "cohorts independently, including all failures. The true skill must beat both controls on new roots and "
    "satisfy the pre-registered whole-paper F1, paired interval, split-half, retention and judge criteria."
)


def plan_message(row,arm,assigned):
    before=dict(question=row['question'],context=row['context'])
    if arm!='empty':
        before['historical_subject']=assigned['topic']
    if arm=='skill' and 'source_operation' not in assigned:
        before['historical_skill']=assigned['skill']
    return trial.method.messages(method.PLAN,before)


def setup(base, cohort, *, source_bound=False):
    root=base/'grounded_skill_trial'
    folder=root/('source_bound' if source_bound else 'bound_operation')/cohort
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
    code={p.name:sha(p) for p in CODE}
    extra={}
    if source_bound:
        from scripts import compile_source_skill_operations as compiler
        bank_path=root/'source_operations/bank.json'
        require(read(bank_path.with_name('verification.json'))['bank']==sha(bank_path),'Source bank not verified')
        bank=read(bank_path)
        for row in assignments.values():
            op=bank[row['job']]
            require(op['source_skill']==digest(row['skill']),'Compiled operation from another skill')
            row.update(source_operation=op['operation'],source_operation_request=op['request'])
        code[Path(compiler.__file__).name]=sha(Path(compiler.__file__))
        extra=dict(source_protocol=SOURCE_PROTOCOL,operations=sha(bank_path))
    else:
        old=folder/'plan.json'
        if old.is_file() and sha(old)=='9b6b333a16b08697832efd39dfdc70cc9065db3918b035807304a8ba4492c600' and (folder/'readout.json').is_file():
            code[Path(__file__).name]=read(old)['code'][Path(__file__).name]
    freeze(folder/'public.json',public)
    freeze(folder/'assignments.json',assignments)
    freeze(folder/'plan.json',dict(code=code,public=sha(folder/'public.json'),
           assignments=sha(folder/'assignments.json'),base_spec=sha(trial.SPEC_PATH),spec=sha(SPEC_PATH),
           bank=trial.SPEC['bank_sha256'],judge=trial.line.contract(),cohort=cohort,require_extra_hits=True,
           pure_config=sha(base/'step_pure/plan.json'),port=SPEC['ports'][cohort],
           phase='development' if cohort=='development' else 'confirmation',
           natural_ids=sorted(s for s in public if s!=trial.TWIN),**extra))
    if source_bound:
        previous=root/'bound_operation'/cohort
        if (previous/'verification.json').is_file():
            keys={digest(plan_message(record['target'],a,assignments[s])) for s,record in public.items() for a in trial.ARMS}
            for key in keys:
                original=previous/'operations'/key
                dest=folder/'operations'/key
                dest.parent.mkdir(parents=True,exist_ok=True)
                if (original/'result.json').is_file() and not dest.exists():
                    dest.symlink_to(original.resolve(),target_is_directory=True)
            for record in (previous/'blind_judge/judgments').glob('*/result.json'):
                dest=folder/'blind_judge/judgments'/record.parent.name
                dest.parent.mkdir(parents=True,exist_ok=True)
                if not dest.exists():
                    dest.symlink_to(record.parent.resolve(),target_is_directory=True)
    return folder


def reuse_stage(folder, relative, msg, config):
    dest=folder/relative
    original=folder.parent.parent/'bound_operation'/folder.name/relative
    if dest.exists() or not (original/'result.json').is_file():
        return
    record=read(original/'result.json')
    if (record['configuration_sha256']==config['configuration_sha256'] and
            read(original/'request.json')['request']['messages']==msg):
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.symlink_to(original.resolve(),target_is_directory=True)


def inspect_case(job, *, folder, config):
    sid,arm,record,assigned=job
    ctx=SimpleNamespace(tokenizer=trial.prior.tok,client=trial.prior.client)
    row=record['target']
    source_bound='source_operation' in assigned
    msg=plan_message(row,arm,assigned)
    path=folder/'operations'/digest(msg)
    path.mkdir(parents=True,exist_ok=True)
    locks=folder/'locks'
    locks.mkdir(exist_ok=True)
    with (locks/path.name).open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        prep=trial.infer(folder,path,msg,method.operation,config,ctx)
    cached=assigned.get('source_operation') if arm=='skill' else None
    self_plan=prep['value']
    recovered=False
    if source_bound and self_plan is None:
        from scripts.compile_source_skill_operations import source_operation
        raw=read(path/'response.json')
        if not raw.get('error'):
            try:
                self_plan=source_operation(trial.judge.base.r.parse_json(raw['content']))
                recovered=True
            except (ValueError,TypeError,KeyError):
                pass
    operation=cached or self_plan
    lines=row['prediction'].splitlines()
    hints=method.passages(lines,operation['terms']) if operation else []
    data=dict(registered_operation=operation,search_windows=hints,**trial.method.target(row,record['anchor']))
    worker=folder/'checks'/sid/arm
    msg=trial.method.messages(method.BIND,data)
    if source_bound:
        reuse_stage(folder,(worker/'bind').relative_to(folder),msg,config)
    extract=trial.infer(folder,worker/'bind',msg,partial(method.binding,lines=lines),config,ctx)
    bound=extract['value']
    calculator=method.execute(operation,bound)
    data=dict(data,operand_binding=bound,calculator=calculator)
    msg=trial.method.messages(method.DECIDE,data)
    if source_bound:
        reuse_stage(folder,(worker/'decide').relative_to(folder),msg,config)
    verdict=trial.infer(folder,worker/'decide',msg,trial.method.verdict,config,ctx)
    reason=verdict['value'] or {}
    diagnosis=None
    if reason.get('decision')=='contradiction' and operation and bound and bound['status']=='bound':
        diagnosis=dict(message=reason['reason'],evidence=dict(quote=bound['student_quote']),reference_ids=[])
    failed=not operation or any(r['status']!='complete' for r in (extract,verdict)) or (reason.get('decision')=='contradiction' and not diagnosis)
    paths=(path,worker/'bind',worker/'decide')
    return sid,arm,dict(failed=bool(failed),diagnosis=diagnosis,registered_operation=operation,binding=bound,
                        calculator=calculator,decision=reason,request_hashes=[sha(p/'request.json') for p in paths],
                        raw_hashes=[sha(p/'raw.json') for p in paths],
                        **({'source_operation_used':bool(cached),'self_plan_shape_recovered':recovered} if source_bound else {}))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','confirm','run','verify'))
    cli.add_argument('cohort',choices=tuple(SPEC['ports']))
    cli.add_argument('--base',type=Path,default=trial.prior.OUT.parent)
    cli.add_argument('--source-bound',action='store_true',help='Use immutable operations compiled from historical skills.')
    args=cli.parse_args()
    prepare=partial(setup,source_bound=args.source_bound)
    if args.action=='prepare':
        dest=prepare(args.base,args.cohort)
        print(args.cohort,read(dest/'plan.json')['natural_ids'])
    elif args.action=='confirm':
        dest=args.base/'grounded_skill_trial'/('source_bound' if args.source_bound else 'bound_operation')/args.cohort
        trial.prior.study.t.p.final.confirm(dest,sha(dest/'plan.json'))
    else:
        cards=(6,4,5,7) if args.cohort=='direct' else (7,5,4,6)
        files=CODE
        if args.source_bound:
            from scripts import compile_source_skill_operations as compiler
            files=(*CODE,Path(compiler.__file__))
        trial.run(args.base,args.cohort,args.action=='run',prepare_trial=prepare,checker=inspect_case,
                  files=files,port=SPEC['ports'][args.cohort],cards=cards)
