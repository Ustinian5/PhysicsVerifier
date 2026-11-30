"""Extend the frozen checkpoint trial to all steps and test blind problem solving on fresh final families."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import os
from pathlib import Path
import time
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from rule_framework import step_transfer as method
from scripts import evaluate_blind_rescue as replay, pilot_step_transfer as trial, score_step_transfer as scorer

p, audit, vr, write, require = replay.p, trial.audit, trial.vr, trial.write, trial.require
node, wire, native = trial.node, trial.wire, trial.native
ROOT = replay.OUT
STEP, FINAL = ROOT/'checkpoint_extension',ROOT/'final_derivation'
PARENT = audit.OUT
NAMES=('empty',*p.policy.ARMS)
SOLVE = """Solve the physics problem independently. For each requested result give its physical meaning, the result with units or symbolic definitions, and a short calculation or invariant that checks it. Keep the original approximations and conventions explicit. If the given information cannot determine an answer, identify the missing premise. Be concise. Your solution is provisional and another reader will check it."""
SOLUTION=method.obj(results=method.array(method.obj(quantity=method.TEXT, result=method.TEXT, test=method.TEXT),12))
COMPARE = """Check whether the student's final answers satisfy the physics problem. A different reader attempted the problem before seeing this submission. Its proposed solution is fallible. For each possible disagreement, identify the same requested quantity and independently test it with the problem's premises. Check equivalence, units, rounding, sign conventions and the student's last answer to the relevant part. Historical notes can suggest a test. Using a different derivation or making an intermediate error that leaves a correct final answer is insufficient. Return incorrect only for a demonstrated wrong or missing requested final result. Cite its inclusive line numbers in the student answer, or the actual conclusion for an omitted part, and state the decisive calculation. Otherwise return correct or uncertain as warranted, with zero line numbers."""
VERDICT=method.obj(verdict={'type':'string','enum':['correct','incorrect','uncertain']},
                   line_start=method.INT,line_end=method.INT,check=method.TEXT)
TRIAL_FILES=(Path(__file__),*trial.CODE,Path(replay.__file__))


def freeze_step():
    original=vr.read(PARENT/'plan.json')
    require(original['files']=={f.name:vr.sha(f) for f in trial.CODE} and original['judge']==trial.judge.contract(),
            'Original checkpoint method changed')
    cohorts=vr.read(PARENT/'cohorts.json')['splits']
    used={r['id'] for group in ('development','confirmation') for r in cohorts[group]}
    audited={r['id'] for r in cohorts['audit']}
    public={r['id']:r for r in vr.read(audit.old.SOURCE/'inputs.json')}
    rows,records=audit.old.originals()
    old=vr.read(audit.old.SOURCE/'step_judge_first_pass/publication.json')['bindings']
    pure={v['id']:v['result_sha256'] for v in old if v['arm']=='pure'}
    ids=sorted(set(rows)-used,key=lambda s:vr.digest(['step-checkpoint-extension',s]))
    data={}
    for sid in ids:
        r=public[sid]
        rec=records[sid,'pure']
        earlier=[dict(message=d['message'],quote=d['evidence']['quote']) for d in rec['diagnostics']]
        require(set(r)=={'id','question','context','prediction'} and vr.sha(Path(rec['source']))==pure[sid]
                and not p.SENSITIVE.search(wire.compact([r,earlier])),'Invalid extension input')
        data[sid]=dict(r,earlier=earlier)
    require(len(ids)==51 and len(set(ids)-audited)==11 and len(used)==48,'Wrong remaining step cohort')
    write(STEP/'public.json',data)
    write(STEP/'cohorts.json',dict(splits={'replication':[dict(id=s,material_audited=s in audited) for s in ids]}))
    catalog=PARENT/'catalog.json'
    require(vr.sha(catalog)==original['catalog'],'Historical material catalog changed')
    link=STEP/'catalog.json'
    if not link.exists():
        os.link(catalog,link)
    # Only copy immutable, exact-request card artifacts into the extension. Never write to the old trial.
    for old in sorted((PARENT/'build/items').glob('*/result.json')):
        child=STEP/'build/items'/old.parent.name
        child.mkdir(parents=True,exist_ok=True)
        for name in ('request.json','raw.json','result.json'):
            target=child/name
            if not target.exists():
                os.link(old.with_name(name),target)
    write(STEP/'plan.json',dict(parent=vr.sha(PARENT/'plan.json'),judge=trial.judge.contract(),
        code={f.name:vr.sha(f) for f in TRIAL_FILES},public=vr.sha(STEP/'public.json'),
        cohorts=vr.sha(STEP/'cohorts.json'),catalog=vr.sha(link),
        scope='All remaining 51 questions, including 40 previously inspected for material quality and 11 outside '
              'that review. No previous checkpoint outputs for these 51. Also report the pooled 99.',
        threshold='At least +5 F1 pp vs pure and positive lower paired 95% bound on replication. '
                  'For a knowledge claim apply the same contrast vs equal-budget empty. '
                  'All arms reported; all published diagnoses subject to first-pass <=5% failures.'))


def freeze_final():
    cfg=vr.read(p.SOURCE/'plan.json')['configuration']
    require(all(vr.sha(p.SOURCE/(k+'.json'))==cfg['released_files'][k] for k in ('inputs','labels_private')),
            'Different formal final cohort')
    files=vr.read(p.SOURCE/'metrics.json')['files']
    rows=p.final.eligible_inputs(vr.read(p.SOURCE/'inputs.json'),cfg)
    labels=vr.read(p.SOURCE/'labels_private.json')
    _,families=audit.families()
    earlier=vr.read(p.OUT/'design.json')['cohorts']
    seen={s for ids in earlier.values() for s in ids}
    seen.update(vr.read(p.archive.OUT/'cohort.json')['final_structured'])
    seen.update(x['id'] for x in vr.read(replay.line.OUT/'design.json')['cohort'])
    seen.update(e['id'] for bank in vr.read(p.OUT/'material_sample.json').values()
                for items in bank['examples'].values() for e in items)
    excluded={families[s] for s in seen}
    used=set(excluded)
    chosen={}
    ordered=sorted(rows,key=lambda r:vr.digest(['independent-final-validation-20261130',r['id']]))
    queues={label:iter([r for r in ordered if labels[r['id']]['verdict']==label]) for label in ('incorrect','correct')}
    for position in range(64):
        for row in queues[('incorrect','correct')[position%2]]:
            sid=row['id']
            if families[sid] in used:
                continue
            banks={a:p.packet(row,a,files)[0] for a in p.policy.ARMS}
            if p.SENSITIVE.search(wire.compact([row,banks])):
                continue
            require(set(row)=={'id','question','context','prediction'},'Online final field mismatch')
            base=p.policy.verdict(p.frozen(p.source_path(sid,'pure'),files))
            require(base in ('correct','incorrect'),'Frozen final baseline unavailable')
            chosen[sid]=dict(row=row,base=base,materials=banks,family=families[sid])
            used.add(families[sid])
            break
    require(len(chosen)==64,'Not enough distinct eligible final families')
    write(FINAL/'public.json',chosen)
    write(FINAL/'plan.json',dict(code={f.name:vr.sha(f) for f in TRIAL_FILES},public=vr.sha(FINAL/'public.json'),
        archive=vr.sha(p.SOURCE/'metrics.json'),excluded_prior_families=len(excluded),n=64,classes=[32,32],
        protocol='Freeze all pure incorrect verdicts. For every formerly accepted paper, first solve from the '
                 'problem and public context alone, then independently compare the final quantities against the student. '
                 'Use an identical comparison in the no-material and three historical-material arms. '
                 'Only a supported incorrect answer may change the verdict. Retain baseline on failure or uncertainty. '
                 'The solution is model-generated, not an official answer. No benchmark outcomes enter either request.',
        budgets={'solve':6144,'compare':6144},date=node.CHECK_DATE,model=wire.MODEL,solve=SOLVE,compare=COMPARE,
        scope='64 previously unused families, balanced by official frozen verdict only. Primary empty-vs-pure and '
              'rule-tree-vs-empty contrasts. Report all three knowledge contrasts, all fallback and technical counts.',
        threshold='At least +5 F1 pp and a positive lower 95% paired interval. Report the exact two-sided paired p.'))


def initializer():
    scorer.OUT=STEP
    scorer.initialize()


def judge_pool(**kwargs):
    kwargs['initializer']=initializer
    return ProcessPoolExecutor(**kwargs)


@contextmanager
def runtime(folder,cards,port):
    from transformers import AutoTokenizer
    sig=vr.sha(folder/'plan.json')
    cfg=vr.read(folder/'plan.json')
    require(cfg['code']=={f.name:vr.sha(f) for f in TRIAL_FILES} and cfg['public']==vr.sha(folder/'public.json'),
            'Trial or public packet changed')
    with p.final.base.r.run_lock(folder/'active.lock'), ExitStack() as stack:
        p.final.base.runtime.wait_detached(folder,sig)
        ctx=SimpleNamespace(url='',tokenizer=AutoTokenizer.from_pretrained(node.host.HOT/'models/gpt-oss-120b',
                         local_files_only=True),client=stack.enter_context(httpx.Client(trust_env=False)))
        stack.enter_context(patch.object(wire,'DATE',node.CHECK_DATE))
        def open_service():
            if ctx.url:
                return
            while True:
                require(not (folder/'STOP').exists(),'Stop requested')
                snap=node.host.resources()
                gpu=next((g for g in cards if node.host.idle_card(dict(snap,gpus=[r for r in snap['gpus'] if int(r[0])==g]))),None)
                if gpu is not None:
                    break
                vr.atomic(folder/'progress.json',dict(state='waiting for idle GPU',cards=cards,unix=time.time()))
                time.sleep(20)
            url=f'http://127.0.0.1:{port}/v1'
            run=folder/('service_run_'+str(1+len(list(folder.glob('service_run_*')))))
            run.mkdir()
            old=node.host.service_script
            def batched(configuration):
                script,paths=old(configuration)
                require(script.count('--max-num-seqs 1 ')==1,'Unrecognized service script')
                return script.replace('--max-num-seqs 1 ','--max-num-seqs 4 '),paths
            stack.enter_context(patch.object(node.host,'service_script',batched))
            stack.enter_context(patch.object(native,'OUT',run))
            stack.enter_context(patch.object(native,'PORT',port))
            stack.enter_context(native.service(dict(configuration_sha256=sig,configuration=dict(api_base=url,
                                              fixed_harmony_date=node.CHECK_DATE)),gpu))
            ctx.url=url
            vr.atomic(folder/'progress.json',dict(state='inference',gpu=gpu,port=port,unix=time.time()))
        yield ctx,open_service


def run_step():
    with runtime(STEP,(6,5),trial.judge.PORT) as (ctx,open_service), patch.object(trial,'OUT',STEP), \
            patch.object(trial,'PLAN',STEP/'plan.json'), patch.object(scorer,'OUT',STEP), \
            patch.object(scorer,'ProcessPoolExecutor',judge_pool):
        cfg=vr.read(STEP/'plan.json')
        require(cfg['cohorts']==vr.sha(STEP/'cohorts.json') and cfg['catalog']==vr.sha(STEP/'catalog.json'),
                'Different step draws or cards')
        dest=STEP/'replication'
        if not (dest/'publication.json').exists():
            try:
                trial.generate('replication',ctx)
            except wire.MissingResponse:
                open_service()
                trial.generate('replication',ctx)
        if not (dest/'results.json').exists():
            scorer.run('replication',f'http://127.0.0.1:{trial.judge.PORT}/v1',open_service)
    pool_steps()


def pool_steps():
    batches=[PARENT/'development',PARENT/'confirmation',STEP/'replication']
    old,merged={},{}
    for folder in batches:
        r=vr.read(folder/'results.json')
        require(vr.sha(folder/'details.json')==r['details'],'Changed per-question measurements')
        d=vr.read(folder/'details.json')
        for arm,items in d.items():
            merged.setdefault(arm,[]).extend(items)
            old.setdefault(arm,[]).append(r['scores'][arm]['first_pass'])
    scores={}
    for arm,rows in merged.items():
        require(len(rows)==len({r['id'] for r in rows})==99,'Invalid pooled cohort')
        s=audit.old.step.judge.match.summarize(rows)
        n=sum(v['total'] for v in old[arm])
        tech=sum(v['technical_failures'] for v in old[arm])
        loc=sum(v['located'] for v in old[arm])
        s.update(first_pass=dict(total=n,technical_failures=tech,rate=tech/n,located=loc,
                                no_passage=sum(v['no_passage'] for v in old[arm]),passed=tech/n<=.05))
        for ref in ('pure','empty'):
            if arm!=ref and not (arm=='pure' and ref=='empty'):
                s['vs_'+ref]=p.policy.paired_f1(merged[ref],rows)
        scores[arm]=s
    write(STEP/'pooled.json',dict(scores=scores,source={str(f):vr.sha(f/'results.json') for f in batches}))


def generate_final(ctx):
    from collections import Counter
    rows=vr.read(FINAL/'public.json')
    summary={}
    def one(sid):
        record=rows[sid]
        row=record['row']
        if record['base']=='incorrect':
            return dict(pure='incorrect',judgments={a:dict(verdict='incorrect',status='protected') for a in NAMES})
        public=dict(question=row['question'],context=row['context'])
        solve=trial.emit(FINAL,'solve',public,SOLVE,SOLUTION,ctx,6144)
        outcomes={}
        cache={}
        for arm in NAMES:
            notes=[] if arm=='empty' else record['materials'][arm]
            if not solve['output'].get('results'):
                outcomes[arm]=dict(verdict='correct',status='no_independent_solution')
                continue
            payload=dict(**public,student_lines=list(enumerate(row['prediction'].splitlines(),1)),
                         independent_attempt=solve['output']['results'],historical_material=notes)
            key=vr.digest(payload)
            if key not in cache:
                cache[key]=trial.emit(FINAL,'compare',payload,COMPARE,VERDICT,ctx,6144)
            call=cache[key]
            value=call['output']
            verdict=value.get('verdict')
            status=verdict or 'content_failure'
            if verdict=='incorrect':
                lines=row['prediction'].splitlines()
                i,j=value['line_start'],value['line_end']
                if not (1<=i<=j<=len(lines) and ''.join(lines[i-1:j]).strip() and value['check'].strip()):
                    status='unlocated_objection'
            outcomes[arm]=dict(verdict='incorrect' if status=='incorrect' else 'correct',status=status,
                               call=call['key'],materials=[m['id'] for m in notes])
        return dict(pure=record['base'],solve=solve['key'],judgments=outcomes)
    with ThreadPoolExecutor(max_workers=4) as workers:
        for sid,result in zip(rows,workers.map(one,rows)):
            summary[sid]=result
            if ctx.url:
                vr.atomic(FINAL/'counts.json',dict(processed=len(summary),total=len(rows)))
    write(FINAL/'publication.json',summary)
    cfg=vr.read(p.SOURCE/'plan.json')['configuration']
    require(vr.sha(p.SOURCE/'labels_private.json')==cfg['released_files']['labels_private'],'Changed final labels')
    truth=vr.read(p.SOURCE/'labels_private.json')
    ids=sorted(rows)
    labels=[truth[s]['verdict'] for s in ids]
    require(Counter(labels)=={'incorrect':32,'correct':32},'Wrong final targets')
    groups={'pure':[summary[s]['pure'] for s in ids]}
    scores={}
    for arm in NAMES:
        groups[arm]=[summary[s]['judgments'][arm]['verdict'] for s in ids]
    for arm,g in groups.items():
        v=p.metrics(labels,g)
        for ref in ('pure','empty'):
            if ref!=arm and not (arm=='pure' and ref=='empty'):
                v['vs_'+ref]=replay.final_pair(labels,groups[ref],g)
        if arm!='pure':
            v['delivery']=dict(Counter(summary[s]['judgments'][arm]['status'] for s in ids))
        scores[arm]=v
    write(FINAL/'results.json',dict(scores=scores,publication=vr.sha(FINAL/'publication.json'),design=vr.sha(FINAL/'plan.json')))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('freeze','run','confirm'))
    cli.add_argument('level',choices=('step','final'))
    args=cli.parse_args()
    node.node()
    folder=STEP if args.level=='step' else FINAL
    if args.command=='freeze':
        (freeze_step if args.level=='step' else freeze_final)()
    elif args.command=='confirm':
        node.confirm(folder,vr.sha(folder/'plan.json'))
    elif args.level=='step':
        run_step()
    else:
        with runtime(FINAL,(7,4),18083) as (ctx,open_service), patch.object(trial,'OUT',FINAL):
            try:
                generate_final(ctx)
            except wire.MissingResponse:
                open_service()
                generate_final(ctx)


if __name__=='__main__':
    main()
