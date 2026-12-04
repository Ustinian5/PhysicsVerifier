"""A separate, blinded consistency check on all eight papers after the verifier run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import audit_gold_principle_trial as audit
from scripts import run_paired_case_application as study


trial = study.trial
read, sha, freeze, require = study.read, study.sha, study.freeze, study.require
PORT = 18474
FILES = (*study.FILES, Path(audit.__file__), Path(__file__))


def setup(base):
    primary = base/'grounded_skill_trial'/study.COHORT
    folder = primary/'consistency_audit'
    proof = read(primary/'verification.json')
    require(all(proof[k]==sha(primary/(k+'.json')) for k in ('publication','plan','readout')), 'Different primary result')
    additions = read(primary/'publication.json')
    papers = read(primary/'public.json')
    freeze(folder/'registration.json', dict(pairs=sorted(additions)))
    refs_path = folder/'selector_references.json'
    if not refs_path.exists():
        with patch.multiple(audit.trial, OUT=folder, BASE=base.parent, BENCH=base.parent/'aligned_old99/evaluation', REPO=base.parents[2]):
            audit.trial.prepare_selector_references()
    refs = read(refs_path)
    rows = {r['id']:r for r in audit.trial.judge.benchmark(base.parent/'aligned_old99/evaluation')[0]}
    packets, memberships = {}, {}
    for sid, arms in additions.items():
        anchor = papers[sid]['anchor']
        groups = dict(anchor=dict(diagnostics=anchor))
        groups.update({a:dict(diagnostics=anchor+([rec['diagnosis']] if rec['diagnosis'] else [])) for a,rec in arms.items()})
        body, sequence = audit.masked_packet(sid, rows[sid], groups, refs[sid])
        packets[sid] = body
        memberships[sid] = {arm:[sequence.index(trial.digest([sid,d['message'],d['evidence']['quote']])) for d in v['diagnostics']] for arm,v in groups.items()}
    freeze(folder/'public.json',packets)
    freeze(folder/'memberships.json',memberships)
    freeze(folder/'plan.json',dict(code={p.name:sha(p) for p in FILES}, public=sha(folder/'public.json'),
           official_references=sha(refs_path), membership=sha(folder/'memberships.json'), primary=proof['publication'],
           prompt=trial.digest(audit.INSTRUCTION), port=PORT, model='GPT-OSS-120B medium',
           scope='Supplementary physics audit using the unchanged archived prompt, masked arms and all published candidates. The primary line judgments remain frozen.'))
    return folder


def checked(value, packet):
    if not isinstance(value,dict) or not isinstance(value.get('judgments'),list):
        raise ValueError('Missing candidate judgments')
    entries = value['judgments']
    if any(not isinstance(x,dict) or type(x.get('index')) is not int for x in entries) or sorted(x['index'] for x in entries)!=list(range(len(packet['candidates']))):
        raise ValueError('Different anonymous candidates')
    roots = {r['root_id'] for r in packet['reference_roots']}
    checks = {}
    for x in entries:
        kind, ids, quote, reason = (x.get(k) for k in ('category','root_ids','target_quote','reason'))
        if (kind not in ('matched','valid_other','unsupported') or not isinstance(ids,list) or any(k not in roots for k in ids)
                or (kind=='matched')!=bool(ids) or not isinstance(quote,str) or not isinstance(reason,str) or not reason.strip()):
            raise ValueError('Unusable physical disposition')
        checks[str(x['index'])] = dict(category=kind,roots=ids,verbatim=bool(quote) and quote in packet['student_solution'],reason=reason)
    return checks


def examine(item, *, folder, config):
    sid,packet = item
    if not packet['candidates']:
        return sid,dict(status='complete',checks={})
    ctx = SimpleNamespace(tokenizer=trial.prior.tok,client=trial.prior.client)
    path = folder/'calls'/sid
    r = trial.infer(folder,path,trial.method.messages(audit.INSTRUCTION,packet),partial(checked,packet=packet),config,ctx)
    return sid,dict(status=r['status'],checks=r['value'],raw=sha(path/'raw.json'),request=sha(path/'request.json'))


def run(base, online):
    folder = setup(base)
    cfg = read(base/'step_pure/plan.json')['configuration']
    cfg = dict(cfg,model=cfg['model']['model'],api_base=f'http://127.0.0.1:{PORT}/v1')
    config = dict(configuration=cfg,configuration_sha256=trial.digest(cfg))
    def measure():
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),initializer=trial.prior.initialize,initargs=(online,)) as pool:
            responses = dict(pool.map(partial(examine,folder=folder,config=config),sorted(read(folder/'public.json').items())))
        freeze(folder/'judgments.json',responses)
        membership = read(folder/'memberships.json')
        summary = {}
        for sid,v in responses.items():
            if v['checks'] is None:
                summary[sid] = None
                continue
            summary[sid] = {a:sorted({k for i in idx for k in v['checks'][str(i)]['roots'] if v['checks'][str(i)]['verbatim']}) for a,idx in membership[sid].items()}
        freeze(folder/'root_coverage.json',summary)
    if online:
        with patch.object(trial.runtime,'TRIAL_FILES',FILES),trial.runtime.runtime(folder,(6,7,4,5),PORT) as (_,start):
            if not (folder/'judgments.json').exists():
                start()
                measure()
    else:
        measure()
        path = max(folder.glob('service_run_*/release.json'),key=lambda f:int(f.parent.name.split('_')[-1]))
        v = read(path)
        require(v['gauges'] and not any(v['gauges'].values()) and not v['owned_gpu_pids'] and not v['port_listeners'] and not v['session_workers'],'Service is still in use')
        freeze(folder/'verification.json',dict(offline_replay=True,plan=sha(folder/'plan.json'),judgments=sha(folder/'judgments.json'),
               coverage=sha(folder/'root_coverage.json'),release=sha(path),gpu=read(path.parent/'deployment.json')['gpu_index']))


if __name__ == '__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','confirm','run','verify'))
    cli.add_argument('--base',type=Path,default=trial.prior.OUT.parent)
    args=cli.parse_args()
    if args.action=='prepare':
        print(setup(args.base))
    elif args.action=='confirm':
        folder=args.base/'grounded_skill_trial'/study.COHORT/'consistency_audit'
        trial.prior.study.t.p.final.confirm(folder,sha(folder/'plan.json'))
    else:
        run(args.base,args.action=='run')
