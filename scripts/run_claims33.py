"""Fixed33 local, three readings of a critic. No strong decisions in inference inputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
import importlib.metadata
from pathlib import Path
from threading import RLock
import time

from rule_framework.verified_resume import atomic, digest, read, sha
from scripts import run_local_judge33 as base, judge33_claims as policy

NAME = 'local_judge33_claims_20261216'
ROOT = Path('results') / NAME
PARENT = 'eda9739f47da5b6dd35427e4a3618d36549e196951a9a136edd433fc883ac01c'
WORKERS = 8
CONFIG = dict(parallel_requests=WORKERS, max_num_seqs=WORKERS, cudagraph_capture_sizes=[1,2,4,8])
model, require, write = base.model, base.require, base.write
runner = model.runner
server = runner.server
transport = base.backend.judge.transport


def assemble(rows, cards, folder):
    result, audit = {}, {}
    for i, row in enumerate(rows,1):
        path = folder / 'author' / f'{i:02}'
        packet, answers = read(path/'packet.json'), read(path/'cards.json')
        review = read(folder/'audit'/f'{i:02}.json')
        issues = {r['root_id']:dict(base=r,card=cards[row['id']][r['root_id']]) for r in row['roots']}
        require(packet==dict(question=row['question'], context=row['context'], items=issues)
                and answers['packet']==digest(packet) and review['source']==digest(answers)
                and set(answers['claims'])==set(issues)==set(review['review']), 'Changed author or review inputs')
        items = {}
        for root in issues:
            item = review['review'][root]
            final = dict(answers['claims'][root],**item['patch'])
            require(item['reason'].strip() and set(final)==set(policy.ROLES)
                    and len(set(final.values()))==3 and all(t.strip() for t in final.values()), 'Bad alternatives')
            items[root] = final
        result[row['id']] = items
        audit[row['id']] = dict(draft=digest(answers),review=digest(review),
                                changes={k:v for k,v in review['review'].items() if v['patch']})
    return result, audit


def tasks(rows, panel, claims):
    batch = []
    for k,spec in panel['jobs'].items():
        row = rows[spec['i']-1]
        for view in policy.VIEWS:
            cards = claims[row['id']]
            msg = policy.messages(row,spec,cards,view)
            h = digest([row['id'],msg])
            batch.append((k,view,row,msg,h,partial(policy.validate,row,cards,view)))
    return sorted(batch,key=lambda x:digest([base.SEED,x[4]]))


def plan(rows,panel,claims):
    cfg = base.backend.contract()
    require(digest(cfg)==model.direct.JUDGE, 'Different parent inference protocol')
    cfg = dict(cfg,protocol=policy.VERSION,instruction=policy.PROMPTS,implementation=sha(policy.__file__),
               serving=CONFIG)
    schedule = [[k,v,h] for k,v,r,m,h,f in tasks(rows,panel,claims)]
    require(len(schedule)==len({h for _,_,h in schedule})==891,'Duplicate or missing request')
    return dict(parent=PARENT, model=cfg, rows=digest(rows), panel=digest(panel), claims=digest(claims),
                schedule=schedule, execution=sha(__file__), primary='vote', baseline='fallback',
                study=read_plan_rules(), selected_root='at least two of three votes',
                evidence='canonical unique Bench quote for each selected ID', seed=base.SEED)


def read_plan_rules():
    return dict(bootstrap=10000,unit='paper',metric='valid_exact_root_set',all_published=True,
                primary='judge1',replication='judge2',max_positive_drop=.03,noninferiority=.03,
                max_f1_gap=.015,max_gain_gap=.02,contrasts=[['V','U'],['linked','rules']])


def prepare():
    old = ROOT.parent/base.NAME
    rows,panel,cards = base.verify(old)
    require(sha(old/'freeze.json')==PARENT,'Wrong parent study')
    claims,audit = assemble(rows,cards,ROOT)
    for name,obj in [('claims',claims),('audit_summary',audit),('labels',rows),('panel',panel),
                     ('parent',read(old/'freeze.json')),('freeze',plan(rows,panel,claims))]:
        write(ROOT/(name+'.json'),obj)
    verify(ROOT)


def verify(out):
    data = tuple(read(out/n) for n in ('labels.json','panel.json','claims.json'))
    parent = read(out/'parent.json')
    require(parent==read(Path('results')/base.NAME/'freeze.json') if out==ROOT else True,'Parent drift')
    require(digest(parent)=='5161981cfdcca88ae3937f3eb521f4831165640c2981428e0ddf097e056967e0' and parent['study']==read_plan_rules()
            and parent['rows']==digest(data[0]) and parent['panel']==digest(data[1]),'Parent mismatch')
    expect = plan(*data)
    require(expect==read(out/'freeze.json'),'Unregistered evaluation')
    for row in data[0]:
        ids = {x['root_id'] for x in row['roots']}
        policy.project(row, ids, 'Validation')
        for view in policy.VIEWS:
            options = policy.checklist(row,data[2][row['id']],view)[1]
            require({r for r,m in options.values() if m=='support'}==ids,'Missing option')
    return data


def concurrency(script):
    # Use the existing verified, loopback-only launchers; alter only the capacity for this trial.
    for a,b in [('--max-num-seqs 1 ',f'--max-num-seqs {WORKERS} '),
                ('"cudagraph_capture_sizes":[1]', '"cudagraph_capture_sizes":[1,2,4,8]')]:
        require(script.count(a)==1,'Different launcher')
        script=script.replace(a,b)
    return script


def start(folder,on13,gpu,stop,signature):
    if on13:
        node=runner.node
        physical,script,cfg,proof=node.launcher()
        ctx=server.serve_verified_card(folder,gpu,stop,signature,model=cfg['model'],date=cfg['fixed_harmony_date'],
                script=concurrency(script),project=base.model.runner.base.cohort.PROJECT,locks=node.RUNS,
                cache=node.HOT/'physicsverifier_cache/oss120b_corrected',extra_env={},proof=proof)
        return physical,ctx
    host=server.host
    server.node()
    require(gpu in (4,5,6,7),'Wrong device')
    cfg = read(host.OUT/'plan.json')['configuration']
    versions = read(host.OUT.parent/'evaluation/runtime.json')['packages']
    env = read(host.CONTROL/'environment.json')
    require(env['verified'] and env['prefix']==str(host.ENV) and
            all(importlib.metadata.version(k)==v for k,v in versions.items()),'Different inference environment')
    proof = read(host.CONTROL/'attempts/2/deployment.json')['weights_receipt_sha256']
    redirect = host.weight_location(cfg,folder,proof)
    script,_=host.service_script(cfg)
    if redirect is not None:
        script=server.use_verified_checkpoint(script,redirect)
    ctx=server.serve_verified_card(folder,gpu,stop,signature,model=cfg['model'],date=server.CHECK_DATE,
            script=concurrency(script),project=host.ROOT,locks=host.HOT/'locks',cache=host.HOT/'cache/gptoss120b',
            extra_env={'VLLM_MODEL_REDIRECT_PATH':str(redirect)},proof=proof)
    return host.HOT/'models/gpt-oss-120b',ctx


class Tokenizer:
    """Protect local tokenization, without serializing inference."""
    def __init__(self,path):
        from transformers import AutoTokenizer
        self.base=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.lock=RLock()

    def __getattr__(self,name):
        def call(*args,**kwargs):
            with self.lock:
                return getattr(self.base,name)(*args,**kwargs)
        return call


def request(out,task,cfg,endpoint=None,client=None,tokenizer=None):
    k,view,row,msg,h,validator = task
    folder = out/'judgments'/h
    if not (folder/'endpoint.json').exists() and endpoint:
        write(folder/'endpoint.json',endpoint)
    url=read(folder/'endpoint.json')
    require(url in model.URLS, 'Unexpected inference endpoint')
    contract=dict(cfg,api_base=url)
    binding=dict(configuration=contract,configuration_sha256=digest(contract))
    args=(folder,msg,cfg['max_tokens'],validator,binding)
    if not (folder/'result.json').exists():
        require(url==endpoint and client is not None and not (out/'STOP').exists(),'Missing first response')
        transport.request_once(out,*args,tokenizer,client)
    saved=transport.saved_request(*args)
    return saved['value'] if saved['status']=='complete' else base.fallback(saved['reason'])


def collect(out,data):
    rows,panel,claims=data
    cfg=read(out/'freeze.json')['model']
    results={view:{} for view in policy.VIEWS}
    for task in tasks(*data):
        k,view=task[:2]
        results[view][k]=request(out,task,cfg)
    results['vote']={k:policy.votes(rows[j['i']-1],{v:results[v][k] for v in policy.VIEWS})
                     for k,j in panel['jobs'].items()}
    write(out/'answers.json',results)
    write(out/'readout.json',dict(freeze=sha(out/'freeze.json'),answers=digest(results)))
    return results


def execute(out,data,folder,on13,signature):
    import httpx
    cfg=read(out/'freeze.json')['model']
    jobs=tasks(*data)
    todo=[x for x in jobs if not (out/'judgments'/x[4]/'result.json').exists()]
    if todo:
        snapshot=server.host.resources()
        if not on13:
            snapshot['gpus']=[g for g in snapshot['gpus'] if int(g[0]) in (4,5,6,7)]
        device=server.host.idle_card(snapshot)
        require(device is not None,'No free GPU')
        path,context=start(folder,on13,int(device[0]),out/'STOP',signature)
        tok=Tokenizer(path)
        completed=len(jobs)-len(todo)
        with context as endpoint, httpx.Client(trust_env=False) as client, ThreadPoolExecutor(WORKERS) as pool:
            pending={pool.submit(request,out,t,cfg,endpoint,client,tok) for t in todo}
            try:
                for future in as_completed(pending):
                    future.result()
                    completed+=1
                    atomic(out/'progress.json',dict(completed=completed,total=len(jobs),unix=time.time()))
                    if completed==1 or completed%25==0 or completed==len(jobs):
                        print(completed,'/',len(jobs),flush=True)
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
    collect(out,data)
    write(folder/'replay.json',dict(result=sha(out/'readout.json'),freeze=signature))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','verify','run','confirm'))
    parser.add_argument('--attempt',type=int,default=1)
    args=parser.parse_args()
    if args.action=='prepare':
        prepare()
        print(sha(ROOT/'freeze.json'))
        return
    parent,on13,guard=model.host()
    out=parent.parent/NAME
    data=verify(out)
    signature=sha(out/'freeze.json')
    if args.action=='verify':
        if on13:
            concurrency(runner.node.launcher()[1])
        else:
            host=server.host
            concurrency(host.service_script(read(host.OUT/'plan.json')['configuration'])[0])
        print(signature)
        return
    runner.detached(out,args.attempt,signature,lambda f:execute(out,data,f,on13,signature),
                    args.action=='confirm',check_host=guard)


if __name__=='__main__':
    main()
