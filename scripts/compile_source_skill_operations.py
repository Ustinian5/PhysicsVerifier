"""Compile a historical skill into an immutable operation without any target problem."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
from pathlib import Path
import re
from types import SimpleNamespace
from unittest.mock import patch

from rule_framework import bound_skill_check as method
from scripts import run_grounded_skill_trial as trial


read,sha,digest,freeze,require=trial.read,trial.sha,trial.digest,trial.freeze,trial.require
PORT=18471
CODE=(*trial.CODE,Path(method.__file__),Path(__file__))
PROMPT="""Compile the one checking operation taught by this historical physics skill for later application to unknown student answers. No target paper is available. Preserve the physics, applicability boundary, and what specific claim or quantity the skill can refute. The student's choice of another correct method cannot by itself count as error. Do not introduce an example, target value, arbitrary tolerance or new physics.

Give brief search terms (including ordinary-language names for its variables), the operands to extract with meanings and consistent units, and a comparison criterion. For a numerical invariant or expected quantity, supply one machine-evaluable arithmetic expression. Use short ASCII operand names and only +, -, *, /, **, parentheses, pi, sqrt, sin, cos, tan, asin, acos, atan, log, exp, abs. Write just the expression, without an assignment or inequality; place the comparison in criterion. Allow justified dimensionless reference units, explicitly identified. For a qualitative or geometrical test that does not reduce naturally to one expression, use an empty expression and state the concrete relation to check in words.

Return JSON {"operation":"...","applies_when":"...","criterion":"...","terms":["..."],"operands":{"x":"meaning and unit"},"expression":"..."}."""


def source_operation(value):
    if not isinstance(value,dict) or not isinstance(value.get('operands'),dict):
        raise ValueError('Missing source operation')
    params=value['operands']
    if len(params)>12 or any(not isinstance(k,str) or not k.isidentifier() or not isinstance(v,str) for k,v in params.items()):
        raise ValueError('Unusable source operand')
    aliases={key:'x'+str(i+1) for i,key in enumerate(params) if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',key)}
    if set(aliases.values())&set(params):
        raise ValueError('Operand alias collision')
    renamed={aliases.get(k,k):v if k not in aliases else k+' — '+v for k,v in params.items()}
    expr=value.get('expression','')
    if not isinstance(expr,str):
        raise ValueError('Invalid source expression')
    expr=re.sub(r'\b[^\W\d]\w*\b',lambda m:aliases.get(m[0],m[0]),expr).replace('^','**')
    return method.operation(dict(value,operands=renamed,expression=expr))


def setup(base):
    bank=base/'expert_skill_trial/banks.json'
    require(sha(bank)==trial.SPEC['bank_sha256'],'Skill bank differs')
    public={k:v['expert']['skills'][0] for k,v in read(bank).items()}
    folder=base/'grounded_skill_trial/source_operations'
    freeze(folder/'public.json',public)
    freeze(folder/'plan.json',dict(code={p.name:sha(p) for p in CODE},public=sha(folder/'public.json'),
            bank=sha(bank),prompt=PROMPT,model='gpt-oss-120b',reasoning='medium',port=PORT))
    return folder


def compile_item(item,*,folder,config):
    key,skill=item
    ctx=SimpleNamespace(client=trial.prior.client,tokenizer=trial.prior.tok)
    msg=trial.method.messages(PROMPT,{'historical_skill':skill})
    path=folder/'items'/key
    result=trial.infer(folder,path,msg,source_operation,config,ctx)
    return key,dict(status=result['status'],reason=result['reason'],operation=result['value'],
                    source_skill=digest(skill),request=sha(path/'request.json'),raw=sha(path/'raw.json'))


def run(base,online):
    folder=setup(base)
    public=read(folder/'public.json')
    cfg=read(base/'step_pure/plan.json')['configuration']
    cfg=dict(cfg,model=cfg['model']['model'],api_base=f'http://127.0.0.1:{PORT}/v1')
    config=dict(configuration=cfg,configuration_sha256=digest(cfg))
    def measure():
        with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),
                                 initializer=trial.prior.initialize,initargs=(online,)) as pool:
            bank={}
            for key,rec in pool.map(partial(compile_item,folder=folder,config=config),sorted(public.items())):
                bank[key]=rec
                print(len(bank),'/',len(public),rec['status'],flush=True)
            freeze(folder/'bank.json',bank)
    if online:
        with patch.object(trial.runtime,'TRIAL_FILES',CODE),trial.runtime.runtime(folder,(6,5,4,7),PORT) as (_,start):
            if not (folder/'bank.json').exists():
                start()
                measure()
    else:
        measure()
        path=max(folder.glob('service_run_*/release.json'),key=lambda p:int(p.parent.name.split('_')[-1]))
        release=read(path)
        require(release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids']
                and not release['session_workers'] and not release['port_listeners'],'Service still in use')
        freeze(folder/'verification.json',dict(offline_replay=True,bank=sha(folder/'bank.json'),plan=sha(folder/'plan.json'),
               gpu=read(path.parent/'deployment.json')['gpu_index'],release=sha(path),released_unix=release['unix']))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','run','confirm','verify'))
    cli.add_argument('--base',type=Path,default=trial.prior.OUT.parent)
    args=cli.parse_args()
    if args.action=='prepare':
        print(setup(args.base))
    elif args.action=='confirm':
        folder=args.base/'grounded_skill_trial/source_operations'
        trial.prior.study.t.p.final.confirm(folder,sha(folder/'plan.json'))
    else:
        run(args.base,args.action=='run')
