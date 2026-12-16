"""Build a self-contained Bench, three-view scorer and sealed audit material."""
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from scripts import (package_local_judge33 as earlier, run_claims33 as run,
                     consensus_claims33 as strict, attribution_claims33 as att,
                     score_claims33 as scoring, probe_claims33 as probes)
from rule_framework.verified_resume import digest, sha, read

ROOT = run.ROOT
ARCHIVE = ROOT/'fixed33-claims.zip'
LOCAL = ROOT/'fixed33-local-only.zip'
EXP = Path('experiments/claims33')
save, require = earlier.save, run.require


def check_response(folder, msg, validator, configuration):
    """Offline integrity check of the CPU/GPU receipts, independent of server paths."""
    receipt = read(folder/'result.json')
    paths = {Path(k).name:v for k,v in receipt['files'].items()}
    require(set(paths)=={'request.json','response.json','raw.json'}
            and all(sha(folder/k)==h for k,h in paths.items()), 'Missing raw job')
    request, response, raw = [read(folder/k) for k in ('request.json','response.json','raw.json')]
    cfg = dict(configuration,api_base=read(folder/'endpoint.json'))
    codec = run.model.base.transport.base.r
    body = dict(run.model.study.prep.body(msg,cfg['model']),max_tokens=cfg['max_tokens'])
    require(cfg['api_base'] in run.model.URLS and request['request']==body
            and request['request_sha256']==codec.sha256_value(body)
            and receipt['binding']==digest([msg,cfg['max_tokens'],digest(cfg)])
            and receipt['input_sha256']==digest(msg) and receipt['configuration_sha256']==digest(cfg)
            and response['http_status']==200 and response['model_ids']==[raw['model']]==[cfg['model']]
            and receipt['usage']==raw['usage'] and response['raw_sse_sha256']==paths['raw.json']
            and not receipt['resampled'] and receipt['effective_input']['sha256']==digest(raw['prompt_token_ids']),
            'Changed identity or receipt')
    if receipt['status']=='complete':
        raw_value=codec.parse_json(response['content'])
        require(not response.get('error') and validator(raw_value)==receipt['value'], 'Unverified decision')
    else:
        require(receipt['status']=='content_failure' and receipt['reason'] and not receipt['value'],
                'Unclassified failure')
        if not response.get('error'):
            try:
                validator(codec.parse_json(response['content']))
            except (ValueError,KeyError,TypeError) as e:
                require(receipt['reason']==type(e).__name__+': '+str(e),'Changed rejection')
            else:
                raise ValueError('Originally invalid response passed schema')
        raw_value=dict(failure=receipt['reason'])
    return raw_value,receipt['effective_input']['sha256']


def export_jobs(folder, out, data, name):
    plan=read(out/'freeze.json')
    approvals={v:{} for v in run.policy.VIEWS}
    tokens={}
    for k,v,_,msg,h,f in run.tasks(*data):
        original,token_sha=check_response(out/'judgments'/h,msg,f,plan['model'])
        approvals[v][k]=original
        tokens[h]=token_sha
    require(len(tokens)==len(plan['schedule']),'Missing judgments')
    save(folder/(name+'.json'),dict(approvals=approvals,tokens=tokens,protocol=plan,
            summary=read(out/'score/summary.json'),consensus=read(out/'consensus/summary.json')))


def export_attribution(folder):
    _,_,jobs,cfg=att.study(ROOT)
    values,tokens={},{}
    for _,_,_,msg,h,validate in jobs:
        values[h],tokens[h]=check_response(att.ROOT/'judgments'/h,msg,validate,cfg)
    plan=read(att.ROOT/'freeze.json')
    summary=read(att.ROOT/'summary.json')
    require(summary['freeze']==sha(att.ROOT/'freeze.json') and summary['raw']==digest(read(att.ROOT/'values.json'))
            and list(values)==plan['schedule'],'Attribution evidence drift')
    save(folder/'attribution.json',dict(values=values,tokens=tokens,protocol=plan,summary=summary))


def save_criteria(folder,claims,plan):
    save(folder/'claims.json',dict(items=claims,model=plan['model'],questions=read(att.ROOT/'questions.json'),
         attribution_model=read(att.ROOT/'freeze.json')['model']))


def modules(folder):
    pkg=folder/'frozen'
    module=earlier.module
    m=run.policy
    module(pkg,'policy',f'''import json
from collections import Counter
from . import lines
from .utils import digest
VERSION={m.VERSION!r}
VIEWS={m.VIEWS!r}
ROLES={m.ROLES!r}
PROMPTS={m.PROMPTS!r}''',[m.order,m.checklist,m.messages,m.project,m.validate,m.votes])
    module(pkg,'claims', '''from functools import partial
from types import SimpleNamespace
from . import policy, runbook as base
from .utils import digest, require
from .analysis_free import targets
import json
stats = SimpleNamespace(targets=targets)
PROMPT = '''+repr(att.PROMPT),[run.tasks,scoring.adjudicate,strict.consensus,att.validate,att.targeted,att.resolve])
    module(pkg,'analysis_free','',[scoring.stats.targets])
    module(pkg,'claim_report','''import numpy as np
from types import SimpleNamespace
from . import analysis as stats, runbook as base, policy
from .claims import adjudicate
from .claims import consensus
from .utils import digest, require
run = SimpleNamespace(base=base)
scoring = SimpleNamespace(stats=stats,adjudicate=adjudicate)
probes = SimpleNamespace()''',[scoring.statistics,probes.analysis,strict.compare,att.evaluate])
    with (pkg/'claim_report.py').open('a',encoding='utf8') as stream:
        stream.write('\nscoring.statistics = statistics\nprobes.analysis = analysis\n')
    shutil.copyfile(Path(__file__).with_name('portable_claims33.py'),folder/'claims.py')


def extend(folder):
    rows,panel,claims=run.verify(ROOT)
    earlier_rows,earlier_panel,cards=run.base.verify(earlier.ROOT)
    require(rows==earlier_rows and panel==earlier_panel,'Panel mismatch')
    checks=run.assemble(rows,cards,ROOT)
    require(checks==(claims,read(ROOT/'audit_summary.json')),'Unverified claims')
    require(read(ROOT/'control.json')==scoring.reference(),'Changed reference')
    data=probes.verify(ROOT)
    probes.prepare('freeze')
    modules(folder)
    save_criteria(folder,claims,read(ROOT/'freeze.json'))
    history=folder/'history'
    history.mkdir()
    export_jobs(history,ROOT,(rows,panel,claims),'main')
    export_jobs(history,ROOT/'probes',data,'probes')
    export_attribution(history)
    save(history/'stress.json',{s:read(ROOT/'probes'/(s+'.json')) for s in ('panel','references','design')})
    (folder/'README.md').rename(folder/'prior.md')
    shutil.copyfile(EXP/'README.md',folder/'README.md')


def standalone():
    """A physically separate scorer with no published checker submissions or judge outcomes."""
    rows,_,claims=run.verify(ROOT)
    plan=read(ROOT/'freeze.json')
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder=Path(tmp)
        earlier.extract(folder)
        modules(folder)
        save(folder/'bench.json',dict(labels=rows))
        save_criteria(folder,claims,plan)
        save(folder/'checker_inputs.json',[earlier.gold.base.ann.ref.public(r) for r in rows])
        shutil.copyfile(earlier.ROOT/'runtime.json',folder/'runtime.json')
        shutil.copyfile(EXP/'README.md',folder/'README.md')
        save(folder/'manifest.json',{p.relative_to(folder).as_posix():sha(p)
                                     for p in sorted(folder.rglob('*')) if p.is_file()})
        earlier.archive(folder,LOCAL)
    print(sha(LOCAL),LOCAL)


def build():
    earlier.build(ARCHIVE,extend)
    standalone()
    immutable=earlier.gold.base.immutable
    immutable(EXP/'rubric.json',dict(parent=run.PARENT,claims=read(ROOT/'claims.json'),
              audit=read(ROOT/'audit_summary.json'),main_sha256=sha(ROOT/'freeze.json'),
              probe_sha256=sha(ROOT/'probes/freeze.json')),True)
    immutable(EXP/'summary.json',read(ROOT/'score/summary.json'),True)
    immutable(EXP/'stress.json',read(ROOT/'probes/score/summary.json'),True)
    immutable(EXP/'consensus.json',dict(main=read(ROOT/'consensus/summary.json'),
              probes=read(ROOT/'probes/consensus/summary.json')),True)
    immutable(EXP/'attribution.json',dict(questions=read(att.ROOT/'questions.json'),
              comparison=read(att.ROOT/'summary.json')),True)


if __name__=='__main__':
    build()
