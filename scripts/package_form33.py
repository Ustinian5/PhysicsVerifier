"""Reconstruct the isolated runs and export independent scoring and replay tools."""
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from scripts import form33_report as report, package_claims33 as evidence, calibrate_form33 as cal
from rule_framework.verified_resume import read, sha, digest

pack,study=evidence.earlier,report.study
src,policy=study.src,study.policy
save,require=pack.save,src.require
ROOT=src.ROOT
EXP=Path('experiments/form33')
MINI=ROOT/'fixed33-form-local.zip'
FULL=ROOT/'fixed33-form-replay.zip'
RIDGE=cal.RIDGE


def logistic(x,y):
    """Refit independently with explicit contractions, avoiding backend-specific matmul warnings."""
    import numpy as np
    x=np.asarray(x,dtype=np.float64)
    y=np.asarray(y,dtype=np.float64)
    require(0<y.sum()<len(y),'Need both classes')
    w=np.zeros(x.shape[1])
    ridge=np.full(len(w),RIDGE)
    ridge[0]=0.
    for _ in range(50):
        p=1/(1+np.exp(-np.clip(np.einsum('ij,j->i',x,w),-40,40)))
        residual=np.einsum('ij,i->j',x,p-y)+ridge*w
        require(np.all(np.isfinite(residual)),'Non-finite fit')
        if np.max(np.abs(residual))<1.e-12:
            return w.tolist()
        h=np.einsum('ij,ik,i->jk',x,x,p*(1-p))+np.diag(ridge)
        w-=np.linalg.solve(h,residual)
    raise ValueError('Calibration did not converge')


def modules(folder):
    pack.extract(folder)
    frozen=folder/'frozen'
    module=pack.module
    module(frozen,'form_source',f'''import re,json
from .utils import require
TAGS={src.TAGS!r}
MARKERS={src.MARKERS!r}''',[src.markup,src.pieces,src.validate_tags,src.annotate])
    module(frozen,'policy_form',f'''from functools import partial
from types import SimpleNamespace
import json
from . import form_source as source, runbook as base, lines
from .utils import digest, require
VIEWS={policy.VIEWS!r}
METHODS={policy.METHODS!r}
REVIEW={policy.REVIEW!r}
CHALLENGE={policy.CHALLENGE!r}''',[policy.policy.project])
    # Keep the scoring functions in the same module as the canonical quote projection.
    import inspect
    with (frozen/'policy_form.py').open('a',encoding='utf8') as stream:
        stream.write('\npolicy=SimpleNamespace(project=project)\n\n')
        for f in (policy.record,policy.items,policy.messages,policy.validate,policy.tasks,policy.combine):
            stream.write(inspect.getsource(f)+'\n')
    module(frozen,'form_stats','''import numpy as np
from . import analysis as stats, runbook as base, policy_form as policy
from .utils import digest, require''',[report.grade,report.compare,report.output_change,report.analysis])
    module(frozen,'calibration',f'''import math, re
from . import policy_form as policy
from .utils import require
FEATURES={cal.FEATURES!r}''',[cal.grams,cal.affinity,cal.features,cal.decision,cal.apply])
    module(frozen,'calibration_fit',f'''import numpy as np
from .utils import require
from .calibration import features
from . import policy_form as policy
FOLDS={cal.FOLDS!r}
RIDGE={cal.RIDGE!r}''',[logistic,cal.fit])
    shutil.copyfile(Path(__file__).with_name('portable_form33.py'),folder/'form.py')


def release(folder,dest):
    save(folder/'manifest.json',{p.relative_to(folder).as_posix():sha(p)
                                for p in sorted(folder.rglob('*')) if p.is_file() and p.name!='manifest.json'})
    if dest==FULL:
        subprocess.run([sys.executable,'-B','form.py','replay','--statistics'],check=True,cwd=folder)
    pack.archive(folder,dest)
    print(dest,sha(dest))


def bare(folder,rows):
    modules(folder)
    save(folder/'bench.json',dict(labels=rows))
    save(folder/'checker_inputs.json',[pack.gold.base.ann.ref.public(r) for r in rows])
    save(folder/'config.json',dict(roles=read(ROOT/'freeze.json')['configs']['roles'],
                                   review=read(ROOT/'review/freeze.json')['model'],
                                   coefficients=read(ROOT/'calibration/coefficients.json')))
    shutil.copyfile(pack.ROOT/'runtime.json',folder/'runtime.json')
    shutil.copyfile(EXP/'README.md',folder/'README.md')


def validate_generation():
    original=src.original()
    data,tasks=src.verify(ROOT)
    require(original==data,'Original U/V wire messages changed')
    cfg=read(ROOT/'freeze.json')['configs']
    tags={}
    probes={}
    raw=read(ROOT/'answers.json')
    for k,m,_,msg,h,fn in tasks:
        job=ROOT/'judgments'/h
        v,_=evidence.check_response(job,msg,fn,cfg['roles' if m=='roles' else 'check'])
        if m=='roles':
            tags[k]=v
            probes[k]=h
        record=read(job/'result.json')
        require(raw[h]==(record['value'] if record['status']=='complete' else src.base.fallback(record['reason'])),
                'First attempt changed')
    _,jobs,model=study.template.verify(ROOT)
    val=read(study.template.ROOT/'answers.json')
    for k,m,_,msg,h,fn in jobs:
        job=study.template.ROOT/'judgments'/h
        evidence.check_response(job,msg,fn,model)
        record=read(job/'result.json')
        require(val[h]==(record['value'] if record['status']=='complete' else src.base.fallback(record['reason'])),
                'Second attempt changed')
    require(study.read_panel(ROOT)['panel']==read(study.template.ROOT/'publish.json')['panel'],'Wrong publication')
    return tags,probes


def build():
    tags,probes=validate_generation()
    report.prepare()
    rows,runs,jobs,cfg=study.verify(ROOT)
    summary=read(ROOT/'score/summary.json')
    require(summary['comparison']==digest(read(ROOT/'comparison.json')) and
            summary['inputs']==digest({k:x[0] for k,x in runs.items()}),'Different studies')
    control=read(ROOT/'reference.json')
    calibration=read(ROOT/'calibration/summary.json')
    require(calibration['study']==cal.plan(ROOT) and calibration['parameters']==digest(
            read(ROOT/'calibration/coefficients.json')),'Changed calibration')
    values={}
    for _,_,_,msg,h,validate in jobs:
        values[h],_=evidence.check_response(ROOT/'review/judgments'/h,msg,validate,cfg)
    plan=read(ROOT/'review/freeze.json')
    require(digest(rows)==plan['labels'] and list(values)==plan['schedule'],'Requests changed')
    with TemporaryDirectory(dir=ROOT) as tmp:
        folder=Path(tmp)
        bare(folder,rows)
        release(folder,MINI)
        save(folder/'history.json',dict(panels={k:x[0] for k,x in runs.items()},plan=plan,
               tag_requests=probes,roles=tags,values=values,rulings=digest(read(ROOT/'review/rulings.json')),
               control=control,report=summary,calibration=calibration))
        release(folder,FULL)
    pack.gold.base.immutable(EXP/'summary.json',summary,True)
    pack.gold.base.immutable(EXP/'calibration.json',dict(**calibration,
        coefficients=read(ROOT/'calibration/coefficients.json')),True)


if __name__=='__main__':
    build()
