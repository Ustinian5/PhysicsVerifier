"""Paired ablation of the demand for a second equivalent formula in historical physics cards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import httpx
from scripts import build_measured_scoped_libraries as measured
from scripts.construction_quality_report import freeze, read, sha

build,pilot=measured.build,measured.pilot
SOURCE=build.ROOT/'measured_confirmation'
OUT=build.ROOT/'writer_ablation'
OLD='Include an equivalent form valid on the stated domain.'
NEW=('Use the equivalence field to acknowledge in plain English that equivalent solutions are acceptable. '
     'Do not derive a second formula or add further equalities in that field.')


def changed_request(original):
    prompt=original['messages'][0]['content']
    if prompt!=build.scope.BOUNDED_RELATION_PROMPT or prompt.count(OLD)!=1:
        raise ValueError('Different original relation writer')
    revised=deepcopy(original)
    revised['messages'][0]['content']=prompt.replace(OLD,NEW)
    return revised


def prepare():
    parent=read(SOURCE/'plan.json')
    jobs={}
    for key in parent['roots']:
        p=SOURCE/'items'/key/'result.json'
        v=read(p); decision=v['decisions'][parent['variants'][0]]
        if decision and decision['decision']=='transfer':
            token=v['calls']['relation'];cache=build.ROOT/'cache/items'/token
            original=read(cache/'request.json')
            source=read(cache/'result.json')
            if (source['raw_sha256']!=sha(cache/'raw.json') or source['request_sha256']!=sha(cache/'request.json')
                    or pilot.vr.digest(original)!=token or decision['card']!=build.scope.relation_card(source['output']['entry'])):
                raise ValueError('Original writer is not bound to the audited card')
            jobs[key]=dict(source=token,request=pilot.vr.digest(changed_request(original)))
    spec=dict(jobs=jobs,study=sha(SOURCE/'plan.json'),content_audit=sha(build.ROOT/'audit/confirmation_card_review.json'),
              original=OLD,replacement=NEW,selection='All initial candidates; historical findings and admission decisions frozen.',
              criterion='Review every changed entry for errors actually removed, newly introduced errors and historically valid errors still tested. An unchanged, unsupported historical allegation stays unsupported. No further formal tests are authorized by this ablation.',
              model=pilot.MODEL,date=pilot.DATE,runner=sha(Path(__file__)))
    freeze(OUT/'plan.json',spec)
    return spec


def run():
    pilot.node.node()
    with pilot.final.base.r.run_lock(OUT/'active.lock'):
        spec=prepare()
        if (OUT/'summary.json').exists():return
        sig=sha(OUT/'plan.json')
        pilot.final.base.runtime.wait_detached(OUT,sig)
        pending=[k for k in spec['jobs'] if not (OUT/'items'/k/'card.json').exists()]
        if pending:
            from transformers import AutoTokenizer
            tok=AutoTokenizer.from_pretrained(pilot.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
            srv=OUT/'service_run';srv.mkdir(exist_ok=True)
            with build.replica_service(srv,4,18334,OUT/'STOP',sig,pilot.DATE) as url,httpx.Client(trust_env=False) as client:
                def compare(key):
                    job=spec['jobs'][key]
                    original=read(build.ROOT/'cache/items'/job['source']/'request.json')
                    body=changed_request(original);token=pilot.vr.digest(body)
                    if token!=job['request']:raise ValueError('Paired request changed')
                    dest=OUT/'items'/key
                    pilot.one(dest,(token,body),client,url,tok,build.scope.validate_relation,OUT/'STOP')
                    f=dest/'items'/token/'result.json';v=read(f).get('output')
                    card=build.scope.relation_card(v['entry']) if v and v['entry'] else None
                    freeze(dest/'card.json',dict(source=job['source'],revised=token,
                           response_sha256=sha(f),status='content_failure' if v is None else 'emitted' if card else 'local_only',card=card))
                with ThreadPoolExecutor(max_workers=3) as pool:
                    for _ in pool.map(compare,pending):pass
        freeze(OUT/'summary.json',dict(plan_sha256=sig,files={k:sha(OUT/'items'/k/'card.json') for k in spec['jobs']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('action',choices=('prepare','run','confirm'))
    a=parser.parse_args().action
    if a=='prepare':prepare()
    elif a=='confirm':pilot.node.confirm(OUT,sha(OUT/'plan.json'))
    else:run()
