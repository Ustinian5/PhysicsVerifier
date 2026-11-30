"""Test who made a historical mistake before publishing a physics check on node14."""
import argparse
import multiprocessing
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import httpx
from rule_framework.construction_quality import TEXT, fields
from scripts import review_scoped_publication as review
from scripts.construction_quality_report import freeze, read, sha

build, pilot = review.build, review.pilot
SUBJECT = fields(dict(request=TEXT, student_claim=TEXT, derivation=TEXT,
                      status={'enum':['error_stands','correct_or_corrected','insufficient_information']}))
TEST = fields(dict(owner={'enum':['student','reference_or_commentator','neither','uncertain']},
                   same_error={'type':'boolean'},
                   check={'enum':['discriminates','also_rejects_correct','misses_error','physically_incorrect','uncertain']},
                   evidence=TEXT))
SUBJECT_PROMPT = """Read this public physics problem and the student's solution independently. Identify the quantity or argument the question actually asks for and the student's eventual answer concerning the indicated lines. Trace corrections and changes of notation through the last relevant line. Derive the decisive relation in your own way. Can an uncorrected physics mistake in the indicated passage be demonstrated from this public problem? Equivalent methods, cancellations and changes of convention are allowed. If essential information is absent, say so.

Return an English JSON object with request, student_claim, derivation and status (error_stands, correct_or_corrected or insufficient_information)."""
TEST_PROMPT = """A historical checker made an allegation. Identify who actually made the disputed operation. Read the literal task, the entire student's solution, the separate reference and the independent analysis. A discrepancy with the reference can be an error by the reference or its interpreter. A mistaken intermediate attempt explicitly corrected by the student supplies no ongoing error. State exactly what the student asserted and the physical consequence. If a different error exists, keep it separate from the one specified.

Now try to break the proposed reference entry. Construct a physically correct solution satisfying its stated prerequisites, using a different notation, observable, boundary, or route. Apply every claimed equality and alternative in the entry, including any inverse transformation. Then try the original incorrect operation. Does the entry distinguish them? An answer expressed in terms of local values or implicitly can meet a physical condition without writing any specified term. An accepted alternative must actually be equivalent throughout the stated domain.

Return an English JSON object. owner identifies whose physics is wrong in the allegation (student, reference_or_commentator, neither or uncertain). same_error is true only when the same unretracted student error is independently demonstrated. check is discriminates, also_rejects_correct, misses_error, physically_incorrect or uncertain. evidence identifies the historical operation and the decisive trial on the entry."""


def validate(schema, value):
    if not isinstance(value,dict) or set(value)!=set(schema['properties']):
        raise ValueError('Incomplete attribution')
    for key,spec in schema['properties'].items():
        v=value[key]
        if (('enum' in spec and v not in spec['enum']) or
                (spec.get('type')=='string' and (not isinstance(v,str) or not v.strip())) or
                (spec.get('type')=='boolean' and type(v) is not bool)):
            raise ValueError('Invalid '+key)


def admits(subject, test):
    return bool(subject and test and subject['status']=='error_stands' and test['owner']=='student'
                and test['same_error'] and test['check']=='discriminates')


def prepare(stage):
    base=build.ROOT/stage
    prior=base/'publication_review'
    summary=read(prior/'summary.json')
    if summary['plan_sha256']!=sha(prior/'plan.json'):
        raise ValueError('Publication review is unbound')
    jobs={}
    for name,digest in summary['results'].items():
        path=prior/name/'review.json'
        if sha(path)!=digest:
            raise ValueError('Publication review changed')
        if read(path)['card'] is not None:
            jobs[name]=digest
    plan=dict(prior_sha256=sha(prior/'summary.json'), criterion_sha256=sha(build.ROOT/'audit/attribution_criterion.json'),
              jobs=jobs,subject_prompt=SUBJECT_PROMPT,test_prompt=TEST_PROMPT,subject_schema=SUBJECT,
              test_schema=TEST,model=pilot.MODEL,date=pilot.DATE,max_tokens=8192,runner_sha256=sha(Path(__file__)))
    freeze(base/'attribution/plan.json',plan)
    return plan


def worker(stage,gpu,names):
    if not names:
        return
    base=build.ROOT/stage
    out=base/'attribution'
    plan=read(out/'plan.json')
    sources=build.corpus()
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(pilot.node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
    service=out/'services'/str(gpu)
    service.mkdir(parents=True,exist_ok=True)
    with build.replica_service(service,gpu,18330+gpu,out/'STOP',sha(out/'plan.json'),pilot.DATE) as url, httpx.Client(trust_env=False) as client:
        def assess(name):
            prior=base/'publication_review'/name/'review.json'
            if sha(prior)!=plan['jobs'][name]:
                raise ValueError('Candidate changed')
            original=read(base/name/'result.json')
            proposed=review.verified(prior.parent,next(iter(original['decisions'].values()))['card'])
            row=sources[proposed['source']]
            first=read(build.SOURCE/'experiences'/(row['id']+'.json'))['value']
            cause=next(v for v in first['semantic_audit']['key_errors'] if v['id']==proposed['cause'])
            data=dict(problem=row['question'],public_context=row['context'],
                      student_lines=list(enumerate(row['prediction'].splitlines(),1)),
                      passage=[cause['line_start'],cause['line_end']])
            dest=out/name
            calls={}
            def call(role,payload):
                schema=plan[role+'_schema']
                body=pilot.make_body(plan[role+'_prompt'],payload,schema,plan['max_tokens'])
                key=pilot.vr.digest(body)
                pilot.one(dest/role,(key,body),client,url,tok,partial(validate,schema),out/'STOP')
                path=dest/role/'items'/key/'result.json'
                calls[role]=dict(key=key,sha256=sha(path))
                return read(path).get('output')
            subject=call('subject',data)
            test=None
            if subject and subject['status']=='error_stands':
                test=call('test',dict(data,independent_analysis=subject,allegation=cause['message'],
                        historical_reference=pilot.extraction.reference_fields(row['official_reference']),
                        proposed_entry=proposed['card']))
            freeze(dest/'assessment.json',dict(prior_sha256=plan['jobs'][name],subject=subject,test=test,
                                               admitted=admits(subject,test),calls=calls))
        with ThreadPoolExecutor(max_workers=4) as pool:
            for _ in pool.map(assess,names):
                pass


def verified(path, prior):
    data=read(path/'assessment.json')
    if data['prior_sha256']!=sha(prior):
        raise ValueError('Attribution belongs to another entry')
    for role,receipt in data['calls'].items():
        d=path/role/'items'/receipt['key']
        record=read(d/'result.json')
        if (sha(d/'result.json')!=receipt['sha256'] or sha(d/'raw.json')!=record['raw_sha256']
                or sha(d/'request.json')!=record['request_sha256'] or record.get('output')!=data[role]
                or pilot.vr.digest(read(d/'request.json'))!=receipt['key']):
            raise ValueError('Attribution request or response changed')
    if (set(data['calls'])!=({'subject','test'} if data['subject'] and data['subject']['status']=='error_stands' else {'subject'})
            or data['admitted']!=admits(data['subject'],data['test'])):
        raise ValueError('Attribution decision differs from its model output')
    return data['admitted']


def run(stage,gpus):
    pilot.node.node()
    out=build.ROOT/stage/'attribution'
    with pilot.final.base.r.run_lock(out/'active.lock'):
        plan=prepare(stage)
        if (out/'summary.json').exists():
            return
        pilot.final.base.runtime.wait_detached(out,sha(out/'plan.json'))
        pending=[k for k in sorted(plan['jobs']) if not (out/k/'assessment.json').is_file()]
        if pending:
            with multiprocessing.get_context('spawn').Pool(len(gpus)) as pool:
                pool.starmap(worker,[(stage,gpu,pending[i::len(gpus)]) for i,gpu in enumerate(gpus)])
        freeze(out/'summary.json',dict(plan_sha256=sha(out/'plan.json'),
               results={k:sha(out/k/'assessment.json') for k in plan['jobs']}))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('prepare','run','confirm'))
    parser.add_argument('stage',choices=('library','full'))
    parser.add_argument('--gpus',type=int,nargs='+',choices=(4,5,6,7),default=[5,6,7])
    args=parser.parse_args()
    if len(set(args.gpus))!=len(args.gpus):
        parser.error('Repeated GPU')
    if args.action=='prepare': prepare(args.stage)
    elif args.action=='run': run(args.stage,args.gpus)
    else:
        folder=build.ROOT/args.stage/'attribution'
        pilot.node.confirm(folder,sha(folder/'plan.json'))
