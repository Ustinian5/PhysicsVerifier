"""Freeze source-only authoring requests separately from all target data."""
import argparse
import json
from dotenv import dotenv_values
from scripts import author_skill_supplements as author
from scripts.skill_independent import D,NAME,read,write,sha,digest,require,rep
from scripts.timed_retrieval_runtime import detached

SOURCES=(39,196,199,203,218,221,239,254,323,358,432,462,607,689,707,914,915)
LIB='independent-history1'
REFERENCE_SOURCES=(0,44,112,295,604,814,908,1277,1421,1496)


def prepare(results,reference=False):
    base=results/'english_blind_verifier'
    full=base/'full_reference_units'
    area=base/rep.study.AREA
    records=read(full/'construction/inputs.json')
    require(digest(records)==read(full/'reference_inputs.json')['full_inputs_sha256']
            =='0ee9c735b8eaacae356da3b75f484d83b295a29a1fff763000dd4852787bcfa4','Source corpus drift')
    rows={x['id']:x for x in records}
    cases=read(full/'libraries/cases.json')
    allowed={x['id'] for x in read(base/'build_scope_audit.json')['source_rows'] if x['disposition']=='full_question'}
    excluded=read(base/'gold_principle_trial/source_isolation_exclusions.json')
    screen=rep.base.FamilyScreen(read(area/NAME/'annotation_inputs.json')+
                                 read(results/'hipho_overlap_audit.json')['question_references']+
                                 read(results/'aligned_old99/evaluation/inputs.json'))
    out=area/('independent-marking1' if reference else LIB)
    prompt_file=D/('reference_author.txt' if reference else 'author.txt')
    jobs={}
    prompt=prompt_file.read_text().strip()
    indices=REFERENCE_SOURCES if reference else SOURCES
    for n in indices:
        if reference:
            sid=records[n]['id']
        else:
            case=cases[n]
            sid,=case['source_ids']
        source=rows[sid]
        require(sid in allowed and sid not in excluded and not screen.matches(
            dict(source,answer=json.dumps(source['official_reference'],ensure_ascii=False))),f'Overlap {n}')
        if reference:
            audit=dict(key_errors=source['official_reference']['marking'],origin='historical marking points')
            require(audit['key_errors'],'Missing reference criteria')
        else:
            before,raw=case['text'].rsplit('\n\nFirst 120B review\n',1)
            require(before=='Historical problem\n'+source['question']+'\n\nOriginal 30B answer (may contain errors)\n'+source['prediction'],'Unbound review')
            audit=json.loads(raw)
        history=dict(historical_submission={k:source[k] for k in ('question','context','prediction','official_reference')},
                     historical_audit=audit)
        jobs[sid]=author.register_request(out,sid,sid,history,None,prompt)
    require(len(jobs)==len(indices),'Repeated source')
    stamp=dict(model=author.MODEL,jobs=jobs,source_cases=sha(full/'libraries/cases.json'),prompt=sha(prompt_file))
    write(out/'freeze.json',stamp)
    write(D/('marking.json' if reference else 'history.json'),stamp)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('action',choices=('prepare','run','confirm'))
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--reference',action='store_true')
    args=parser.parse_args()
    if args.action=='prepare':
        prepare(rep.base.cohort.PROJECT/'results/qwen30b_step_verifier',args.reference)
        return
    node=author.node
    node.check_host()
    out=node.RUNS/'skill_transfer_inputs'/'english_blind_verifier'/rep.study.AREA/('independent-marking1' if args.reference else LIB)
    stamp=read(out/'freeze.json')
    require(stamp==read(D/('marking.json' if args.reference else 'history.json')) and stamp['prompt']==sha(D/('reference_author.txt' if args.reference else 'author.txt')),'Changed historical jobs')
    def run(folder):
        cfg=dotenv_values(rep.base.cohort.PROJECT/'.env',interpolate=False)
        require(cfg['OPENAI_BASE_URL'].rstrip('/')==author.URL,'Changed endpoint')
        for sid,spec in stamp['jobs'].items():
            author.request(out,sid,spec,{'BACKUP':cfg['BACKUP']},quota_retries=5)
        write(out/'complete.json',{sid:sha(out/'cards'/f'{sid}.json') for sid in stamp['jobs']})
    detached(out,args.attempt,sha(out/'freeze.json'),run,args.action=='confirm',check_host=node.check_host)


if __name__=='__main__':
    main()
