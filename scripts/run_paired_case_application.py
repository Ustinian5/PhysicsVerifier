"""Ground the previously verified historical records in eight separate real wrong answers."""
import argparse
import fcntl
import json
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from rule_framework import paired_case_application as method
from scripts import run_skill_application as app


trial = app.trial
read, sha, freeze, require = app.read, app.sha, app.freeze, app.require
SPEC = app.SPEC.with_name('paired_case_application.json')
SOURCE = SPEC.with_name('verified_case_delivery.json')
FILES = (*app.FILES, Path(method.__file__), Path(__file__), SPEC, SOURCE)
COHORT = 'paired_wrong'


def setup(base, cohort):
    require(cohort == COHORT, 'Different cohort')
    spec = read(SPEC)
    archived = base/'expert_rag_small_library'
    routes_path = archived/'verified_delivery/retrieval.json'
    require(sha(SOURCE) == spec['source_spec'] and sha(routes_path) == spec['source_routes'], 'Historical assignments changed')
    archive_plan = archived/'verified_delivery/plan.json'
    require(read(archived/'verified_delivery/verification.json')['plan'] == sha(archive_plan), 'Unverified historical release')
    notes = read(SOURCE)['sources']
    routes = read(routes_path)['routes']
    excluded = set(read(base/'expert_skill_trial/routes.json')) | set(read(base/'grounded_skill_trial/application/confirmation/assignments.json'))
    require(set(routes)-excluded == set(spec['subjects']), 'Eight independent application papers changed')
    source_path = base.parent/'aligned_old99/evaluation/inputs.json'
    require(sha(source_path) == 'ebbbe347e2afe84fa9a8ae148fb1796979461e08363daf8eb5841f7e2926a327', 'Frozen 30B answers differ')
    rows = {r['id']:r for r in read(source_path) if r['id'] in spec['subjects']}
    anchor = trial.anchor_rows(base)
    screen = trial.prior.study.t.audit.FamilyScreen(rows.values())
    reviews_path = archived/'reviews/production.json'
    recorded_inputs = read(archive_plan)['inputs']
    require(any(k.endswith('/expert_rag_small_library/reviews/production.json') and v==sha(reviews_path)
                for k,v in recorded_inputs.items()), 'Historical production provenance changed')
    sources = read(reviews_path)
    hashes, public, assignments = {}, {}, {}
    order = sorted(rows, key=lambda sid:trial.digest(['paired-physics-records-20261204',sid]))
    for i,sid in enumerate(order):
        row = rows[sid]
        require(not trial.prior.source.SENSITIVE.search(str(row)) and all(m['heldout_id']==sid for m in screen.matches(row)), 'Ineligible or repeated paper')
        public[sid] = dict(target={k:row[k] for k in ('question','context','prediction')}, anchor=trial.anchor_record(base,anchor[sid]))
        records = []
        for key in routes[sid]:
            inp = read(archived/'first_requests'/(key+'.json'))
            require(trial.digest(inp) == sources[key]['first_request'], 'Source review input changed')
            source = json.loads(inp['input'][0]['content'])
            note = notes[key]['verification']
            source_entry = dict(id=key, question=source['question'], prediction=note)
            require(not screen.matches(source_entry) and not trial.prior.source.SENSITIVE.search(str(source_entry)), 'Source family or content ineligible')
            records.append(note)
            hashes[key] = trial.digest(note)
        assignments[sid] = dict(source_ids=routes[sid], records=records, topic=spec['subjects'][sid], half=1 if i<4 else 2)
    require(len(public)==8 and sum(len(a['records']) for a in assignments.values())==13, 'Coverage changed')
    folder = base/'grounded_skill_trial'/COHORT
    freeze(folder/'public.json', public)
    freeze(folder/'assignments.json', assignments)
    freeze(folder/'plan.json', dict(code={f.name:sha(f) for f in FILES}, public=sha(folder/'public.json'), assignments=sha(folder/'assignments.json'),
           source_notes=hashes, historical_release=sha(archive_plan), spec=sha(SPEC), judge=trial.line.contract(), phase='confirmation',
           natural_ids=sorted(rows), require_extra_hits=True, pure_config=sha(base/'step_pure/plan.json'), port=spec['port']))
    return folder


def inspect_case(job, *, folder, config):
    sid, arm, record, assignment = job
    row, anchor = record['target'], record['anchor']
    ctx = SimpleNamespace(tokenizer=trial.prior.tok,client=trial.prior.client)
    selector = dict(question=row['question'],context=row['context'])
    if arm!='empty':
        selector['subject'] = assignment['topic']
    msg = trial.method.messages(method.PLAN, selector)
    key = trial.digest(msg)
    first = folder/'operations'/key
    locks = folder/'locks'
    locks.mkdir(exist_ok=True)
    with (locks/key).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        self_plan = trial.infer(folder, first, msg, method.plan, config, ctx)
    check = dict(historical_records=assignment['records']) if arm=='skill' else self_plan['value']
    lines = row['prediction'].splitlines()
    index = app.method.evidence_index(lines, [row['question'][-500:]])
    packet = dict(assigned_check=check, evidence_index=index, **trial.method.target(row,anchor))
    path = folder/'checks'/sid/arm
    bound = trial.infer(folder, path/'bind', trial.method.messages(method.BIND,packet), partial(method.binding,lines=lines), config, ctx)
    test = bound['value']
    calculation = app.method.comparison(test)
    packet.update(proposed_test=test,calculated=calculation,later_passages=method.later_passages(lines,test))
    last = trial.infer(folder, path/'decide', trial.method.messages(method.DECIDE,packet), method.decision, config, ctx)
    verdict = last['value'] or {}
    diagnosis = app.method.publish(test,calculation,verdict) if check else None
    paths = (first,path/'bind',path/'decide')
    return sid,arm,dict(failed=not check or any(x['status']!='complete' for x in (bound,last)),
                        binding=test,calculator=calculation,diagnosis=diagnosis,decision=verdict,
                        request_hashes=[sha(p/'request.json') for p in paths],raw_hashes=[sha(p/'raw.json') for p in paths])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('prepare','confirm','run','verify'))
    parser.add_argument('--base',type=Path,default=trial.prior.OUT.parent)
    args = parser.parse_args()
    if args.action=='prepare':
        print(setup(args.base,COHORT))
    elif args.action=='confirm':
        folder = args.base/'grounded_skill_trial'/COHORT
        trial.prior.study.t.p.final.confirm(folder,sha(folder/'plan.json'))
    else:
        trial.run(args.base,COHORT,args.action=='run',prepare_trial=setup,checker=inspect_case,files=FILES,
                  port=read(SPEC)['port'],cards=(6,7,4,5))
