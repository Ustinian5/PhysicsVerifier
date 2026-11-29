"""Evaluate all 99 blind RAG checks as soon as the 1,952 common first reviews are released."""
import argparse
from pathlib import Path
import tempfile
from unittest.mock import patch

import httpx

from scripts import reference_rag_replay as replay
from scripts import release_label_only_results as amended
from scripts import run_reference_guided_verifier as workflow
from scripts import run_step_line_judge as judge
from scripts.score_step_exam_reference import paired_f1

vr, require, write = workflow.vr, workflow.require, workflow.final.immutable
BASE, WORK = workflow.ORIGINAL, workflow.WORK
HISTORY = BASE/'step_formal'
EARLY = BASE/'step_full_reference_rag'
REGRESSION = BASE/'step_rag_replay_validation'
ARM = replay.ARM
MODULES = (Path(__file__), Path(replay.__file__), Path(amended.__file__),
           workflow.scope.PROJECT/'scripts/score_step_exam_reference.py')


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(workflow.node.host.HOT/'models/gpt-oss-120b', local_files_only=True)


def hipho_holdout(approved):
    audit_path = Path(approved['hipho_audit'])
    questions = (workflow.scope.PROJECT/'data/heldout/hipho_frozen.jsonl').resolve(strict=True)
    audit = vr.read(audit_path)
    require(vr.sha(audit_path) == approved['evidence'][str(audit_path)] == workflow.scope.HIPHO_AUDIT_SHA and
            vr.sha(questions) == approved['evidence'][str(questions)] == audit['benchmark_sha256'] == workflow.scope.HIPHO_SHA
            and len(audit['question_references']) == 128, 'External holdout or its source audit changed')
    return audit


def release_cases(library, plan):
    cfg = plan['configuration']
    source = WORK/'construction'
    build = workflow.extract.verify(source)
    delivery = vr.read(source/'reference_delivery.json')
    require(workflow.materials.verify(library, full=True) == plan and Path(cfg['root']) == WORK and
            cfg['reference_profile'] == delivery['profile'] == workflow.extract.REFERENCE_PROFILE and
            delivery['inputs_sha256'] == build['configuration']['inputs_sha256'] and
            delivery['configuration_sha256'] == build['configuration_sha256'] and delivery['reviewed'] == 1952 and
            vr.read(source/'execution_status.json')['state'] == 'extraction_complete', 'Incomplete first reviews')
    approved = vr.read(source/'build_scope.json')
    allowed = set(approved['registered']).difference(*approved['excluded'].values())
    rows = vr.read(source/'inputs.json')
    unavailable = {r['id'] for r in vr.read(source/'generation_failures.json')}
    require(len(rows) == 1952 and {r['id'] for r in rows} == allowed-unavailable, 'Incorrect source scope')
    cases = vr.read(library/'cases.json')
    expected = []
    en = workflow.materials.en
    for row in rows:
        sid = row['id']
        original = vr.read(source/'experiences'/(sid+'.json'))
        require(original['id'] == sid, 'Mismatched first review')
        if original['value'] is None:
            continue
        audit = original['value']['semantic_audit']
        if audit['status'] == 'error_found':
            expected.append(dict(id='case_'+sid, kind='case', title=' '.join(row['question'].split())[:160],
                                 text=en.case_text(row['question'], row['prediction'], audit), source_ids=[sid]))
    require(cases == expected and len(cases) == delivery['counts']['error_found'] > 0 and
            vr.sha(library/'cases.json') == cfg['frozen_files']['cases.json'], 'RAG differs from common first reviews')
    hipho_path = Path(approved['hipho_audit'])
    hipho = hipho_holdout(approved)
    require(vr.read(library/'heldout_questions.json') == approved['heldout'], 'Holdout inputs changed')
    isolation = workflow.materials.isolation.Audit
    internal = isolation(approved['heldout'])
    external = isolation(hipho['question_references'])
    generic_pairs = {(d['source_id'], hid) for d in hipho['candidate_review']['decisions']
                     if d['cohort'] == 'current_build_2000' and
                     d['decision'] == 'no_same_question_evidence_generic_lexical_match' for hid in d['heldout_ids']}
    hits = []
    for doc in cases:
        sid, = doc['source_ids']
        record = dict(id=doc['id'], question='', context='', answer='', prediction=doc['title']+'\n'+doc['text'])
        own, ext = internal.matches(record), external.matches(record)
        fresh = external.matches(dict(record, prediction=en.review_text(doc['text'])))
        pending = [h for h in ext if (sid,h['heldout_id']) not in generic_pairs] + fresh
        if own or ext or fresh:
            hits.append(dict(id=doc['id'], internal=own, external=ext, unreviewed_external=pending))
    screen = library/'rag_isolation.json'
    write(screen, dict(matches=hits, heldout_questions_sha256=vr.sha(library/'heldout_questions.json'),
                       hipho_audit_sha256=vr.sha(hipho_path)))
    require(not any(h['internal'] or h['unreviewed_external'] for h in hits), 'Unresolved derived RAG overlap')
    receipt = library/'rag_source_acceptance.json'
    write(receipt, dict(passed=True, source_questions=len(rows), cases=len(cases), cases_sha256=vr.sha(library/'cases.json'),
                        common_first_reviews_sha256=vr.sha(source/'semantic_experience.json'),
                        delivery_sha256=vr.sha(source/'reference_delivery.json'), isolation_sha256=vr.sha(screen),
                        library_plan_sha256=vr.sha(library/'plan.json'), pending_overlaps=0))
    return receipt


def matched_roots(items):
    return {(r['id'], m['root_id']) for r in items for m in r['matches']}


def publish(out):
    previous = amended.replay_step(HISTORY, include_details=True)
    old_details = previous.pop('details')
    require(previous == vr.read(HISTORY/'label_only_release.json')['step'], 'Historical release changed')
    current = amended.replay_step(out, include_details=True)
    details = current.pop('details')
    require(details['pure'] == old_details['pure'] and current['coverage'] == previous['coverage'] and
            current['coverage']['evaluated_active_roots'] == 163, 'Pure control or benchmark changed')
    comparisons = {}
    roots = matched_roots(details[ARM])
    for arm in (ARM, 'pure'):
        before = matched_roots(old_details[arm])
        delta = paired_f1(old_details[arm], details[ARM])
        comparisons[arm] = dict(delta, newly_matched_roots=len(roots-before), lost_roots=len(before-roots))
    report = dict(source_plan_sha256=vr.sha(out/'plan.json'), comparisons=comparisons,
                  label_only_rag=previous['scores'][ARM], pure=previous['scores']['pure'],
                  full_reference=current, previous_release_sha256=vr.sha(HISTORY/'label_only_release.json'),
                  interpretation='Combined change to construction reference fields and the first-review system prompt.')
    write(out/'paired_comparison.json', report)
    return report


def regression():
    workflow.node.node()
    hipho_holdout(vr.read(WORK/'construction/build_scope.json'))
    REGRESSION.mkdir(parents=True, exist_ok=True)
    with workflow.final.base.r.run_lock(REGRESSION/'active.lock'):
        bank = BASE/'formal/libraries'
        receipt = bank/'construction_acceptance.json'
        cases = bank/'materials/cases.json'
        require(vr.read(receipt)['passed'] and vr.sha(cases) == vr.read(receipt)['files']['materials/cases.json'],
                'Different historical RAG release')
        plan = replay.bind_arm(REGRESSION, HISTORY, cases, receipt)
        records = replay.run_checks(REGRESSION, plan, tokenizer(), None, HISTORY, strict=True)
        workflow.release.frozen_pure(BASE/'step_judge_lines')
        judge.comparison(REGRESSION, plan)
        report = publish(REGRESSION)
        require(records['changed_check_turns'] == 0 and report['comparisons'][ARM]['delta_f1_pp'] == 0 and
                report['full_reference']['scores'][ARM] == report['label_only_rag'], 'Old RAG did not replay')
        value = dict(controls=6, formal=99, raw_check_turns=records['check_turns'], new_model_calls=0,
                     passed=True, result_sha256=vr.sha(REGRESSION/'paired_comparison.json'))
        write(REGRESSION/'acceptance.json', value)
        validation = dict(acceptance_sha256=vr.sha(REGRESSION/'acceptance.json'), code={p.name:vr.sha(p) for p in MODULES})
        if not (REGRESSION/'code_validation.json').is_file():
            # Exercise formal adoption from the early evidence, including a fresh plan
            # signature. Only the original benchmark and shared judge records persist.
            with tempfile.TemporaryDirectory(dir=BASE, prefix='.rag_adoption_') as tmp:
                dest = Path(tmp)
                paired_plan = replay.bind_arm(dest, HISTORY, cases, REGRESSION/'acceptance.json')
                require(plan['configuration_sha256'] != paired_plan['configuration_sha256'], 'No plan rebind tested')
                adopted = replay.run_checks(dest, paired_plan, tokenizer(), None, REGRESSION, strict=True)
                judge.comparison(dest, paired_plan)
                second = amended.replay_step(dest)
                require(adopted['reused_raw'] == value['raw_check_turns'] and not adopted['changed_check_turns']
                        and second['scores'] == report['full_reference']['scores'] and
                        second['revised'] == report['full_reference']['revised'], 'Adoption differs on the formal plan')
        write(REGRESSION/'code_validation.json', validation)
        print(value, flush=True)


def bind_schedule():
    historical = vr.read(REGRESSION/'acceptance.json')
    require(historical['passed'] and historical['new_model_calls'] == 0 and historical['formal'] == 99 and
            historical['result_sha256'] == vr.sha(REGRESSION/'paired_comparison.json'), 'Missing prior offline replay')
    code = {p.name:vr.sha(p) for p in MODULES}
    require(vr.read(REGRESSION/'code_validation.json') == dict(acceptance_sha256=vr.sha(REGRESSION/'acceptance.json'),
            code=code), 'Different implementation from the validated offline replay')
    cfg = dict(construction_plan_sha256=vr.sha(WORK/'construction/plan.json'), review_count=1952,
               controls=6, step_questions=99, step_roots=163, benchmark_plan_sha256=replay.paired.STEP_PLAN,
               regression_sha256=vr.sha(REGRESSION/'acceptance.json'), source_scope_sha256=workflow.scope.SCOPE_SHA,
               code=code, order=['first_reviews','case_rag','three_banks','remaining_arms'])
    write(WORK/'rag_priority_schedule.json', cfg)
    return cfg


def early_rag(library, plan, inference):
    workflow.connect_stop(EARLY, WORK)
    with workflow.final.base.r.run_lock(EARLY/'active.lock'):
        workflow.stage('verifying_rag_sources')
        receipt = release_cases(library, plan)
        cp = replay.bind_arm(EARLY, HISTORY, library/'cases.json', receipt)
        workflow.release.frozen_pure(BASE/'step_judge_lines')
        if not (EARLY/'step_judge_first_pass/first_pass.json').exists():
            workflow.stage('early_rag_step_checks', controls=6, formal=99)
            with inference(EARLY, cp['configuration']['fixed_harmony_date'], cp['configuration_sha256']), \
                    httpx.Client(trust_env=False) as client:
                tok = tokenizer()
                replay.run_checks(EARLY, cp, tok, client, HISTORY, strict=False)
                workflow.stage('early_rag_step_judgments')
                judge.comparison(EARLY, cp, tokenizer=tok, client=client)
        publish(EARLY)


def adopt_rag(out, previous, plan):
    replay.PREFIXES(out, previous, plan)
    require(out == BASE/'step_full_reference' and previous == HISTORY, 'Wrong formal target')
    early = vr.read(EARLY/'plan.json')['configuration']
    current = plan['configuration']
    library = Path(current['parent'])
    bank = vr.read(library/'construction_acceptance.json')
    require(bank['passed'] and all(current[k] == early[k] for k in replay.CONDITIONS) and
            bank['files']['materials/cases.json'] == early['cases_sha256'] == vr.sha(out/'cases.json') and
            early['inputs_sha256'] == vr.sha(out/'inputs.json'), 'Formally released RAG or test differs')
    with workflow.final.base.r.run_lock(out/'active.lock'):
        checks = replay.run_checks(out, plan, tokenizer(), None, EARLY, strict=True)
    # Every diagnosis is already joined by the first judge's complete blind input.
    pub = vr.read(EARLY/'step_judge_first_pass/publication.json')
    for b in pub['bindings']:
        for key in b['keys']:
            require((BASE/'step_judge_lines/judgments'/key/'result.json').is_file(), 'Missing first judgment')
    write(out/'early_rag_reuse.json', dict(controls=6, formal=99, new_model_calls=0,
        check_turns=checks['reused_raw'], early_comparison_sha256=vr.sha(EARLY/'paired_comparison.json'),
        judgment_publication_sha256=vr.sha(EARLY/'step_judge_first_pass/publication.json')))


def publish_formal(out, first):
    """Apply the published empty-root ruling equally to all arms; keep the raw first pass."""
    frozen = out/'step_judge_first_pass'
    require(out == BASE/'step_full_reference' and first == vr.read(frozen/'first_pass.json') and
            set(first['first_pass']) == set(judge.judge.ARMS), 'Different four-arm publication')
    corrected = amended.replay_step(out)
    early = vr.read(EARLY/'paired_comparison.json')['full_reference']
    require(all(corrected[key][arm] == early[key][arm] for key in ('scores','revised','original_first_pass')
                for arm in ('pure',ARM)), 'Different RAG or pure result after formal adoption')
    def bindings(path):
        return {(b['id'],b['arm']):b['keys'] for b in vr.read(path)['bindings'] if b['arm'] in ('pure', ARM)}
    require(bindings(frozen/'publication.json') == bindings(EARLY/'step_judge_first_pass/publication.json'),
            'RAG judgment did not use the same recorded decisions')
    policy = workflow.release.assess(dict(first, first_pass=corrected['revised'], provisional_scores=corrected['scores']))
    result = dict(policy, first_pass_sha256=vr.sha(frozen/'first_pass.json'), details_sha256=corrected['details_sha256'],
                  publication_sha256=first['publication_sha256'], raw_first_pass=first['first_pass'],
                  empty_root_changes=corrected['changes'])
    write(out/'judge_acceptance.json', result)
    if result['formal_metrics_released']:
        write(out/'metrics.json', result)
    return result


def run():
    workflow.node.node()
    bind_schedule()
    organize = workflow.material_pool.build

    def prioritize(library, plan, gpus, inference):
        early_rag(library, plan, inference)
        workflow.stage('organizing_libraries', early_rag=str(EARLY/'paired_comparison.json'))
        return organize(library, plan, gpus, inference)

    with patch.object(workflow.material_pool, 'build', prioritize), \
            patch.object(workflow.paired, 'step_prefixes', adopt_rag), \
            patch.object(workflow.release, 'publish', publish_formal):
        return workflow.run()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('regression', 'bind', 'run'))
    action = parser.parse_args().action
    if action == 'regression':
        regression()
    elif action == 'bind':
        bind_schedule()
    else:
        raise SystemExit(run())
