"""Run the frozen reference-guided construction and blind evaluations on node14."""
import argparse
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path
import time
from unittest.mock import patch

import httpx

from scripts import reuse_step_baseline as baseline
from scripts import reference_review_pool as reviews
from scripts import run_aligned_step_evaluation as step
from scripts import run_corrected_extraction as extract
from scripts import run_corrected_pipeline as materials
from scripts import run_final_answer_revision as final
from scripts import serve_frozen_bm25 as node
from scripts import step_judge_release as release
from scripts import reference_material_pool as material_pool
from scripts import verifier_build_scope as scope
from scripts import step_check_format, run_structured_final as structured
from scripts import full_reference_evaluation as paired

vr, require = final.vr, final.require
RESULTS = node.host.HOT / 'results/qwen30b_step_verifier'
ORIGINAL = RESULTS / 'english_blind_verifier'
PRE_UNIT = ORIGINAL / 'full_reference'
WORK = ORIGINAL / 'full_reference_units'
SOURCE_AUDIT = '25d4f13c972335bead31a6bd98ff96865d7827d1b9409269d801ed5339eb957a'
TAXONOMY = 'f434b2a88396bf24e49174eb2f83421d62643be16457fb94c4c3f606bdabee1f'
PRE_UNIT_PLAN = '50f617ef034caee3029b0d93a6fc338aab1cb1ebe960040210eae7d4fdf9a96d'


def configuration(policy, gpus):
    require(gpus and len(gpus) == len(set(gpus)) and set(gpus) <= {4, 5, 6, 7}, 'Invalid review GPU list')
    names = ('scripts/run_reference_guided_verifier.py', 'scripts/verifier_build_scope.py',
             'scripts/run_corrected_extraction.py', 'scripts/run_corrected_pipeline.py',
             'scripts/reference_material_pool.py', 'scripts/reference_review_pool.py',
             'scripts/reuse_step_baseline.py', 'scripts/repair_step_judge_locations.py',
             'scripts/run_aligned_step_evaluation.py', 'scripts/run_step_match_judge.py',
             'scripts/serve_frozen_bm25.py', 'scripts/run_final_answer_revision.py',
             'rule_framework/build_review_prompt.txt', 'rule_framework/review_fields.py', 'rule_framework/bounded_tree.py',
             'scripts/generate_experience_rules.py', 'scripts/build_unified_catalog.py', 'scripts/run_retrieval_comparison.py',
             'scripts/step_check_format.py', 'scripts/run_structured_final.py', 'scripts/full_reference_evaluation.py', 'rule_framework/final_output_format.py',
             'rule_framework/vllm_final_reasoning.py')
    if policy == 'lines_once':
        names += ('rule_framework/step_match_lines.py', 'scripts/run_step_line_judge.py', 'scripts/step_judge_release.py')
    return dict(source_scope_sha256=vr.sha(scope.SCOPE_FILE), source_audit_sha256=vr.sha(ORIGINAL/'build_scope_audit.json'),
                rule_schema=extract.review_fields.SCHEMA, reference_profile=extract.REFERENCE_PROFILE,
                construction_plan_sha256=vr.sha(WORK/'construction/plan.json'),
                input_acceptance_sha256=vr.sha(WORK/'reference_inputs.json'),
                judge_location_policy=policy, judge_release_policy=release.POLICY, pure_first_pass_sha256=release.PURE_FIRST_PASS,
                review_gpus=list(gpus),
                pure_metrics_sha256=baseline.PURE_METRICS, model=final.base.r.EXPECTED_MODEL,
                build_date='2026-11-07', check_date=node.CHECK_DATE, registered_build=2000,
                registered_step=100, formal_step=99, registered_final=474, formal_final=467,
                code={n:vr.sha(scope.PROJECT/n) for n in names})


def bind(policy, scope_sha, gpus):
    node.node()
    require(policy == 'lines_once' and scope_sha == scope.SCOPE_SHA, 'Different approved source register or judge policy')
    cfg = configuration(policy, gpus)
    require(cfg['source_scope_sha256'] == scope_sha, 'Scope manifest changed')
    receipt = dict(configuration=cfg, configuration_sha256=vr.digest(cfg))
    final.immutable(WORK/'workflow.json', receipt)
    return receipt


def verify_plan():
    plan = vr.read(WORK/'workflow.json')
    cfg = plan['configuration']
    require(cfg == configuration(cfg['judge_location_policy'], cfg['review_gpus']) and cfg['judge_location_policy'] in baseline.POLICIES
            and cfg['source_scope_sha256'] == scope.SCOPE_SHA and vr.digest(cfg) == plan['configuration_sha256'],
            'Workflow code, configuration or approved source scope changed')
    return plan


def stage(name, **details):
    vr.atomic(WORK/'workflow_status.json', dict(stage=name, unix=time.time(), **details))
    print(name, flush=True)


def connect_stop(folder, root):
    """Make each stage observe the same stop file, including between model calls."""
    folder.mkdir(parents=True, exist_ok=True)
    local = folder / 'STOP'
    target = root / 'STOP'
    require(not target.exists() and not local.exists(), 'STOP requested')
    if local.is_symlink():
        require(local.resolve() == target.resolve(), 'Different stage stop file')
    else:
        local.symlink_to(target)


def prior_calls():
    """Freeze received responses after the preceding coordinator and its replicas have exited."""
    previous = PRE_UNIT/'construction'
    require(vr.sha(previous/'plan.json') == PRE_UNIT_PLAN and (PRE_UNIT/'STOP').is_file() and
            vr.read(PRE_UNIT/'workflow_exit.json')['configuration_sha256'] ==
            vr.read(PRE_UNIT/'workflow.json')['configuration_sha256'] and
            vr.read(PRE_UNIT/'workflow_status.json')['stage'] == 'stopped', 'Earlier first review is not sealed')
    contract = vr.read(previous/'plan.json')['configuration']
    rows = vr.read(previous/'inputs.json')
    require(vr.digest(rows) == contract['inputs_sha256'] and contract['reference_profile'] == extract.REFERENCE_WITHOUT_UNITS,
            'Different pre-unit first-review population')
    ids = {vr.digest(row['id'])[:24]: row['id'] for row in rows}
    received = {}
    for path in sorted((previous/'raw').glob('*/*/request_*.json')):
        stage = path.parent.parent.name
        require(stage in ('extract_experience','repair_experience'), 'Unexpected prior call type')
        sid = ids[path.parent.name]
        raw = vr.read(path)
        if raw['status'] != 'received':
            require(raw.get('retryable') is True, 'Unresolved prior transport attempt: '+str(path))
            continue
        require(raw['request']['model'] == raw['response']['model'] == contract['model']
                and stage not in received.setdefault(sid, {}), 'Duplicate or different prior model response')
        received[sid][stage] = dict(path=str(path),sha256=vr.sha(path))
    path = WORK/'prior_calls.json'
    final.immutable(path, dict(previous_plan_sha256=PRE_UNIT_PLAN,received=received))
    return path


def prepare_build():
    build = WORK/'construction'
    connect_stop(build, WORK)
    audit_file = ORIGINAL/'build_scope_audit.json'
    taxonomy = ORIGINAL/'construction/taxonomy.json'
    require(vr.sha(audit_file) == SOURCE_AUDIT and vr.sha(taxonomy) == TAXONOMY, 'Different source audit or taxonomy')
    registry = prior_calls()
    if not (build/'plan.json').exists():
        extract.prepare(build, RESULTS/'corrected/collection', results_root=RESULTS, taxonomy_source=taxonomy,
                        replay_registry=registry)
    plan = extract.verify(build)
    cfg = plan['configuration']
    audit = vr.read(audit_file)
    rows = vr.read(build/'inputs.json')
    no_units = [dict(row, official_reference={k:v for k,v in row['official_reference'].items() if k!='unit'}) for row in rows]
    before = vr.read(PRE_UNIT/'construction/plan.json')['configuration']
    require(vr.digest(no_units) == before['inputs_sha256'] and cfg['prior_review_calls']['sha256'] == vr.sha(registry)
            and all(cfg[k] == before[k] for k in ('model','model_files','max_tokens','reasoning_effort','fixed_date',
                    'rule_schema','audit_system_prompt','pilot_size','structural_repair_rounds','taxonomy_source')),
            'Earlier prompts, population, sampler or input fields changed outside the source unit amendment')
    original_inputs = [dict(row, official_reference={k:row['official_reference'][k] for k in ('label','original_location')})
                       for row in rows]
    require(cfg.get('reference_profile') == extract.REFERENCE_PROFILE and 'archived_review_plan' not in cfg and
            cfg['taxonomy_source'] == dict(path=str(taxonomy),sha256=TAXONOMY) and
            cfg['source_plan_sha256'] == 'bf8d9d5d024c201e12cebff2ac209200488db1e494b6fef53b466d3586c392c6' and
            len(rows) == audit['reviewable'] == 1952 and vr.digest(original_inputs) == audit['inputs_digest'] and
            cfg['evidence_sha256'] == audit['source_evidence_digest'], 'Different original build inputs or frozen 30B evidence')
    approved = vr.read(build/'build_scope.json')
    external = vr.read(Path(approved['hipho_audit']))['question_references']
    heldout = approved['heldout'] + [dict(r, id='hipho:'+r['id']) for r in external]
    additions = []
    marking_count = 0
    for row in rows:
        fields = extract.reference_fields(row['official_reference'])
        marking_count += len(fields[extract.MARKING])
        text = '\n'.join([fields[extract.BACKGROUND], *(p['desc'] for p in fields[extract.MARKING]),
                          *row['official_reference'].get('unit', [])])
        additions.append(dict(id=row['id'], question=text))
    screen = materials.isolation.Audit(heldout)
    candidates = scope.lexical_candidates(additions, heldout)
    near = {r['id']: hits for r in additions if (hits := screen.matches(dict(id=r['id'], prediction=r['question'])))}
    require(not candidates and not near, 'New background or marking overlaps held-out material: '+str((candidates, near))[:1500])
    with_units = {r['id'] for r in rows if 'unit' in r['official_reference']}
    received = vr.read(registry)['received']
    final.immutable(WORK/'reference_inputs.json', dict(configuration_sha256=plan['configuration_sha256'],
                    original_source_audit_sha256=SOURCE_AUDIT, registered=audit['registered'], reviewable=len(rows),
                    full_references=len(additions), marking_points=marking_count, reference_profile=extract.REFERENCE_PROFILE,
                    questions_with_source_units=len(with_units), unchanged_inputs=len(rows)-len(with_units),
                    unaligned_unit_arrays=sum(len(r['official_reference']['unit'])!=len(r['official_reference']['label'])
                                              for r in rows if r['id'] in with_units),
                    previous_reviewed_questions=len(received), unchanged_prior_questions=len(set(received)-with_units),
                    unchanged_prior_calls=sum(len(stages) for sid,stages in received.items() if sid not in with_units),
                    changed_prior_questions=len(set(received)&with_units),
                    old_visible_inputs_sha256=vr.digest(original_inputs), full_inputs_sha256=cfg['inputs_sha256'],
                    heldout=len(heldout), new_text_overlap_candidates=0, taxonomy_sha256=TAXONOMY))
    return plan


def run(*, adopted=False):
    require(not adopted, 'The archived one-time judge handoff ended at the recorded tree stop')
    node.node()
    with final.base.r.run_lock(WORK/'workflow.lock'):
        plan, supervisor = verify_plan(), WORK
        sig, cfg = plan['configuration_sha256'], plan['configuration']
        gpu = cfg['review_gpus'][0]
        code = 1
        try:
            final.base.runtime.wait_detached(supervisor, sig)

            def attached_to_supervisor(folder, signature):
                ready = vr.read(supervisor/'disconnect_acceptance.json')
                require(ready['passed'] and ready['configuration_sha256'] == sig and ready['pid'] == os.getpid()
                        and ready['process_start'] == final.base.runtime.process_identity(os.getpid()),
                        'Stage is outside the accepted detached process')
                require(not (WORK/'STOP').exists() and not (folder/'STOP').exists(), 'STOP requested')
                vr.atomic(folder/'workflow_supervisor.json', dict(workflow=sig, configuration_sha256=signature,
                                                                  pid=ready['pid'], token=ready['token']))

            @contextmanager
            def inference(folder, date, signature):
                attached_to_supervisor(folder, signature)
                with node.service(folder, gpu, WORK/'STOP', signature, fixed_date=date) as endpoint:
                    require(endpoint == 'http://127.0.0.1:18083/v1', 'Unexpected inference endpoint')
                    yield

            pure = ORIGINAL/'step_pure'
            stage('verifying_frozen_baseline')
            baseline.baseline(pure)
            build = WORK/'construction'
            stage('binding_frozen_build_inputs')
            build_plan = extract.verify(build)
            bc = build_plan['configuration']
            require(bc['reference_profile'] == cfg['reference_profile'] and bc['rule_schema'] == cfg['rule_schema']
                    and bc['fixed_date'] == cfg['build_date'] and
                    vr.read(WORK/'reference_inputs.json')['configuration_sha256'] == build_plan['configuration_sha256'],
                    'Different full-reference construction')
            if vr.read(build/'execution_status.json')['state'] != 'extraction_complete':
                stage('reviewing_full_references')
                with inference(build, cfg['build_date'], build_plan['configuration_sha256']):
                    extract.run(build, wait_detached=attached_to_supervisor,
                                reviews=partial(reviews.ordered_reviews, gpus=cfg['review_gpus']))

            library = WORK/'libraries'
            connect_stop(library, WORK)
            stage('preparing_libraries')
            if not (library/'plan.json').is_file():
                materials.prepare(library, WORK)
            lp = materials.verify(library)
            lc = lp['configuration']
            require(lc.get('scope') == 'materials_only' and lc.get('reference_profile') == cfg['reference_profile']
                    and lc['transport']['fixed_date'] == cfg['build_date'],
                    'Different material protocol')
            with final.base.r.run_lock(library/'active.lock'):
                if not (library/'construction_acceptance.json').is_file():
                    if not all((library/'materials'/n).is_file() for n in ('catalog.json','tree_report.json','skills.json','skills_report.json','cases.json')):
                        stage('organizing_libraries')
                        attached_to_supervisor(library,lp['configuration_sha256'])
                        material_pool.build(library,lp,cfg['review_gpus'],inference)
                    stage('verifying_material_isolation')
                    materials.accept_materials(library,lc)
            step.released_libraries(library,{})

            # Keep the existing 63 pure judgments in their canonical, shared evidence directory.
            evaluated = ORIGINAL/'step_full_reference'
            connect_stop(evaluated, WORK)
            stage('step_knowledge_arms')
            if not (evaluated/'plan.json').is_file():
                with final.base.r.run_lock(evaluated/'active.lock'):
                    step.prepare(evaluated, library, benchmark=RESULTS/'aligned_old99/evaluation',
                                 reuse_pure=pure, judge_location_policy=cfg['judge_location_policy'])
            cp = step.verify(evaluated)
            require(cp['configuration']['reuse_pure'] == str(pure) and cp['configuration']['parent'] == str(library)
                    and cp['configuration']['judge_location_policy'] == cfg['judge_location_policy'], 'Different step run')
            first_pass = evaluated/'step_judge_first_pass/first_pass.json'
            require(cp['configuration']['judge_release_policy'] == release.POLICY, 'Missing approved step criterion')
            if not first_pass.is_file():
                paired.step_prefixes(evaluated, ORIGINAL/'step_formal', cp)
                # The decoder accepts CHECK/check after the normal diagnosis validator; no old CHECK is substituted.
                with step_check_format.checks(evaluated, dict(phase=None, group=None, id=None), None):
                    step.run(evaluated, gpu=gpu, wait_detached=attached_to_supervisor)
            report = step.score(evaluated)
            require(len(report['first_pass']) == 4 and all(n == 99 for n in report['recorded_tasks'].values()),
                    'Incomplete step comparison')
            pending = report['groups_for_review']
            if pending:
                stage('step_judge_groups_for_review', groups=pending, receipt=str(evaluated/'judge_acceptance.json'))

            dest = WORK/'final'
            connect_stop(dest, WORK)
            stage('final_answer_comparison', step_groups_for_review=pending)
            with final.base.r.run_lock(dest/'active.lock'):
                previous = ORIGINAL/'formal/final_structured'
                fp, archive = paired.final_comparison(dest, previous, WORK/'final_inputs', RESULTS, library)
                fc = fp['configuration']
                require(fc['registered_questions'] == 474 and len(fc['eligible_ids']) == 467
                        and fc['online_reference_visible'] is False and fc['fixed_harmony_date'] == cfg['check_date']
                        and fc['released_files']['catalog'] == vr.sha(library/'materials/catalog.json')
                        and fc['released_files']['skills'] == vr.sha(library/'materials/skills.json')
                        and fc['released_files']['cases'] == vr.sha(library/'materials/cases.json'), 'Different final comparison')
                with paired.paired_final_requests(dest, previous, fp, archive):
                    if not (dest/'metrics.json').is_file():
                        from transformers import AutoTokenizer
                        tok = AutoTokenizer.from_pretrained(node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
                        attached_to_supervisor(dest, fp['configuration_sha256'])
                        with patch.object(structured, 'OUT', dest), structured.service(fp, gpu), httpx.Client(trust_env=False) as client:
                            if not (dest/'pilot_acceptance.json').is_file():
                                final.run_checks(dest,fp,tok,client,pilot=True)
                            final.run_checks(dest,fp,tok,client,pilot=False)
                    final.score(dest)
            if pending:
                stage('final_complete_step_judge_groups_for_review', groups=pending,
                      step_acceptance_sha256=vr.sha(evaluated/'judge_acceptance.json'),
                      final_metrics_sha256=vr.sha(dest/'metrics.json'))
                code = 2
            else:
                stage('complete', step_metrics_sha256=vr.sha(evaluated/'metrics.json'), final_metrics_sha256=vr.sha(dest/'metrics.json'))
                code = 0
        except BaseException as exc:
            stage('stopped', reason=str(exc))
            raise
        finally:
            vr.atomic(WORK/'workflow_exit.json', dict(code=code, unix=time.time(), configuration_sha256=sig))
        return code


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=('audit','prepare','run','confirm'))
    parser.add_argument('--approved-scope-sha256')
    parser.add_argument('--judge-location-policy', choices=('lines_once',), default='lines_once')
    parser.add_argument('--gpus',type=int,nargs='+',choices=(4,5,6,7),default=[4])
    args=parser.parse_args()
    if args.command=='audit':
        node.node()
        with final.base.r.run_lock(WORK/'workflow.lock'):
            prepare_build()
            print(vr.read(WORK/'reference_inputs.json'))
    elif args.command=='prepare':
        with final.base.r.run_lock(WORK/'workflow.lock'):
            node.node()
            require(args.approved_scope_sha256 == scope.SCOPE_SHA, 'Different approved construction scope')
            prepare_build()
            release.frozen_pure(ORIGINAL/'step_judge_lines', WORK/'pure_judge_acceptance.json')
            bind(args.judge_location_policy,args.approved_scope_sha256,args.gpus)
    elif args.command=='confirm':
        node.node()
        node.confirm(WORK,verify_plan()['configuration_sha256'])
    else:
        raise SystemExit(run())


if __name__ == '__main__':
    main()
