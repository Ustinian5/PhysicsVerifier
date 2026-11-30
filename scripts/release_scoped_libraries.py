"""Publish three native historical libraries from the same adjudicated 120B roots."""
import argparse
from collections import defaultdict
from copy import deepcopy
import json
from pathlib import Path

from rule_framework import review_fields, verifier_english as english
from rule_framework.flat_skill_rag import FlatMemory, TreeMemory
from scripts import run_scoped_construction as build
from scripts import run_reference_rag_priority as prior
from scripts.construction_quality_report import freeze, read, sha


def materialize(rows, taxonomy, approved):
    catalog = deepcopy(taxonomy)
    topics = {(d['name'], t['name']): t for d in catalog['domains'] for t in d['topics']}
    cases, skills, bindings = [], [], {}
    findings = defaultdict(list)
    for key, item, evidence in approved:
        sid = item['source']
        value = item['decision']
        card = value['card']
        identity = {'source': sid, 'cause': item['cause'], 'decision_sha256': evidence}
        identity.update(case_id='case_'+sid, skill_id='skill_'+key, rule_id='rule_'+key)
        bindings[key] = identity
        findings[sid].append({'id': item['cause'], 'finding': value['finding']})
        method = '\n'.join(label + ': ' + card[field] for field, label in
                           (('when', 'Applies when'), ('test', 'Test'), ('accepts', 'Accepts')))
        skills.append(dict(id=identity['skill_id'], kind='skill', title=card['title'],
                           text=method, source_ids=[sid]))
        topic = topics[item['topic']['domain'], item['topic']['topic']]
        topic.setdefault('rules', []).append(dict(rule_id=identity['rule_id'], title=card['title'],
            summary=card['test'], trigger=card['when'], check_logic=method, error_type=item['type']))
    for sid, row in rows.items():
        if sid in findings:
            question = row['question']
            if row['context']:
                question += '\n\nPublic context\n' + row['context']
            text = english.case_text(question, row['prediction'], {'key_errors':findings[sid]})
            cases.append(dict(id='case_'+sid, kind='case', title=' '.join(row['question'].split())[:160],
                              text=text, source_ids=[sid]))
    for dom in catalog['domains']:
        dom['topics'] = [t for t in dom['topics'] if t.get('rules')]
    catalog['domains'] = [d for d in catalog['domains'] if d['topics']]
    catalog['metadata'] = dict(rule_schema=review_fields.SCHEMA)
    roots = {(b['source'], b['cause']) for b in bindings.values()}
    case_roots = {(case['source_ids'][0], r['id']) for case in cases
                  for r in json.loads(english.review_text(case['text']))['key_errors']}
    if (not roots or roots != case_roots or len(roots) != len(bindings)
            or set(TreeMemory(catalog).corpus.leaves) != {r['rule_id'] for r in bindings.values()}
            or set(FlatMemory(skills).docs) != {r['skill_id'] for r in bindings.values()}
            or set(FlatMemory(cases).docs) != {r['case_id'] for r in bindings.values()}):
        raise ValueError('Historical root sets differ across native libraries')
    return dict(cases=cases, skills=skills, catalog=catalog, source_roots=bindings)


def isolation(view):
    approved = read(build.SOURCE/'build_scope.json')
    hipho = prior.hipho_holdout(approved)
    audit = prior.workflow.materials.isolation.Audit
    internal, external = audit(approved['heldout']), audit(hipho['question_references'])
    generic = {(d['source_id'], hid) for d in hipho['candidate_review']['decisions']
               if d['cohort']=='current_build_2000' and d['decision']=='no_same_question_evidence_generic_lexical_match'
               for hid in d['heldout_ids']}
    findings = []
    def inspect(key, text, source, *, legacy=False):
        packet=dict(id=key, question='', context='', answer='', prediction=text)
        hits=internal.matches(packet) + [v for v in external.matches(packet)
                                       if not legacy or (source,v['heldout_id']) not in generic]
        if hits:
            findings.append(dict(id=key, source=source, matches=hits))
    for case in view['cases']:
        sid, = case['source_ids']
        inspect(case['id'],case['title']+'\n'+case['text'],sid,legacy=True)
        inspect(case['id'],english.review_text(case['text']),sid)
    tree = TreeMemory(view['catalog'])
    for skill in view['skills']:
        key = skill['id'].removeprefix('skill_')
        sid, = skill['source_ids']
        inspect(skill['id'], skill['title']+'\n'+skill['text'], sid)
        leaf = tree.memory.view(view['source_roots'][key]['rule_id'])
        inspect(leaf['id'],leaf['text'],sid)
    return findings


def publish(stage):
    folder=build.ROOT/stage
    plan=build.prepare(stage)
    variant, = plan['variants']
    summary=read(folder/'summary.json')
    if summary['plan_sha256'] != sha(folder/'plan.json') or summary['roots'] != len(plan['roots']):
        raise ValueError('Incomplete construction')
    rows=build.corpus()
    approved=[]
    review_choice=read(build.ROOT/'publication_choice.json')
    reviewed=folder/'publication_review'
    review_files={}
    if review_choice['apply_review']:
        review_summary=read(reviewed/'summary.json')
        if (review_summary['plan_sha256']!=sha(reviewed/'plan.json')
                or read(reviewed/'plan.json')['parent_plan']!=sha(folder/'plan.json')):
            raise ValueError('Publication review is bound to different candidates')
        review_files=review_summary['results']
    attribution_files={}
    if review_choice.get('apply_attribution'):
        evidence_dir=folder/'attribution'
        summary_file=read(evidence_dir/'summary.json')
        if (not review_files or summary_file['plan_sha256']!=sha(evidence_dir/'plan.json')
                or read(evidence_dir/'plan.json')['prior_sha256']!=sha(reviewed/'summary.json')):
            raise ValueError('Independent source check belongs to another publication')
        attribution_files=summary_file['results']
    resolution_files={}
    if review_choice.get('resolve_disagreements'):
        resolution=folder/'resolution'
        resolved=read(resolution/'summary.json')
        if (not attribution_files or resolved['plan_sha256']!=sha(resolution/'plan.json') or
                read(resolution/'plan.json')['parent']!=sha(folder/'attribution/summary.json')):
            raise ValueError('Arbitration belongs to a different source review')
        resolution_files=resolved['results']
    candidate_count=0
    for key, root in plan['roots'].items():
        path=folder/'items'/key/'result.json'
        item=read(path)
        if (item['source'],item['cause']) != (root['source'],root['cause']):
            raise ValueError('Construction root changed')
        decoded={}
        for name,digest in item['calls'].items():
            cache=build.ROOT/'cache/items'/digest
            response=read(cache/'result.json')
            if (response['request_sha256']!=sha(cache/'request.json') or response['raw_sha256']!=sha(cache/'raw.json')
                    or build.pilot.vr.digest(read(cache/'request.json'))!=digest):
                raise ValueError('Source model evidence changed')
            decoded[name]=response.get('output')
        decision=item['decisions'][variant]
        if decision and decision['decision']=='transfer':
            candidate_count+=1
            build.scope.validate_output(decision)
            if variant in ('bounded','bounded_checked') and (decoded['challenge']['decision']=='withhold'
                    or decoded['witness']['decision']!='supported' or decision['finding']!=decoded['witness']['finding']
                    or decision['card']!=build.scope.relation_card(decoded['relation']['entry'])):
                raise ValueError('A published relation differs from its source evidence')
            if variant=='calibrated':
                if (decoded['challenge']['decision']=='withhold' or decoded['witness']['decision']!='supported'
                        or decision['finding']!=decoded['witness']['finding'] or decision['card']!=decoded['trial']['card']
                        or decoded['source_application']['decision']!='violation'
                        or decoded['valid_application']['decision']!='consistent'):
                    raise ValueError('A released rule differs from its witnessed model outputs')
            evidence=sha(path)
            if review_choice['apply_review']:
                from scripts.review_scoped_publication import verified
                name='items/'+key
                verdict=verified(reviewed/name,decision['card'])
                if sha(reviewed/name/'review.json')!=review_files[name] or verdict['candidate_sha256']!=evidence:
                    raise ValueError('Reviewed material differs from the construction candidate')
                if verdict['card'] is None:
                    continue
                evidence=review_files[name]
                decision=dict(decision,card=verdict['card'])
                build.scope.validate_output(decision)
                if attribution_files:
                    from scripts.check_scoped_attribution import verified as verified_attribution
                    attribution=folder/'attribution'/name
                    if sha(attribution/'assessment.json')!=attribution_files[name]:
                        raise ValueError('Independent source assessment changed')
                    evidence=attribution_files[name]
                    if not verified_attribution(attribution,reviewed/name/'review.json'):
                        if not review_choice.get('resolve_disagreements'):
                            continue
                        from scripts.resolve_scoped_disagreements import disagreement, verified as verified_resolution
                        if not disagreement(read(attribution/'assessment.json')):
                            continue
                        arbitration=folder/'resolution'/name
                        if sha(arbitration/'resolution.json')!=resolution_files[name]:
                            raise ValueError('Arbitration changed')
                        if not verified_resolution(arbitration,attribution/'assessment.json'):
                            continue
                        evidence=resolution_files[name]
            approved.append((key,dict(item,decision=decision),evidence))
    views=materialize(rows,read(build.SOURCE/'taxonomy.json'),approved)
    out=folder/'materials'
    hits=isolation(views)
    freeze(out/'isolation.json',dict(findings=hits,scope_sha256=plan['source_scope_sha256']))
    if hits:
        raise ValueError('New library material matches a held-out question; see isolation.json')
    for name, value in views.items():
        freeze(out/(name+'.json'),value)
    files={name:sha(out/(name+'.json')) for name in [*views,'isolation']}
    freeze(out/'release.json',dict(stage=stage,variant=variant,plan_sha256=summary['plan_sha256'],files=files,
           publisher_sha256=sha(Path(__file__)),publication_choice_sha256=sha(build.ROOT/'publication_choice.json'),
           reviewed_before_publication=review_choice['apply_review'],construction_candidates=candidate_count,
           independent_attribution=review_choice.get('apply_attribution',False),
           resolved_disagreements=review_choice.get('resolve_disagreements',False),
           reviewed_sources=len({r['source'] for r in plan['roots'].values()}), reviewed_roots=summary['roots'],
           admitted_cases=len(views['cases']),admitted_roots=len(approved),human_gold=False))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('library','full'))
    publish(parser.parse_args().stage)
