"""Re-pair frozen whole-paper experiments with one STEP_DIRECT first check per answer."""
import argparse
from pathlib import Path

from rule_framework import step_match
from rule_framework.verified_resume import digest, read, sha
from scripts.fixed_step_direct import PLAN, JUDGE, BUNDLE, require, write
from scripts.score_step_exam_reference import paired_f1

STUDY = 'skill_transfer_study_20261205'
SINGLE = ['skill_single_pass_20261205/protocol'] + [STUDY+'/'+key for key in (
    'dev-ledger dev-inline validation-inline dev-sections dev-quoted dev-claims dev-enriched '
    'dev-worked dev-counterexample pooled-causes pooled-applications pooled-operations fresh-operations').split()]
APPEND = [STUDY+'/append-'+key for key in
          'v1 compact residual derive anchor screen witness novel parallel reverse'.split()]
EARLY = ['gold_principle_trial', 'expert_skill_trial'] + ['grounded_skill_trial/'+key for key in (
    'development bound_operation/development source_bound/development paired_wrong '
    'application/development application/development/decoded application/direct application/direct/decoded '
    'application/confirmation application/confirmation/decoded').split()]


def check_details(folder, protocol):
    details = read(folder/'details.json')
    publication = read(folder/'publication.json')
    require(publication['protocol_sha256'] == protocol, 'Different line judge '+str(folder))
    if (folder/'first_pass.json').exists():
        first = read(folder/'first_pass.json')
        require(first['details_sha256'] == digest(details)
                and first['publication_sha256'] == sha(folder/'publication.json'), 'Changed scores '+str(folder))
    return details


def summarize(root, extra):
    plan = root/'step_pure/plan.json'
    judge = root/'step_judge_lines'
    require(sha(plan) == PLAN and sha(judge/'protocol.json') == JUDGE, 'Unknown full benchmark')
    protocol = digest(read(judge/'protocol.json'))
    original = check_details(judge/'pure', protocol)['pure']
    source = read(judge/'pure/publication.json')['source']
    require(source['pure_plan_sha256'] == read(plan)['configuration_sha256']
            and sha(judge/'pure/first_pass.json') == '33ef7ac3eafb719088a21ab5e4b6172f1a5fdbcf3198723a88cff3e767e515d0'
            and sha(judge/'pure/first_pass.json') == read(judge/'pure/offline_replay.json')['first_pass_sha256'],
            'Full benchmark binding changed')
    full = step_match.summarize(original)
    require((full['questions'],full['hits'],full['gt'],full['locatable']) == (99,41,163,60), 'Wrong 99 set')
    inputs = root.parent/'aligned_old99/evaluation/inputs.json'
    require(sha(inputs) == source['benchmark_files']['inputs.json'], 'Wrong original submissions')
    visible = {r['id']:r for r in read(inputs)}
    fresh = root/STUDY/'fresh-operations/bundle.json'
    require(sha(fresh) == BUNDLE, 'Wrong nine')
    added = [x['row'] for x in read(fresh)['papers']]
    new_ids = {r['id'] for r in added}
    require(len(new_ids)==9 and not new_ids.intersection(visible), 'Overlapping cohorts')
    visible.update({r['id']:{k:r[k] for k in ('id','question','prediction','context')} for r in added})
    papers = read(root/STUDY/'append-v1/bundle.json')
    all_ids = [p['row']['id'] for p in papers]
    for p in papers:
        row = p['row']
        require(all(row[k] == v for k,v in visible[row['id']].items()), 'Answer drift')
    require(len(set(all_ids)) == len(papers) == 33, 'Repeated or missing paper')
    baseline = {r['id']:r for r in original}
    require(len(baseline)==99, 'Duplicate direct result')
    if extra:
        freeze = read(extra/'freeze.json')['configuration']
        require(freeze['original_plan']==PLAN and freeze['bundle']==BUNDLE and freeze['original_judge']==JUDGE
                and read(extra/'scoring/publication.json')['source']['freeze_sha256']==sha(extra/'freeze.json')
                and read(extra/'readout.json')['formal_metrics_released']
                and read(extra/'inputs.json')==[visible[r['id']] for r in added], 'Unbound direct results')
        new = check_details(extra/'scoring', protocol)['pure']
        require([x['id'] for x in new]==[r['id'] for r in added], 'Different new set')
        baseline.update({r['id']:r for r in new})
    panels, comparisons = {}, {}
    def panel(ids):
        ids = sorted(ids)
        require(len(set(ids))==len(ids) and set(ids)<=visible.keys(), 'Unknown/repeated id')
        key = str(len(ids))+'-'+digest(ids)[:10]
        if key not in panels:
            item = dict(ids=ids, submissions=digest([visible[i] for i in ids]))
            if set(ids)<=baseline.keys():
                item['direct'] = step_match.summarize([baseline[i] for i in ids])
            panels[key]=item
        return key

    for name in EARLY+SINGLE+APPEND:
        folder = root/name
        details = check_details(folder/'scoring', protocol)
        status = read(folder/'readout.json')
        if name in APPEND:
            require(sha(folder/'bundle.json')==sha(root/STUDY/'append-v1/bundle.json'), 'Different input')
            rows = read(folder/'merged.json')['skill']
            accepted = status['all']['accepted']
            expected = status['all']['scores']['skill']
        elif name in EARLY:
            arm = 'expert' if 'expert' in details else 'skill'
            rows = details[arm]
            accepted = status['judge_passed'][arm] if 'judge_passed' in status else status['acceptance']
            expected = status['subsets']['all']['metrics'][arm]
        else:
            rows = details['skill']
            accepted = status['formal_metrics_released']
            expected = status['scores'].get('skill')
        ids = [r['id'] for r in rows]
        key = panel(ids)
        item = dict(panel=key, accepted=accepted, output_digest=digest(rows))
        comparisons[name]=item
        if not accepted:
            continue
        result = step_match.summarize(rows)
        if expected:
            require(result['f1']==expected['f1'], 'Changed experiment '+name)
        item['experiment']=result
        if 'direct' in panels[key]:
            paired = [baseline[i] for i in ids]
            item['paired']=paired_f1(paired,rows)
            # Keep failures in the registered totals. Also show whether excluding
            # the very same papers from both sides would change the direction.
            valid = [(a,b) for a,b in zip(paired,rows) if not a['failed'] and not b['failed']]
            if 0 < len(valid) < len(rows):
                left, right = (step_match.summarize(s) for s in zip(*valid))
                item['complete_pairs'] = dict(direct=left, experiment=right,
                    delta_f1_pp=100*(right['f1']-left['f1']))
            if name in APPEND:
                item['by_panel'] = {}
                for cohort in (new_ids, set(ids)-new_ids):
                    subset = [r for r in rows if r['id'] in cohort]
                    item['by_panel'][panel(cohort)] = step_match.summarize(subset)
            for a,b in zip(paired,rows):
                require(a['id']==b['id'] and a['gt']==b['gt'], 'Different paper or root count')
    for name in ('original','execute','combine','local'):
        folder = root/STUDY/('causal-'+name)
        require(sha(folder/'bundle.json') == sha(root/STUDY/'append-v1/bundle.json'), 'Different causal set')
        comparisons[folder.name] = dict(panel=panel(all_ids), excluded='dual_judge_all_published')
    focus = sorted({all_ids[p['i']] for p in read(Path('experiments/skill_causality/focus_pairs.json'))})
    require(len(focus)==24, 'Wrong local targets')
    for name in ('focus','isolate','quote','complete'):
        comparisons['causal-'+name] = dict(panel=panel(focus), excluded='selected_sentences_only')
    return dict(plan=PLAN, judge=JUDGE, original=full, panels=panels, comparisons=comparisons,
                extra_readout=sha(extra/'readout.json') if extra else None,
                paired_interpretation='retrospective_whole_workflow_vs_direct_no_material_attribution',
                direct_rows={k:{t:v[t] for t in ('hits','locatable','gt','failed')} for k,v in baseline.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--extra', type=Path)
    parser.add_argument('--save', type=Path)
    args = parser.parse_args()
    result = summarize(args.root, args.extra)
    if args.save:
        require(args.extra is not None, 'Missing nine-paper run')
        write(args.save,result)
    for name, item in result['comparisons'].items():
        group = result['panels'][item['panel']]
        print(name, item['panel'], round(100*group['direct']['f1'],2) if 'direct' in group else 'pending',
              round(100*item['experiment']['f1'],2) if 'experiment' in item else 'n/a', item.get('excluded',''))
