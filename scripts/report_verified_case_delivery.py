"""Read out physical overlap, actual case delivery and release from the frozen server evidence."""

from collections import Counter
import json

from scripts import run_verified_case_delivery as trial


def main():
    out, read = trial.OUT, trial.read
    plan = trial.verify()
    audit = read(out/'audit_overlap.json')
    trial.require(audit['plan'] == trial.sha(out/'plan.json'), 'Coverage review belongs to another study')
    coverage = {k:v['relationship'] for k,v in audit['roots'].items()}
    reference, _ = trial.t.old.originals()
    expected = {e['error_id'] for sid in plan['targets'] for e in reference[sid]['gt']}
    trial.require(set(coverage) == expected and set(coverage.values()) <= {'direct','partial','none'},
                  'Root coverage is incomplete')

    routes = read(out/'retrieval.json')['routes']
    publication = read(out/'publication.json')
    banks = read(out/'banks.json')
    finishes = {a:Counter() for a in trial.ARMS}
    for sid, sources in routes.items():
        for arm in trial.ARMS:
            rec = publication[sid][arm]
            trial.require(rec['sources'] == sources, 'Paired source order changed')
            if not sources:
                continue
            path = out/'check/items'/rec['check']
            body = read(path/'request.json')
            raw = read(path/'raw.json')
            notes = json.loads(body['messages'][1]['content'])['historical_notes']
            trial.require(body['model'] == raw['model'] == plan['model'] and
                          notes == [banks[arm][s] for s in sources] and
                          [trial.digest(n) for n in notes] == rec['case_hashes'], 'Delivery receipt differs')
            finishes[arm][raw['choices'][0]['finish_reason']] += 1
    details = read(out/'details.json')
    baseline = read(trial.study.READERS/'details.json')['arms']
    subgroups, hits = {}, {}
    complete = {sid for sid, arms in publication.items()
                if all(arms[arm]['state'] in ('ok','archived_empty') for arm in trial.ARMS)}
    common_scores = {}
    for arm, records in {**details, 'pure':baseline['pure'], 'empty':baseline['empty']}.items():
        group = [r for r in records if r['id'] in plan['targets']]
        found = {m['root_id'] for r in group for m in r['matches']}
        trial.require(len(group) == len(plan['targets']) and len(found) == sum(r['hits'] for r in group),
                      'Duplicated or unaccounted root')
        hits[arm] = found
        subgroups[arm] = {k:sum(coverage[i] == k for i in found) for k in ('direct','partial','none')}
        if complete:
            common_scores[arm] = trial.t.old.step.judge.match.summarize([r for r in group if r['id'] in complete])
    gained = hits['expert'] - hits['empty']
    lost = hits['empty'] - hits['expert']
    service = max(out.glob('service_run_*'), key=lambda p:int(p.name.rsplit('_',1)[1]))
    release = read(service/'release.json')
    deploy = read(service/'deployment.json')
    trial.require(release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids']
                  and not release['session_workers'] and not release['port_listeners'], 'Incomplete GPU release')
    trial.freeze(out/'verification.json', dict(plan=trial.sha(out/'plan.json'), readout=trial.sha(out/'readout.json'),
        physical_coverage=trial.sha(out/'audit_overlap.json'), available=dict(Counter(coverage.values())),
        detected=subgroups, expert_gains={k:coverage[k] for k in sorted(gained)},
        expert_losses={k:coverage[k] for k in sorted(lost)}, finish_reasons={a:dict(c) for a,c in finishes.items()},
        shared_successful_checks=dict(ids=sorted(complete), scores=common_scores),
        model_calls={s:len(list((out/s/'items').glob('*/raw.json'))) for s in ('check','merge')},
        new_judgments=len(list((out/'blind_judge/judgments').glob('*/result.json'))),
        node='node14', gpu=deploy['gpu_index'], port=deploy['port'], released_unix=release['unix'],
        service=service.name, release_sha256=trial.sha(service/'release.json')))


if __name__ == '__main__':
    main()
