"""Reproduce the selected 24-paper development result from existing node13 responses."""
import argparse
import math
from statistics import NormalDist, stdev

from scripts import run_expert_skill_single_pass_node13 as node
from scripts.timed_retrieval_runtime import detached

study, base = node.study, node.base


def paired(rows):
    pure, skill = zip(*rows)
    def f1(arm):
        return 200 * sum(x['hits'] for x in arm) / sum(x['locatable'] + x['gt'] for x in arm)
    return dict(n=len(rows), pure=f1(pure), skill=f1(skill), **base.paired_f1(pure,skill))


def influence(arm):
    denominator = sum(x['gt'] + x['locatable'] for x in arm)
    score = 2 * sum(x['hits'] for x in arm) / denominator
    return [100 * len(arm) * (2*x['hits'] - score*(x['gt'] + x['locatable'])) / denominator for x in arm]


def freeze(results):
    studies = {}
    for name in study.POOLED:
        batch = study.prepare(results,name)
        out = batch[0]
        attempt = out/'attempts/1'
        release = base.read(attempt/'release.json')
        assert base.read(attempt/'exit.json')['code']==0 and not release['owned_gpu_pids']
        assert not release['session_workers'] and not release['port_listeners'] and not any(release['gauges'].values())
        endpoint = 'http://127.0.0.1:18253/v1'
        score = base.read(out/'readout.json')
        replay = base.measure(results, endpoint=endpoint, tokenizer=None, client=None, prepared=batch,
                              reuse=study.reuse_source(out.parent,name),
                              validator_for=study.cause_validator if name=='pooled-causes' else None)
        assert replay==score
        studies[name] = dict(passed=study.passes_gate(results,name),files={
            f:base.sha(out/f) for f in ('freeze.json','published_checks.json','scoring/details.json',
                                         'scoring/first_pass.json','readout.json','attempts/1/release.json')})
    assert [key for key,value in studies.items() if value['passed']]==['pooled-operations']
    details = base.read(out/'scoring/details.json')
    pure, skill = details['pure'], details['skill']
    pairs = list(zip(pure,skill))
    assert len(pure)==len(skill)==len(batch[2])==24 and sum(x['gt'] for x in pure)==79
    assert [x['id'] for x in pure]==list(batch[2])
    original = base.read(study.DESIGN/'dev-enriched.json')['order'][::2]
    assert [x['id'] for x in pure[:6]]==[x[0] for x in original]
    complete = [(a,b) for a,b in pairs if not a['failed'] and not b['failed']]
    estimates = [paired(pairs[:i]+pairs[i+1:])['delta_f1_pp'] for i in range(len(pairs))]
    sd = stdev(y-x for x,y in zip(influence(pure),influence(skill)))
    z = NormalDist().inv_cdf
    return dict(selected=out.name, scope='development_only', studies=studies,
                all_papers=paired(pairs), complete_pairs=paired(complete),
                initial_six=paired(pairs[:6]), previous_eighteen=paired(pairs[6:]),
                leave_one_out_delta_pp=[min(estimates),max(estimates)],
                planning=dict(paired_sd_pp=sd, target_pp=5, two_sided_alpha=.05, power=.80,
                              independent_families=math.ceil(((z(.975)+z(.8))*sd/5)**2)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('run','confirm'))
    parser.add_argument('--attempt',type=int,required=True)
    args = parser.parse_args()
    results = node.RUNS/'skill_transfer_inputs'
    root = results/'english_blind_verifier'/study.AREA
    output = root/'development-selection'
    signature = base.digest([base.sha(root/name/'readout.json') for name in study.POOLED])
    def run(folder):
        base.transport.immutable(output/'selection.json',freeze(results))
    detached(output,args.attempt,signature,run,args.action=='confirm',check_host=node.check_host)
