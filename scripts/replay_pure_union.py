"""Offline replay of the original in-memory JSON order. All original checks remain enabled."""
from unittest.mock import patch

from scripts import pure_union as run
from scripts.pure_union_overlap import compare


def replay(out):
    freeze = run.read(out/'freeze.json')
    run.require(run.sha(run.DESIGN/'freeze.json')==run.sha(out/'freeze.json')
                and run.sha(run.Path(run.__file__))==freeze['runner']
                and run.sha(run.DESIGN/'review.txt')==freeze['prompt']
                and run.sha(out/'data.json')==freeze['input']
                and run.digest(run.base.judge.contract())==freeze['judge'], 'Original protocol drift')
    original = run.dispatch

    def restore(job, items, online):
        run.require(not online, 'Offline replay only')
        records = original(job,items,False)
        # Immutable files sort keys alphabetically. The original validator returned
        # message first. Only additions were inserted live, never the archived seed.
        for r in records:
            for i,d in enumerate(r['diagnostics']):
                restored = dict(message=d['message'],evidence=d['evidence'])
                run.require(restored==d,'Unexpected diagnosis schema')
                r['diagnostics'][i] = restored
        return records

    folder = out/'attempts/2'
    run.require(run.read(folder/'release.json')['owned_gpu_pids']==[], 'Service still active')
    with patch.object(run,'dispatch',restore):
        observed = run.audit(out,'http://127.0.0.1:18083/v1')
    run.require(observed==run.read(out/'readout.json'),'Offline replay mismatch')
    run.write(out/'offline_replay.json',dict(runner=run.sha(run.Path(__file__)),
              freeze=run.sha(out/'freeze.json'),result=run.sha(out/'readout.json')))
    compare(out)


if __name__=='__main__':
    run.runner.server.node()
    replay(run.runner.server.host.HOT/'results/qwen30b_step_verifier/english_blind_verifier'/run.NAME)
