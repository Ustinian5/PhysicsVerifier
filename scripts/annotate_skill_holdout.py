"""Run the existing four-pass English step annotation on the isolated shortlist."""
import argparse
from types import SimpleNamespace
from dotenv import dotenv_values
import os
from scripts import run_corrected_annotations as annotations
from scripts import run_expert_skill_single_pass_node13 as node
from scripts.timed_retrieval_runtime import detached

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('run', 'confirm'))
    parser.add_argument('--attempt', type=int, required=True)
    parser.add_argument('--credential', choices=('OPENAI_API_KEY','BACKUP'), default='OPENAI_API_KEY')
    parser.add_argument('--independent',action='store_true')
    args = parser.parse_args()
    node.check_host()
    root = node.RUNS/'skill_transfer_inputs'/'english_blind_verifier'/node.study.AREA/'fresh-operations'
    if args.independent:
        from scripts.skill_independent import D, NAME
        root = root.parent/NAME
        if node.base.sha(root/'annotation_inputs.json')!=node.base.read(D/'partition.json')['annotations']:
            raise ValueError('Changed development inputs')
    source = root/'annotation_inputs.json'
    out = root/'annotation'
    env = node.base.cohort.PROJECT/'.env'
    cfg = dotenv_values(env, interpolate=False)
    os.environ['OPENAI_API_KEY'] = cfg[args.credential]
    count = len(node.base.read(source))
    def run(folder):
        node.base.transport.immutable(folder/'slot.json',dict(slot=args.credential))
        teacher = annotations.teacher
        teacher.prepare(source,out,cfg['OPENAI_BASE_URL'],expected_count=count,pilot_size=count,
                        prompt_profile=annotations.en.PROFILE)
        code = teacher.run(SimpleNamespace(source=source,output=out,env=env,mode='pilot',
                         expected_count=count,pilot_size=count,recover_technical=False))
        if code or len(list((out/'arm_final').glob('*/result.json'))) != count:
            raise RuntimeError('Incomplete independent annotation, see progress.json')
    detached(out,args.attempt,node.base.sha(source),run,args.action=='confirm',check_host=node.check_host)

if __name__ == '__main__':
    main()
