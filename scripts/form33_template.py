"""A single, complete JSON example for the native checker. Keep the first trial intact."""
import argparse

from scripts import form33_generate as src
from rule_framework.verified_resume import digest, read, sha

ROOT=src.ROOT/'template'
require,write=src.require,src.write
FIRST='3f20f310e31ec4e8f4cd563035d2c87b567f9872bc3ea61f13197f1d5101b68d'
FORMAT="""Return one JSON object. Every item MUST include message, evidence with a nonempty quote,
and reference_ids. Use exactly this structure:
{"diagnostics":[{"message":"Claim: student assertion | Reason: why it fails | Correction: correct relation or direction","evidence":{"quote":"exact passage from the solution"},"reference_ids":[]}]}
Use the three labels inside message. Give the correction under the same convention or write
'not established' if needed. Always provide evidence.quote separately even if the claim is quoted
in the message. Leave reference_ids empty. Return an empty diagnostics list when you identify no errors."""


def revised(messages):
    system,user=messages
    start,cut,end=system['content'].partition('\n\nOutput\n')
    require(cut and 'error and justification' in end,'Unknown checker format')
    return [dict(system,content=start+cut+FORMAT),user]


def native_jobs(data):
    require(digest(data['uv'])==src.SOURCE,'Wrong primary inputs')
    tasks=[]
    for sid,arm,msgs in data['uv']:
        new=revised(msgs)
        tasks.append((sid,arm,None,new,digest([sid,new]),src.prev.model.direct.validate))
    require(len({t[4] for t in tasks})==66,'Missing or duplicate job')
    # Keep the same run order as the first formatting attempt.
    order={(k,a):n for n,(k,a,*_) in enumerate(src.jobs(data)[:66])}
    return sorted(tasks,key=lambda t:order[t[:2]])


def verify(parent,prepare=False):
    data,_=src.verify(parent)
    require(sha(parent/'freeze.json')==FIRST,'Wrong source')
    jobs=native_jobs(data)
    cfg=src.configuration(jobs[0][3][0]['content'],16384,'form33_complete_example',sha(__file__))
    protocol=dict(source=src.SOURCE,runner=sha(src.__file__),parent=FIRST,model=cfg,
                  schedule=[[k,a,h] for k,a,_,_,h,_ in jobs],seed=src.base.SEED,
                  scope='Only Output suffix. Same original parser. Keep empty and failed submissions.',
                  primary='template only; no mixing of messages, no retries, all 33 papers per arm')
    path=parent/'template/freeze.json'
    if prepare:
        write(path,protocol)
    require(read(path)==protocol,'Different template experiment')
    return data,jobs,cfg


def panel(data,jobs,values):
    check_data=dict(uv=data['uv'],texts=[])
    return src.panel(check_data,jobs,values)


def execute(out,folder,on13,sig,trial):
    data,jobs,cfg=trial
    values=src.batch(out,folder,on13,sig,jobs,lambda t:cfg)
    write(out/'answers.json',values)
    papers=panel(data,jobs,values)
    write(out/'publish.json',papers)
    write(out/'readout.json',dict(freeze=sig,answers=digest(values),publish=digest(papers)))
    write(folder/'replay.json',dict(result=sha(out/'readout.json')))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['prepare','verify','run','confirm'])
    ap.add_argument('--attempt',type=int,default=2)
    a=ap.parse_args()
    if a.action=='prepare':
        verify(src.ROOT,True)
        return print(sha(ROOT/'freeze.json'))
    root,on13,check=src.prev.model.host()
    parent=root.parent/src.NAME
    out=parent/'template'
    data=verify(parent)
    sig=sha(out/'freeze.json')
    if a.action=='verify':
        return print(sig)
    src.prev.runner.detached(out,a.attempt,sig,lambda f:execute(out,f,on13,sig,data),
                            a.action=='confirm',check_host=check)


if __name__=='__main__':
    main()
