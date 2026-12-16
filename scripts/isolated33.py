"""One clean Codex conversation per original base message, no adjudication by the dispatcher."""
from pathlib import Path
import json

from rule_framework.verified_resume import digest, read, sha
from scripts import run_local_judge33 as base, score_local_judge33 as score, isolated33_packet as packet

ROOT = packet.ROOT
SOURCE = Path("results") / base.NAME
require, write = base.require, base.write
BOUND = {
    'freeze':'eda9739f47da5b6dd35427e4a3618d36549e196951a9a136edd433fc883ac01c',
    'codex':'58e15a2a4d1cb2ef297879da0104b1d39957061f3bf1b15c57b0377b3c489539',
    'values':'c1f42dcbe15467997504f33812a8b8b51129dcda3bd55f4f1b05332ecd3d99f4',
    'graded':'65c83c975a3972f2dc7c462e946b7b4c805a91c128b556cd8ccb432d1349b752'
}
LAUNCHER = '#!/bin/sh\nexec /Users/ustinian/anaconda3/envs/physicsverifier/bin/python -B scripts/isolated33_packet.py "$@"\n'


def audit(folder, messages, contract):
    receipt = read(folder/'result.json')
    require(receipt['resampled'] is False and receipt['input_sha256']==digest(messages),'Input drift')
    files = {Path(k).name:v for k,v in receipt['files'].items()}
    require(len(files)==4 and all(sha(folder/k)==v for k,v in files.items()), 'First response changed')
    logged = read(folder/'request.json')
    req, raw = logged['request'], read(folder/'raw.json')
    require(digest(req)==logged['request_sha256'] and req['messages']==messages, 'Different messages')
    require(all(req[k]==contract[k] for k in ('temperature','top_p','reasoning_effort','model','max_tokens'))
            and raw['model']==req['model'] and not req.get('tools'), 'Configuration drift')
    token_ids = raw['prompt_token_ids']
    require(receipt['effective_input']['sha256']==digest(token_ids)
            and len(token_ids)==receipt['effective_input']['token_count'], 'Effective prompt changed')
    return req['messages'], dict(request=logged['request_sha256'], messages=digest(messages),
                                 tokens=digest(token_ids), token_count=len(token_ids))


def study(prepare=False):
    for stem, sig in BOUND.items():
        require(sha(SOURCE/(stem+'.json'))==sig,'Different reference '+stem)
    rows, panel, cards = base.verify(SOURCE)
    original=read(SOURCE/'freeze.json')
    schedule=sorted((z for z in base.jobs(rows,panel,cards) if z[1]=='base'),
                    key=lambda z:digest(['isolated33_20261217',z[4]]))
    mapping={}
    if prepare:
        for folder in ['in','opened','out']:
            (ROOT/folder).mkdir(parents=True,exist_ok=True)
        if not (ROOT/'j').exists():
            (ROOT/'j').write_text(LAUNCHER)
            (ROOT/'j').chmod(0o700)
    require((ROOT/'j').read_text()==LAUNCHER,'Runner changed')
    for i,(key,_,row,messages,h) in enumerate(schedule,1):
        msg,receipt=audit(SOURCE/'judgments'/h,messages,original['model'])
        code=f'{i:03d}'
        require([m['role'] for m in msg]==['system','user'] and
                panel['jobs'][key]['base']==h and digest([row['id'],msg])==h,'Different case')
        dest=ROOT/'in'/(code+'.json')
        if prepare:
            write(dest,msg)
        require(read(dest)==msg,'Changed blind input')
        mapping[code]=dict(key=key,folder=h,packet=sha(dest),**receipt)
    require(len(mapping)==len({v['key'] for v in mapping.values()})==297,'Wrong number of tasks')
    plan=dict(parent=BOUND, panel=original['panel'], schedule=mapping,
              reader=sha(packet.__file__), source=sha(__file__),
              code={s.__name__:sha(s.__file__) for s in [base, base.lines, score]},
              study=original['study'],seed=original['seed'],human_gold=False,
              workers='Codex subagents, fork_turns=none, distinct iNNN per message',
              inputs='original two role contents, platform-specific tokenization excluded',
              publication='all 327, original 264 groups, 127 roots',
              stop='all 297, first answers only, no rescoring or premature stopping',
              primary='judge1',replication='judge2',
              gates='group acceptance of isolated and references, paired noninferiority vs peer, eight F1 errors, two contrast errors',
              note='120B historical technical failures retained, not an eligibility requirement for the new reader')
    if prepare:
        write(ROOT/'freeze.json',plan)
    require(read(ROOT/'freeze.json')==plan,'Isolated study changed')
    return rows,panel,plan


if __name__=='__main__':
    import sys
    rows,panel,plan=study(sys.argv[1:] == ['prepare'])
    print(len(plan['schedule']),sha(ROOT/'freeze.json'))
