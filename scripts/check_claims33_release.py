"""Server-side offline integration check of the standalone ZIP using recorded 120B tokens."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from scripts import run_claims33 as run

read, require, sha, digest = run.read, run.require, run.sha, run.digest


def check(parent, bundle, attempt):
    # No teacher verdicts, no live model, no access to the checker's arm from the packaged scorer.
    with TemporaryDirectory(dir=attempt) as tmp, ZipFile(bundle) as z:
        entries=z.namelist()
        require(all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in entries)
                and {s for s in entries if s.endswith('.json')}==
                {'manifest.json','runtime.json','checker_inputs.json','bench.json','claims.json'},'Unexpected data')
        z.extractall(tmp)
        sys.path.insert(0,tmp)
        import claims as app
        rows,options=app.verify(True)
        tokenizer=app.prior.load_tokenizer(run.server.host.HOT/'models/gpt-oss-120b')
        folders={}
        main=set(read(parent/'attribution/freeze.json')['panels']['main']['requests'])
        for folder in (parent,parent/'attribution'):
            for p in (folder/'judgments').glob('*/request.json'):
                # The second pass interleaved main and stress jobs. Only submit the eight real arms.
                if folder!=parent and p.parent.name not in main:
                    continue
                folders[digest(read(p)['request'])]=p.parent
        requested=set()

        class Reply:
            def __init__(self,host,port,timeout):
                require(host=='127.0.0.1','Non-local request')

            def request(self,method,route,payload,headers):
                require((method,route)==('POST','/v1/chat/completions'),'Unknown operation')
                key=digest(json.loads(payload))
                self.folder=folders[key]
                requested.add(key)

            def getresponse(self):
                data=io.BytesIO((self.folder/'raw.json').read_bytes())
                data.status=200
                return data

            def close(self):
                pass

        panel=read(parent/'panel.json')
        records={}
        for arm in app.runbook.ARMS:
            entries=[dict(id=rows[g['i']-1]['id'],diagnostics=[panel['jobs'][k]['diagnosis'] for k in g['keys']])
                     for g in panel['groups'] if g['arm']==arm]
            f=Path(tmp)/'submission.json'
            app.write(f,entries)
            args=argparse.Namespace(out=Path(tmp)/arm,submissions=f,stress=False,attribution=True,
                                    weights=None,port=18083)
            with patch.object(app.prior,'load_tokenizer',lambda _:tokenizer), \
                 patch.object(app.prior.http.client,'HTTPConnection',Reply),contextlib.redirect_stdout(io.StringIO()):
                app.infer(rows,options,args)
            records[arm]=read(args.out/'grades.json')
        require(requested==folders.keys(),'Request set differs')
        totals=read(parent/'score/summary.json')['totals']
        totals['consensus']=read(parent/'consensus/summary.json')['totals']
        totals['attribution']=read(parent/'attribution/summary.json')['reports']['main']['totals']
        for arm,grades in records.items():
            for name,g in grades.items():
                require(g['totals']['submission']['all_published']==totals[name][arm]['all_published'],
                        f'Different result for {arm} {name}')
        matches=sum(len(v) for v in records.values())
        require(matches==48 and len(requested)==1179,'Missing requests or totals')
        run.write(attempt/'verified.json',dict(archive=sha(bundle),matched_totals=matches,
                   distinct_requests=len(requested),live_inference=False,source='raw 120B token receipts'))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['score','confirm-score'])
    parser.add_argument('--attempt',type=int,required=True)
    parser.add_argument('--sha',required=True)
    a=parser.parse_args()
    root,on13,guard=run.model.host()
    parent=root.parent/run.NAME
    folder=parent/'portable'
    archive=folder/'fixed33-local-only.zip'
    require(not on13 and sha(archive)==a.sha,'Wrong verification host or release')
    binding=digest([sha(__file__),a.sha])
    run.runner.detached(folder,a.attempt,binding,lambda f:check(parent,archive,f),
                        a.action=='confirm-score',check_host=guard)


if __name__=='__main__':
    main()
