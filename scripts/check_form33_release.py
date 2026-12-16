"""Verify the public command against actual server responses, without a live model."""
import argparse
import io
import json
from contextlib import redirect_stdout
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

from scripts import form33_generate as run
from rule_framework.verified_resume import read, sha, digest
require=run.require


def check(parent,zipfile,folder):
    with TemporaryDirectory(dir=folder) as tmp,ZipFile(zipfile) as archive:
        tmp=Path(tmp)
        files=archive.namelist()
        require(all(not Path(p).is_absolute() and '..' not in Path(p).parts for p in files)
                and {p for p in files if p.endswith('.json')}==
                {'manifest.json','bench.json','checker_inputs.json','runtime.json','config.json'},'Unexpected data')
        archive.extractall(tmp)
        sys.path.insert(0,str(tmp))
        import form
        rows,config=form.verify()
        tokenizer=form.old.load_tokenizer(run.prev.server.host.HOT/'models/gpt-oss-120b')
        paths=[parent/'judgments'/h for k,v,h in read(parent/'freeze.json')['schedule'] if v=='roles']
        paths.extend(parent/'review/judgments'/h for h in read(parent/'review/freeze.json')['schedule'])
        lookup={digest(read(p/'request.json')['request']):p for p in paths}
        sent=set()

        class Offline:
            def __init__(self,host,port,timeout):
                require(host=='127.0.0.1','Non-local request')

            def request(self,method,route,body,headers):
                require(method=='POST' and route=='/v1/chat/completions','Invalid protocol')
                key=digest(json.loads(body))
                self.path=lookup[key]
                sent.add(key)

            def getresponse(self):
                result=io.BytesIO((self.path/'raw.json').read_bytes())
                result.status=200
                return result

            def close(self):
                pass

        panels={'existing':read(parent/'review/panel.json'),'native':read(parent/'template/publish.json')['panel']}
        records={}
        for k,p in panels.items():
            for a in dict.fromkeys(g['arm'] for g in p['groups']):
                submissions=[dict(id=rows[g['i']-1]['id'],diagnostics=[p['jobs'][i]['diagnosis'] for i in g['keys']])
                             for g in p['groups'] if g['arm']==a]
                f=tmp/'in.json'
                form.save(f,submissions)
                args=argparse.Namespace(weights=None,out=tmp/(k+a),submissions=f,port=18083,
                                        form='native' if k=='native' else 'free')
                with patch.object(form.old,'load_tokenizer',lambda _:tokenizer), \
                     patch.object(form.old.http.client,'HTTPConnection',Offline),redirect_stdout(io.StringIO()):
                    form.infer(args,rows,config)
                records[k,a]=read(args.out/'grades.json')
        require(sent==lookup.keys() and len(sent)==len(paths),'Changed requests')
        # Strong verdicts are never a dependency of the command above.
        reports=read(parent/'score/summary.json')
        cal=read(parent/'calibration/summary.json')['results']
        count=0
        for (k,a),grades in records.items():
            for method,g in grades.items():
                totals=cal[k]['totals'] if method=='calibrated' else reports[k]['totals'][method]
                require(g['totals']['submission']['all_published']==totals[a]['all_published'],
                        'Different score: '+k+' '+a+' '+method)
                count+=1
        require(count==60,'Missing methods')
        audit={}
        references=read(parent/'reference.json')
        votes=read(parent/'review/rulings.json')
        for name,panel in panels.items():
            refs={j:form.old.unpack(rows,panel,references[name][j]) for j in ['judge1','judge2']}
            audit[name]=form.agreement(dict(votes[name],**refs))
        run.write(folder/'verified.json',dict(archive=sha(zipfile),matched_totals=count,
                    distinct_requests=len(sent),live_inference=False,source='raw 120B token receipts',
                    agreement=audit))


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action',choices=['score','confirm-score'])
    ap.add_argument('--attempt',type=int,default=5)
    ap.add_argument('--sha',required=True)
    a=ap.parse_args()
    path,on13,guard=run.prev.model.host()
    parent=path.parent/run.NAME
    out=parent/'portable'
    bundle=out/'fixed33-form-local.zip'
    require(not on13 and sha(bundle)==a.sha,'Different release')
    signature=digest([a.sha,sha(__file__)])
    run.prev.runner.detached(out,a.attempt,signature,lambda f:check(parent,bundle,f),
                             a.action=='confirm-score',check_host=guard)


if __name__=='__main__':
    main()
