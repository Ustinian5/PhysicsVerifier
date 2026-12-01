"""Run the frozen expert-RAG pilot using node13 inference and node14's original evidence."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import shlex
import socket
import subprocess
import sys
import time
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from cryptography.fernet import Fernet

from scripts import run_node14_final_pilot as host

NODE13 = Path('/data2/visitor/huhengyuan/physicsverifier_results/expert_rag_development')
NODE14 = host.HOT/'results/qwen30b_step_verifier/english_blind_verifier/expert_rag_development'
REQUESTS = Path('/slow_share2/zengzheni/PhysicsVerifier-huhengyuan/expert_rag_20261201')
RESPONSES = Path('/slow_share2/huhengyuan/physicsverifier_results/qwen30b_step_verifier/expert_rag_node13')
REPO13 = Path('/home/visitor/huhengyuan/PhysicsVerifier')
ENV13 = Path('/home/visitor/huhengyuan/envs/physicsverifier')
PORT = 18253
BASE = f'http://127.0.0.1:{PORT}'
CHAT = BASE+'/v1/chat/completions'
read, require = host.vr.read, host.require


def pack(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode()


def signed(body):
    return hashlib.sha256(httpx.Request('POST',CHAT,json=body).content).hexdigest()


class Exchange:
    """Each identity writes only its own directory. Shared files contain authenticated ciphertext."""
    def __init__(self, folder, attempt):
        self.key = Fernet((folder/'transport.key').read_bytes())
        self.manifest = read(folder/'manifest.json')
        self.design = self.manifest['design']
        self.attempt = attempt

    def get(self, path):
        value = json.loads(self.key.decrypt(path.read_bytes()))
        require(value['design']==self.design and value['name']==path.name, 'Mismatched transfer receipt')
        return value['value']

    def put(self, path, value):
        if path.is_file():
            require(self.get(path)==value, 'Conflicting transfer receipt')
            return
        body = self.key.encrypt(pack(dict(design=self.design, name=path.name, value=value)))
        tmp = path.with_name('.'+path.name+'.'+str(os.getpid()))
        tmp.write_bytes(body)
        tmp.chmod(0o644)
        tmp.replace(path)

    def terminal(self, directory):
        return directory/f'terminal-{self.attempt}.bin'

    def post(self, url, *, json, timeout):
        require(url==CHAT, 'Only the frozen local service endpoint is permitted')
        key = signed(json)
        self.put(REQUESTS/('request-'+key+'.bin'), json)
        output = RESPONSES/('response-'+key+'.bin')
        # Cold startup and waiting for a free card are outside the model request budget.
        # The worker starts only after this actual request is present.
        ready = RESPONSES/f'ready-{self.attempt}.bin'
        while not ready.is_file() and not output.is_file():
            require(not (NODE14/'STOP').exists(), 'Study stopped')
            terminal = self.terminal(RESPONSES)
            if terminal.exists():
                raise RuntimeError('node13 startup failed: '+str(self.get(terminal)))
            time.sleep(2)
        seconds = timeout.read if isinstance(timeout,httpx.Timeout) else timeout
        deadline = time.monotonic()+seconds
        while not output.is_file():
            terminal = self.terminal(RESPONSES)
            if terminal.exists():
                raise RuntimeError('node13 worker exited: '+str(self.get(terminal)))
            require(time.monotonic()<deadline, 'Frozen request deadline expired on node13')
            time.sleep(1)
        record = self.get(output)
        return httpx.Response(record['status'], content=record['text'].encode(),
                              request=httpx.Request('POST', url))


def bind_checkpoint_cache(folder, directory):
    """Bind a read-only physical copy to the exact original 26-file checkpoint."""
    manifest = read(folder/'manifest.json')
    require(socket.gethostname().split('.')[0]=='node13' and directory.is_absolute() and
            directory != Path(manifest['model']), 'Expected a separate node13-readable checkpoint')
    weights = manifest['weights']
    require(set(weights)=={p.name for p in directory.iterdir()}, 'Cached checkpoint file inventory differs')
    stats = {}
    for name, original in weights.items():
        path=directory/name
        st=path.stat()
        require(path.is_file() and st.st_size==original['bytes'] and host.vr.sha(path)==original['sha256'] and
                path.stat().st_mtime_ns==st.st_mtime_ns, 'Invalid cached checkpoint file: '+name)
        stats[name]=dict(bytes=st.st_size,mtime_ns=st.st_mtime_ns)
    worker='scripts/run_expert_rag_on_node13.py'
    host.final.immutable(folder/'checkpoint_cache.json',dict(model=manifest['model'],directory=str(directory),
        manifest=host.vr.sha(folder/'manifest.json'),weights=weights,auditor_weight_stat_snapshot=stats,
        previous_worker_sha256=manifest['files'][worker],worker_sha256=host.vr.sha(REPO13/worker)))


def validate_worker(folder, manifest):
    require(Path(sys.prefix)==ENV13 and socket.gethostname().split('.')[0]=='node13', 'Wrong node or conda prefix')
    require(manifest['port']==PORT and manifest['date']=='2026-11-03' and
            manifest['model']=='/slow_share/jinjianhan/models/gpt-oss-120b', 'Unexpected model configuration')
    require(all(importlib.metadata.version(k)==v for k,v in manifest['versions'].items()), 'Inference software drift')
    files = dict(manifest['files'])
    cache_path = folder/'checkpoint_cache.json'
    cache = read(cache_path) if cache_path.is_file() else None
    if cache:
        require(cache['manifest']==host.vr.sha(folder/'manifest.json') and cache['weights']==manifest['weights'] and
                cache['model']==manifest['model'], 'Cached checkpoint belongs to a different study or model')
        name = 'scripts/run_expert_rag_on_node13.py'
        require(files.get(name)==cache['previous_worker_sha256'], 'Previous worker identity changed')
        files[name]=cache['worker_sha256']
    for name, value in files.items():
        require(host.vr.sha(REPO13/name)==value, 'Launcher or parser changed: '+name)
    from vllm.reasoning import ReasoningParserManager
    from rule_framework.vllm_final_reasoning import VerifierFinalReasoning
    require(ReasoningParserManager.get_reasoning_parser('pv_final_harmony') is VerifierFinalReasoning,
            'The frozen parser and its token definitions must load before GPU startup')
    proof = read(folder/'weights_verified.json')
    require(proof['manifest']==host.vr.sha(folder/'manifest.json') and
            set(proof['stats'])==set(manifest['weights']), 'Missing full checkpoint hash verification')
    directory = Path(cache['directory'] if cache else manifest['model'])
    stats = {n:(v['bytes'],v['mtime_ns']) for n,v in cache['auditor_weight_stat_snapshot'].items()} if cache else proof['stats']
    require(set(stats)==set(manifest['weights']), 'Incomplete checkpoint stat inventory')
    for name, (size, mtime) in stats.items():
        st = (directory/name).stat()
        require((st.st_size,st.st_mtime_ns)==(size,mtime), 'Checkpoint changed since verification')
    return cache


def validate_body(manifest, body):
    require(body['model']==manifest['model'] and body['temperature']==0 and body['top_p']==1
            and body['reasoning_effort']=='medium' and body['stream'] is False
            and body['return_token_ids'] is True and not body.get('tools'), 'Unexpected inference parameters')
    first = body['messages'][0]
    require(first['role']=='system' and hashlib.sha256(first['content'].encode()).hexdigest()
            in manifest['systems'], 'Unexpected inference stage')


def worker(exchange, work):
    checkpoint=validate_worker(NODE13, exchange.manifest)
    while True:
        if exchange.terminal(REQUESTS).exists():
            return
        pending = next((p for p in sorted(REQUESTS.glob('request-*.bin'))
                        if not (RESPONSES/p.name.replace('request-', 'response-', 1)).exists()), None)
        if pending is not None:
            body = exchange.get(pending)
            require(pending.name=='request-'+signed(body)+'.bin','Invalid initial request checksum')
            validate_body(exchange.manifest,body)
            break
        time.sleep(1)
    script = (REPO13/'scripts/start_oss120b_step_service.sh').read_text()
    if checkpoint:
        model=exchange.manifest['model']
        substitutions={
            f'root=Path({model!r})':f'root=Path({checkpoint["directory"]!r})',
            "probe=Path('/slow_share2/huhengyuan/physicsverifier_results/qwen30b_corpus/service/runtime_probe_auditor/manifest.json')":
                f'probe=Path({str(NODE13/"checkpoint_cache.json")!r})',
            '--model '+model+' --served-model-name':'--model '+shlex.quote(checkpoint['directory'])+' --served-model-name',
        }
        for before,after in substitutions.items():
            require(script.count(before)==1, 'Unexpected physical checkpoint launcher')
            script=script.replace(before,after)
    require(script.count('18083')==2 and script.count('--max-num-seqs 1 ')==1 and
            script.rstrip().endswith('--disable-log-requests'), 'Unknown base launcher')
    script = script.replace('18083',str(PORT)).replace('--max-num-seqs 1 ','--max-num-seqs 4 ').rstrip()
    plugin = REPO13/'rule_framework/vllm_final_reasoning.py'
    script += ' --structured-outputs-config '+shlex.quote('{"backend":"xgrammar","enable_in_reasoning":false}')
    script += ' --reasoning-parser-plugin '+shlex.quote(str(plugin))+' --reasoning-parser pv_final_harmony\n'
    app = work/'service'
    app.mkdir(exist_ok=True)
    cache = NODE13.parents[1]/'physicsverifier_cache/oss120b_corrected'
    with patch.object(host,'HOT',NODE13.parents[1]), patch.object(host,'PORT',PORT), ExitStack() as locks:
        lock = host.final.base.r.run_lock
        locks.enter_context(lock(NODE13.parent/f'organization_service_{PORT}.lock'))
        while True:
            if exchange.terminal(REQUESTS).exists():
                return
            snapshot = host.resources()
            for index in (4,5,2,3,6,7,0,1):
                card = host.idle_card(dict(snapshot,gpus=[v for v in snapshot['gpus'] if int(v[0])==index]))
                if card and not host.sockets(['-Hltn']):
                    break
            else:
                host.vr.atomic(work/'progress.json',dict(state='waiting_for_idle_gpu',unix=time.time()))
                time.sleep(5)
                continue
            break
        index, uuid = card
        locks.enter_context(lock(NODE13.parent/f'library_gpu_{index}.lock'))
        snapshot = host.resources()
        require(host.idle_card(dict(snapshot,gpus=[g for g in snapshot['gpus'] if g[1]==uuid]))==card,
                'GPU availability changed before launch')
        env = dict(os.environ, STEP_OSS_GPU_INDEX=index, STEP_OSS_GPU_UUID=uuid, STEP_OSS_RUN_ROOT=str(app),
                   STEP_OSS_CACHE_ROOT=str(cache), PV_HARMONY_DATE=exchange.manifest['date'])
        with (work/'service.log').open('ab') as log:
            proc = subprocess.Popen(['/bin/bash','-c',script],cwd=REPO13,env=env,start_new_session=True,
                                    stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        record = dict(pid=proc.pid,start=host.final.base.runtime.process_identity(proc.pid),gpu_uuid=uuid,
                      gpu_index=index,model=exchange.manifest['model'],port=PORT,configuration_sha256=exchange.design,
                      fixed_date=exchange.manifest['date'],preflight=snapshot)
        if checkpoint:
            record['checkpoint_cache_sha256']=host.vr.sha(NODE13/'checkpoint_cache.json')
        ready = False
        try:
            host.vr.atomic(work/'deployment.json',record)
            with httpx.Client(trust_env=False) as client:
                while not ready:
                    require(proc.poll() is None and not exchange.terminal(REQUESTS).exists(),
                            'Service exited or study finished before readiness')
                    if host.owned_listener(proc.pid):
                        try:
                            res = client.get(BASE+'/v1/models',timeout=5)
                            if res.is_success:
                                require([v['id'] for v in res.json()['data']]==[record['model']], 'Wrong served model')
                                require(read(app/'startup.json')['fixed_harmony_date']==record['fixed_date'],
                                        'Worker date differs from frozen study')
                                exchange.put(RESPONSES/f'ready-{exchange.attempt}.bin',
                                             dict(gpu_uuid=uuid,gpu_index=index,port=PORT))
                                ready = True
                        except httpx.TransportError:
                            pass
                    if not ready:
                        time.sleep(2)
                last = time.monotonic()
                processed = set()
                while not exchange.terminal(REQUESTS).exists():
                    require(proc.poll() is None, 'Service exited')
                    for path in sorted(REQUESTS.glob('request-*.bin')):
                        if path.name in processed:
                            continue
                        body = exchange.get(path)
                        code = signed(body)
                        require(path.name=='request-'+code+'.bin','Invalid request checksum')
                        validate_body(exchange.manifest,body)
                        output = RESPONSES/('response-'+code+'.bin')
                        if not output.exists():
                            local = NODE13/'calls'/code
                            local.mkdir(parents=True,exist_ok=True)
                            result = local/'response.json'
                            if not result.exists():
                                require(not (local/'sent.json').exists(), 'Interrupted call with uncertain delivery: '+code)
                                host.vr.atomic(local/'sent.json',dict(body=code,unix=time.time(),gpu_uuid=uuid))
                                response = client.post(CHAT,json=body,timeout=1200)
                                host.vr.atomic(result,dict(status=response.status_code,text=response.content.decode('utf-8')))
                            exchange.put(output,read(result))
                        processed.add(path.name)
                        last = time.monotonic()
                        host.vr.atomic(work/'progress.json',dict(state='inference',requests=len(processed),unix=time.time()))
                    require(time.monotonic()-last<180,'No further study requests; releasing the service')
                    time.sleep(1)
        finally:
            host.release(proc,record,work,ready,BASE)


def coordinate(exchange, work):
    from transformers import AutoTokenizer
    from scripts import pilot_expert_rag as p
    p.t.node.node()
    plan = read(p.OUT/'plan.json')
    require(exchange.design==p.sha(p.OUT/'plan.json') and plan['code']=={v.name:p.sha(v) for v in p.CODE}
            and plan['public']==p.sha(p.OUT/'public.json') and plan['routes']==p.sha(p.OUT/'routes.json')
            and plan['judge']==p.t.judge.contract() and all(p.sha(Path(k))==v for k,v in plan['inputs'].items()),
            'Frozen protocol or evidence changed')
    tokenizer = AutoTokenizer.from_pretrained(host.HOT/'models/gpt-oss-120b',local_files_only=True)
    ctx = SimpleNamespace(client=exchange,url=BASE+'/v1',tokenizer=tokenizer)
    with host.final.base.r.run_lock(p.OUT/'active.lock'), patch.object(p.t.wire,'DATE',p.t.node.CHECK_DATE), \
         patch.object(p.t,'OUT',p.OUT):
        require(not (p.OUT/'STOP').exists(), 'Study stopped')
        for stage in (p.generate,p.score):
            progress = dict(state=stage.__name__,inference_host='node13',port=PORT,unix=time.time())
            host.vr.atomic(work/'progress.json',progress)
            host.vr.atomic(p.OUT/'progress.json',progress)
            stage(ctx)
        host.vr.atomic(p.OUT/'progress.json',dict(state='scored',inference_host='node13',unix=time.time()))


def export_release(exchange, work):
    release = read(work/'release.json')
    deployment = read(work/'deployment.json')
    receipt = dict(host='node13',gpu=deployment['gpu_index'],gpu_uuid=deployment['gpu_uuid'],port=deployment['port'],
        fixed_harmony_date=deployment['fixed_date'],accepted=read(work/'disconnect_acceptance.json')['passed'],
        weights=read(NODE13/'weights_verified.json')['manifest'],
        worker_code=host.vr.sha(REPO13/'scripts/run_expert_rag_on_node13.py'),
        parser_dependency=host.vr.sha(REPO13/'rule_framework/rank_output.py'),
        release_sha256=host.vr.sha(work/'release.json'),gauges=release['gauges'],
        owned_gpu_pids=release['owned_gpu_pids'],session_workers=release['session_workers'],
        port_listeners=release['port_listeners'],released_unix=release['unix'])
    exchange.put(RESPONSES/f'node13-release-{exchange.attempt}.bin',receipt)


def verify(exchange):
    """Replay solely from evidence and reconcile every remote response with a frozen request."""
    from transformers import AutoTokenizer
    from scripts import pilot_expert_rag as p
    p.t.node.node()
    require(all(exchange.get(exchange.terminal(box))['state']=='complete' for box in (REQUESTS,RESPONSES)),
            'The coordinator and worker must finish before verification')
    release = exchange.get(RESPONSES/f'node13-release-{exchange.attempt}.bin')
    require(release['accepted'] and release['weights']==p.sha(p.OUT/'node13_handoff/manifest.json') and
            release['parser_dependency']==p.sha(host.ROOT/'rule_framework/rank_output.py') and
            release['port']==PORT and release['fixed_harmony_date']==p.t.node.CHECK_DATE and
            release['gauges'] and not any(release['gauges'].values()) and not release['owned_gpu_pids'] and
            not release['session_workers'] and not release['port_listeners'],'Incomplete release evidence')
    summaries = ('publication.json','decisions.json','details.json','results.json')
    before = {k:p.sha(p.OUT/k) for k in summaries}
    tok = AutoTokenizer.from_pretrained(host.HOT/'models/gpt-oss-120b',local_files_only=True)
    offline = SimpleNamespace(client=None,url='',tokenizer=tok)
    with host.final.base.r.run_lock(p.OUT/'active.lock'), patch.object(p.t.wire,'DATE',p.t.node.CHECK_DATE), \
         patch.object(p.t,'OUT',p.OUT):
        p.generate(offline)
        p.score(offline)
    require(before=={k:p.sha(p.OUT/k) for k in summaries},'Offline replay changed the publication or scores')
    archived, counts = {}, {}
    for stage in ('check','build','merge','blind_judge'):
        folder = p.OUT/stage/('judgments' if stage=='blind_judge' else 'items')
        counts[stage] = 0
        for raw in folder.glob('*/raw.json'):
            request = read(raw.parent/'request.json')
            body = request.get('request',request)
            key = p.digest(body)
            require(key not in archived,'Duplicate model request in original evidence')
            archived[key] = p.digest(read(raw))
            counts[stage] += 1
    transferred = {}
    for path in REQUESTS.glob('request-*.bin'):
        body = exchange.get(path)
        key = signed(body)
        require(path.name=='request-'+key+'.bin', 'Transferred HTTP request bytes differ')
        response = exchange.get(RESPONSES/('response-'+key+'.bin'))
        require(response['status']==200,'Unsuccessful HTTP response')
        decoded = json.loads(response['text'])
        require(decoded['model']==exchange.manifest['model'],'Response came from another model')
        transferred[p.digest(body)] = p.digest(decoded)
    require(transferred==archived and len(transferred)==len(list(REQUESTS.glob('request-*.bin')))
            ==len(list(RESPONSES.glob('response-*.bin'))),'Local and remote inference evidence differs')
    p.write(p.OUT/'node13_handoff/verification.json',dict(design=exchange.design,archive_hashes=before,
            offline_replay=True,new_requests=counts,unique_responses=len(transferred),release=release))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('run','confirm','verify'))
    cli.add_argument('--attempt',type=int,default=1)
    args = cli.parse_args()
    machine = socket.gethostname().split('.')[0]
    require(machine in ('node13','node14') and args.attempt>0, 'Unknown worker host or attempt')
    is_worker = machine=='node13'
    folder = NODE13 if is_worker else NODE14/'node13_handoff'
    work = folder/f'attempt-{args.attempt}'
    work.mkdir(parents=True,exist_ok=True)
    exchange = Exchange(folder,args.attempt)
    if args.action=='verify':
        require(not is_worker,'Run the verified replay on the original evidence node')
        return verify(exchange)
    if args.action=='confirm':
        ready = read(work/'disconnect_ready.json')
        require(ready['configuration_sha256']==exchange.design and time.time()-ready['unix']>=5
                and host.final.base.runtime.process_identity(ready['pid'])==ready['process_start'],
                'Detached process changed')
        host.vr.atomic(work/'disconnect_acceptance.json',dict(ready,passed=True,confirmed_unix=time.time()))
        return
    box = RESPONSES if is_worker else REQUESTS
    with host.final.base.r.run_lock(folder/'handoff.lock'):
        host.final.base.runtime.wait_detached(work,exchange.design)
        try:
            (worker if is_worker else coordinate)(exchange,work)
        except BaseException as exc:
            exchange.put(exchange.terminal(box),dict(state='failed',reason=str(exc)))
            raise
        if is_worker and (work/'release.json').exists():
            export_release(exchange,work)
        exchange.put(exchange.terminal(box),dict(state='complete'))
        host.vr.atomic(work/'complete.json',dict(unix=time.time(),configuration_sha256=exchange.design))


if __name__=='__main__':
    main()
