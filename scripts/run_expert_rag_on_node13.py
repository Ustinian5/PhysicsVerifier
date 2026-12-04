"""Shared transport imported by the independent node13 verifier worker."""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
import time
import httpx
from cryptography.fernet import Fernet
from scripts import run_node14_final_pilot as host

# The calling study sets its evidence and exchange directories.
NODE13: Path
NODE14: Path
REQUESTS: Path
RESPONSES: Path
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


if __name__ == "__main__":
    raise SystemExit("The experiment is archived. See experiments/archive/gold-validity-20261204/README.md.")
