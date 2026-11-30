"""Frozen-baseline small pilot of an optional, blind second opinion on final answers."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import time
from unittest.mock import patch

import httpx

from scripts import pilot_optional_knowledge as policy
from scripts import run_bm25f_retrieval as archive
from scripts import run_construction_quality_pilot as wire
from scripts import run_structured_final as native
from scripts import score_final_exam_reference as paired

vr, final, node = native.vr, native.final, native.node
OUT = archive.BASE / 'blind_supplement_pilot'
SOURCE = native.OUT
ARMS = ('empty', *policy.ARMS)
SALT = 'optional-independent-challenge-20261130'
CHALLENGE = """Independently check the final results the problem requests. An earlier blind review accepted this solution. Use any historical material as a lead. Work out a decisive test on the present problem, such as a substitution, a limiting case, an independent derivation, or the value of the requested quantity. Allow equivalent expressions and alternative valid solutions. Report an error only if the submitted final result fails your test. If a requested result is absent, identify it and quote the submission's actual conclusion. Return the finding, a verbatim quote from the submission, the requested result, and your self-contained check. When no error is demonstrated return no_error with empty evidence fields."""
CONFIRM = """Independently decide whether the proposed objection establishes that the student's final answer to a requested result is wrong or missing. Work from the problem, public context and submission. Check the proposed physics and any approximations or equivalent forms. Return upheld only if you can demonstrate the discrepancy on this problem. Give the decisive reason in one or two sentences."""
def schema(field, choices, texts):
    properties = {field: {'type': 'string', 'enum': choices}}
    properties.update({k: {'type':'string'} for k in texts})
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)

CHECK = schema('finding', ['error', 'no_error'], ['quote', 'requested_result', 'check'])
VETO = schema('decision', ['upheld', 'unproven'], ['reason'])
# This is only a positive screen for this small pilot's model-visible payloads.
SENSITIVE = re.compile(r'\b(?:weapons?|warheads?|missiles?|torpedoes?|ammunition|firearms?|'
                       r'machine guns?|shotguns?|rifles?|snipers?|mortars?|artillery|cannons?|howitzers?|'
                       r'bombs?|bombers?|grenades?|bullets?|railguns?|warplanes?|fighter jets?|'
                       r'combat|armou?r.piercing|firing range|launchers?)\b|武器|枪弹|炸弹|导弹|鱼雷|火炮', re.I)


def source_path(sid, arm):
    return SOURCE/'formal'/arm/vr.digest(sid)[:24]/'result.json'


def frozen(path, files):
    final.require(vr.sha(path) == files[str(path)], 'Unregistered archived file: '+str(path))
    return vr.read(path)


def packet(row, arm, files):
    path = source_path(row['id'], arm)
    rec = frozen(path, files)
    final.require(rec['arm'] == arm and rec['id'] == row['id'], 'Wrong historical output')
    req = path.parent/'check/request.json'
    if not req.exists():
        final.require(rec['status'] != 'complete', 'Missing archived CHECK')
        return [], None
    messages = frozen(req, files)['request']['messages']
    original = json.JSONDecoder().raw_decode(messages[1]['content'])[0]
    final.require(all(original[k] == row[k] for k in ('question','prediction','context')), 'Wrong original answer')
    payload = json.JSONDecoder().raw_decode(messages[-1]['content'])[0]
    materials = payload['Reference material']
    final.require(payload['stage']=='CHECK' and
                  [m['id'] for m in materials] == rec['retrieval']['provided_complete_ids'], 'Delivery changed')
    final.require(all(set(m)=={'id','title','text'} for m in materials), 'Unexpected material fields')
    return materials, vr.sha(req)


def prepared():
    root = SOURCE
    receipt = vr.read(archive.BASE/'step_formal/label_only_release.json')
    final.require(vr.sha(root/'metrics.json') == receipt['final']['metrics_sha256'], 'Frozen release changed')
    files = vr.read(root/'metrics.json')['files']
    config = vr.read(root/'plan.json')['configuration']
    for name in ('inputs','labels_private'):
        final.require(vr.sha(root/(name+'.json')) == config['released_files'][name], 'Different benchmark')
    labels = vr.read(root/'labels_private.json')
    rows = final.eligible_inputs(vr.read(root/'inputs.json'), config)
    fp = archive.family.original.RESULTS/archive.family.FAMILIES
    final.require(vr.sha(fp) == archive.family.FAMILIES_SHA, 'Family freeze changed')
    fam = {q:g['id'] for g in vr.read(fp)['components'] for q in g['members']}
    used = {fam[sid] for sid in vr.read(archive.OUT/'cohort.json')['final_structured']}
    selected = {'dev':[], 'confirm':[]}
    refs = {}
    for split, count in [('dev', 16),('confirm', 40)]:
        for row in sorted(rows, key=lambda r:vr.digest([SALT, r['id']])):
            sid = row['id']
            if fam[sid] in used or labels[sid]['verdict'] != ('incorrect','correct')[len(selected[split])%2]:
                continue
            if SENSITIVE.search(wire.compact(row)):
                continue
            banks = {arm:packet(row,arm,files) for arm in policy.ARMS}
            if any(SENSITIVE.search(wire.compact(m)) for m,_ in banks.values()):
                continue
            pure = frozen(source_path(sid,'pure'), files)
            final.require(policy.verdict(pure) in ('correct','incorrect'), 'Unavailable protected baseline')
            selected[split].append(sid)
            used.add(fam[sid])
            refs[sid] = dict(family=fam[sid], row_sha256=vr.digest(row), pure_sha256=vr.sha(source_path(sid,'pure')),
                             checks={k:h for k,(_,h) in banks.items()})
            if len(selected[split]) == count:
                break
        final.require(len(selected[split]) == count, 'Insufficient disjoint eligible families')
    design = dict(salt=SALT, cohorts=selected, sources=refs, archive_sha256=vr.sha(root/'metrics.json'),
                  code_sha256=vr.sha(Path(__file__)), model=wire.MODEL, date=node.CHECK_DATE,
                  challenge=CHALLENGE, confirmation=CONFIRM, challenge_schema=CHECK, confirmation_schema=VETO,
                  challenge_tokens=6144, confirmation_tokens=4096, arms=list(ARMS), protected='pure incorrect',
                  modes=['direct','confirmed'], positive_class='incorrect', no_result='keep frozen pure',
                  selection='On dev maximize worst arm F1 gain vs pure, then mean gain vs empty, prefer direct on ties. Report selected readout once on confirm and all dev alternatives.',
                  paper_claim='Exploratory subsets of a previously scored benchmark. No tuning on confirm.')
    final.immutable(OUT/'design.json', design)
    return design


def question(row):
    return {k:row[k] for k in ('question','context','prediction')}


def anchored(out, row):
    return (out.get('finding') == 'error' and bool(out['quote'].strip()) and out['quote'] in row['prediction']
            and bool(out['requested_result'].strip()) and bool(out['check'].strip()))


def jobs():
    design = vr.read(OUT/'design.json')
    final.require(vr.sha(Path(__file__)) == design['code_sha256'] and vr.sha(SOURCE/'metrics.json') ==
                  design['archive_sha256'], 'Pilot code or approved input changed')
    rows = {r['id']:r for r in vr.read(SOURCE/'inputs.json')}
    files = vr.read(SOURCE/'metrics.json')['files']
    for split, ids in design['cohorts'].items():
        for sid in ids:
            row, ref = rows[sid], design['sources'][sid]
            final.require(vr.digest(row)==ref['row_sha256'] and vr.sha(source_path(sid,'pure'))==ref['pure_sha256'],
                          'Sample changed')
            if policy.verdict(vr.read(source_path(sid,'pure'))) != 'correct':
                continue
            for arm in ARMS:
                materials, digest = ([], None) if arm=='empty' else packet(row,arm,files)
                if arm != 'empty':
                    final.require(digest == ref['checks'][arm], 'Different historical packet')
                data = dict(question(row), historical_material=materials)
                final.require(not SENSITIVE.search(wire.compact(data)), 'Restricted input')
                body = wire.make_body(CHALLENGE,data,CHECK,design['challenge_tokens'])
                yield split, sid, arm, row, body


def validate(data, spec):
    final.require(set(data)==set(spec['properties']), 'Invalid response fields')
    for key, expected in spec['properties'].items():
        final.require(isinstance(data[key],str) and ('enum' not in expected or data[key] in expected['enum']),
                      'Invalid structured result')


def process(folder, row, body, client, url, tok):
    def call(payload, spec):
        key = vr.digest(payload)
        wire.one(folder,(key,payload),client,url,tok,lambda d:validate(d,spec),OUT/'STOP')
        result = vr.read(folder/'items'/key/'result.json')
        return key, result.get('output',{})
    key, found = call(body,CHECK)
    confirmation = None
    if anchored(found,row):
        data = dict(question(row), proposed_objection=found)
        proposal = wire.make_body(CONFIRM,data,VETO,4096)
        confirmation, _ = call(proposal,VETO)
    return dict(challenge=key, confirmation=confirmation)


def worker(slot):
    node.node()
    folder = OUT/f'worker{slot}'
    folder.mkdir(exist_ok=True)
    signature = vr.sha(OUT/'design.json')
    with final.base.r.run_lock(folder/'active.lock'):
        final.base.runtime.wait_detached(folder,signature)
        # Keep a question on one worker so empty packets and identical objections share one actual response.
        groups = {}
        for split,sid,arm,row,body in jobs():
            if int(vr.digest(sid)[:8],16)%2 == slot:
                groups.setdefault(sid,[]).append((arm,row,body))
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(node.host.HOT/'models/gpt-oss-120b',local_files_only=True)
        def run_one(sid, client, url):
            records = {}
            for arm,row,body in groups[sid]:
                records[arm] = process(folder,row,body,client,url,tok)
            final.immutable(folder/'bindings'/(sid+'.json'),records)
        with patch.object(wire,'DATE',node.CHECK_DATE), httpx.Client(trust_env=False) as client:
            pending = []
            for sid in groups:
                try:
                    run_one(sid,client,'')
                except wire.MissingResponse:
                    pending.append(sid)
            if pending:
                while True:
                    final.require(not (OUT/'STOP').exists(), 'Stop requested')
                    snap = node.host.resources()
                    indices=(4,5) if slot==0 else (7,6)
                    gpu = next((g for g in indices if node.host.idle_card(dict(snap,gpus=[v for v in snap['gpus'] if int(v[0])==g]))),None)
                    if gpu is not None:
                        break
                    vr.atomic(folder/'progress.json',dict(state='waiting_for_available_gpu',candidates=indices,pending=len(pending)))
                    time.sleep(20)
                port = 18344+slot
                plan = dict(configuration_sha256=signature,configuration=dict(api_base=f'http://127.0.0.1:{port}/v1',
                                                                              fixed_harmony_date=node.CHECK_DATE))
                with patch.object(native,'OUT',folder),patch.object(native,'PORT',port),native.service(plan,gpu),ThreadPoolExecutor(max_workers=4) as pool:
                    list(pool.map(lambda sid:run_one(sid,client,plan['configuration']['api_base']),pending))
        final.immutable(folder/'complete.json',dict(questions=len(groups),design_sha256=signature))


def metrics(labels, predicted):
    tp=sum(a==b=='incorrect' for a,b in zip(labels,predicted))
    fp=sum(a=='correct' and b=='incorrect' for a,b in zip(labels,predicted))
    fn=labels.count('incorrect')-tp
    return dict(TP=tp,FP=fp,FN=fn,TN=labels.count('correct')-fp,
                precision=tp/(tp+fp) if tp+fp else 0, recall=tp/(tp+fn),f1=2*tp/(2*tp+fp+fn))


def score():
    design = vr.read(OUT/'design.json')
    for slot in range(2):
        final.require(vr.read(OUT/f'worker{slot}/complete.json')['design_sha256']==vr.sha(OUT/'design.json'),
                      'Worker incomplete')
    labels = vr.read(SOURCE/'labels_private.json')
    results, choice = {}, None
    for split in ('dev','confirm'):
        ids = design['cohorts'][split]
        gold = [labels[s]['verdict'] for s in ids]
        base = [policy.verdict(vr.read(source_path(s,'pure'))) for s in ids]
        output = {'pure':metrics(gold,base)}
        vectors = {}
        for mode in (design['modes'] if split=='dev' else [choice]):
            for arm in ARMS:
                vector = list(base)
                for i,sid in enumerate(ids):
                    if base[i] != 'correct':
                        continue
                    slot = int(vr.digest(sid)[:8],16)%2
                    folder = OUT/f'worker{slot}'
                    b = vr.read(folder/'bindings'/(sid+'.json'))[arm]
                    if b['confirmation'] and (mode=='direct' or vr.read(folder/'items'/b['confirmation']/'result.json').get('output',{}).get('decision')=='upheld'):
                        vector[i]='incorrect'
                vectors[mode,arm] = vector
                item = metrics(gold,vector)
                def terms(verdicts):
                    return [paired.f1_terms(label,prediction) for label,prediction in zip(gold,verdicts)]
                for name,control in [('pure',base),('empty',vectors[mode,'empty'])]:
                    left,right=terms(control),terms(vector)
                    item[name]=dict(paired.exact_swap(left,right),bootstrap=paired.bootstrap(gold,left,right))
                output[mode+'/'+arm]=item
        if split=='dev':
            def rank(mode):
                f=[output[mode+'/'+a]['f1'] for a in policy.ARMS]
                return min(f)-output['pure']['f1'],sum(f)/len(f)-output[mode+'/empty']['f1'],mode=='direct'
            choice=max(design['modes'],key=rank)
            final.immutable(OUT/'selection.json',dict(mode=choice,development=output,design_sha256=vr.sha(OUT/'design.json')))
        results[split]=output
    counts={}
    for slot in range(2):
        for path in (OUT/f'worker{slot}/items').glob('*/result.json'):
            stage='challenge' if vr.read(path.parent/'request.json')['messages'][0]['content']==CHALLENGE else 'confirmation'
            key=stage+'/'+vr.read(path)['state']
            counts[key]=counts.get(key,0)+1
    final.immutable(OUT/'results.json',dict(selected=choice,splits=results,actual_calls=counts,design_sha256=vr.sha(OUT/'design.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['prepare','run','confirm','score'])
    parser.add_argument('--slot',type=int,choices=[0,1],default=0)
    args=parser.parse_args()
    if args.action=='prepare':
        prepared()
    elif args.action=='confirm':
        node.confirm(OUT/f'worker{args.slot}',vr.sha(OUT/'design.json'))
    elif args.action=='run':
        worker(args.slot)
    else:
        score()
