"""Rebuild and run one preselected replication, with references outside the checker."""
import argparse
import socket
import json
import httpx

from scripts import expert_skill_transfer_study as study
from scripts import run_expert_skill_single_pass_node13 as node
from scripts import run_bench_reannotation as teacher
from scripts.timed_retrieval_runtime import detached

base, server = study.base, node.server
read, digest, sha = base.read, base.digest, base.sha
write, require = base.transport.immutable, server.require
DESIGN = study.DESIGN
NAME = 'fresh-operations'
INPUT_SHA = '83345abf71f6122991e12ec37999dd0ebe346a7faac781d962f70e2e11d27a36'
SHORT = [21,22,38,76,105,116,181,212,236,244,246,294,372,390,441]


def scope(results, out):
    pool = read(out.parent/'confirmation_pool_screen.json')
    for name, signature in pool['inputs'].items():
        require(sha(results/name)==signature, 'Changed source file: '+name)
    source = results/'corrected/source_screen'
    split = read(source/'split.json')
    components = {m:c['id'] for c in read(source/'family_components.json')['components'] for m in c['members']}
    used = {components[x['id']] for x in split['build']}
    reserve = {x['id']:x['question'] for x in split['reserve']}
    balanced = results/'aligned_old99/final_revision_balanced'
    answers = {x['id']:x for x in read(balanced/'inputs.json')}
    candidates = {x['id']:x for x in read(balanced/'candidates.json')}
    previous = (read(results/'aligned_old99/evaluation/inputs.json') + read(balanced/'pilot_inputs.json')
                + read(results/'hipho_overlap_audit.json')['question_references'])
    screen = base.FamilyScreen(previous)
    refs = {x['id']:x['variants'] for x in read(source/'references_private.json')['references']}
    labeled, records = [], []
    for number in SHORT:
        spec = pool['survivors'][number]
        sid, source_id = spec['id'], spec['source_id']
        component = components[source_id]
        row = answers[sid]
        ref = refs[source_id]
        require(component==spec['component'] and component not in used, 'Family collision')
        used.add(component)
        require(row['question']==reserve[source_id] and candidates[sid]['generation_status']=='complete'
                and row['prediction']==candidates[sid]['prediction'], 'Wrong 30B answer')
        require(len(ref)==1 or (number==441 and len(ref)==2 and ref[1]['value']==['\\boxed{'+ref[0]['value'][0]+'}']),
                'Ambiguous reference')
        item = dict(row,answer=json.dumps(ref[0]['value'],ensure_ascii=False))
        require(not screen.matches(item), 'Previous benchmark or HiPhO overlap')
        labeled.append(item)
        records.append(dict(number=number,**spec,submission=digest(row)))
    write(out/'annotation_inputs.json', labeled)
    require(sha(out/'annotation_inputs.json')==INPUT_SHA,'Changed annotation population')
    write(DESIGN/'fresh_scope.json',dict(papers=records,inputs=pool['inputs'],population=INPUT_SHA,
          pool=sha(out.parent/'confirmation_pool_screen.json'),registration=sha(DESIGN/'fresh_registration.md')))


def reference(item, final, exclusions):
    sid, answer = item['id'], item['prediction']
    row = {k:item[k] for k in ('id','question','context','prediction')}
    row.update(roots=[],gt=[],unresolved=[])
    require(set(exclusions) <= {e['root_id'] for e in final['errors']}, 'Unknown exclusion')
    for error in final['errors']:
        rid, quote = error['root_id'], error['quote']
        if rid in exclusions:
            require(exclusions[rid].strip(), 'Missing exclusion basis')
            continue
        start = answer.find(quote)
        require(bool(quote) and start>=0, 'Unverified reference quote')
        record = dict(error_id=sid+'/'+rid,error_text=error['claim'],answer_quote=quote,
                      start_char=start,end_char=start+len(quote),span_valid=True,
                      paragraph_index=-1,paragraph_valid=False)
        if error['status']=='unresolved':
            row['unresolved'].append(record)
            continue
        require(error['status']=='confirmed','Unknown root state')
        row['gt'].append(record)
        row['roots'].append({k:error[k] for k in ('root_id','claim','reason','correct_relation','premises','quote')})
    return row


def materialize(results, out):
    scope(results,out)
    folder = out/'annotation'
    require(read(folder/'inputs.json')==read(out/'annotation_inputs.json'), 'Wrong annotation inputs')
    examples = study.historical_examples(results)
    operations = {key:val for (_,key),val in study.verified_operations(results).items()}
    originals = read(DESIGN/'operation_inputs.json')
    review = read(DESIGN/'fresh_review.json')
    packets, evidence = [], {}
    for number, item in zip(SHORT,read(folder/'inputs.json'),strict=True):
        sid = item['id']
        for stage in teacher.STAGES:
            previous = teacher.previous_annotations(folder,stage,sid)
            saved = teacher.validate_saved(folder,stage,item,previous)
        evidence[sid] = saved['response_record_sha256']
        plan = review[str(number)]
        if not plan['pairs']:
            require(plan['reason'], 'Missing screening reason')
            continue
        row = reference(item,saved['annotation'],plan.get('exclusions',{}))
        cards, designated = [], set()
        for pair in plan['pairs']:
            key = pair['skill']
            require(digest(originals[key])==key and pair['roots'] and
                    set(pair['roots']) <= {r['root_id'] for r in row['roots']},'Invalid pairing')
            card = dict(originals[key],example_from_another_problem=examples[key])
            if pair['calculation']:
                card['calculation'] = operations[key]
            require(card not in cards, 'Repeated card')
            cards.append(card)
            designated.update(pair['roots'])
        packets.append(dict(row=row,cards=cards,designated=sorted(designated)))
    write(out/'bundle.json',dict(papers=packets,final_receipts=evidence))


def prepare(out, register=False):
    archive = read(DESIGN/'pooled-operations.json')
    config = read(base.DESIGN/'protocol.json')
    prompt = (DESIGN/'applications.txt').read_text().strip()
    require(sha(base.DESIGN/'protocol.json')==archive['protocol'] and
            digest(base.judge.contract())==archive['judge'], 'Protocol drift')
    requests, designated, rows = {}, {}, []
    for i,entry in enumerate(read(out/'bundle.json')['papers']):
        row = entry['row']
        sid = row['id']
        require(sid not in designated and entry['cards'] and entry['designated'], 'Duplicate or empty paper')
        rows.append(row)
        designated[sid] = entry['designated']
        visible = {k:row[k] for k in ('question','context','prediction')}
        for arm in (base.ARMS if i%2==0 else reversed(base.ARMS)):
            cards = entry['cards'] if arm=='skill' else []
            requests[sid,arm] = study.requests_for('claims',config,prompt,visible,cards)
    stamp = dict(study=NAME,order=[list(k) for k in requests],reference_digest=digest(rows),
                 active_roots=sum(len(row['gt']) for row in rows),designated=digest(designated),
                 requests=digest([[*k,digest(v)] for k,v in requests.items()]),bundle=sha(out/'bundle.json'),
                 protocol=archive['protocol'],judge=archive['judge'],
                 design={name:sha(DESIGN/name) for name in ('fresh_registration.md','fresh_scope.json',
                         'fresh_review.json','applications.txt','pooled-operations.json')})
    if register:
        write(DESIGN/(NAME+'.json'),stamp)
    require(stamp==read(DESIGN/(NAME+'.json')), 'Frozen request mismatch')
    for (sid,arm),body in requests.items():
        write(out/'requests'/arm/(sid+'.json'),body)
    write(out/'freeze.json',stamp)
    return (out,requests,designated), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('scope','register','run','confirm','replay'))
    parser.add_argument('--attempt',type=int,default=1)
    args = parser.parse_args()
    local = args.action in ('scope','register')
    on13 = socket.gethostname().split('.')[0]=='node13'
    if local:
        results = base.cohort.PROJECT/'results/qwen30b_step_verifier'
    else:
        check = node.check_host if on13 else server.node
        check()
        results = node.RUNS/'skill_transfer_inputs' if on13 else server.host.HOT/'results/qwen30b_step_verifier'
    out = results/'english_blind_verifier'/study.AREA/NAME
    if args.action=='scope':
        return scope(results,out)
    if args.action=='register':
        materialize(results,out)
    batch, rows = prepare(out,args.action=='register')
    if local:
        return
    def measure(endpoint, tokenizer=None, client=None):
        return base.measure(results,endpoint=endpoint,tokenizer=tokenizer,client=client,
                            prepared=batch,independent_rows=rows)
    serve_batch(args,out,measure,on13,check)


def serve_batch(args,out,measure,on13,check):
    signature = sha(out/'freeze.json')
    def run(folder):
        if (out/'readout.json').exists():
            endpoint = 'http://127.0.0.1:'+('18253' if on13 else '18083')+'/v1'
            require(measure(endpoint)==read(out/'readout.json'),'Replay mismatch')
            write(folder/'replay.json',dict(result=sha(out/'readout.json'),freeze=signature))
            return
        require(args.action=='run', 'Missing original readout')
        from transformers import AutoTokenizer
        snapshot = server.host.resources()
        if not on13:
            snapshot['gpus'] = [g for g in snapshot['gpus'] if int(g[0]) in (4,5,6,7)]
        card = server.host.idle_card(snapshot)
        require(card is not None,'No idle GPU')
        params = (folder,int(card[0]),out/'STOP',signature)
        if on13:
            model, script, protocol, proof = node.launcher()
            service = server.serve_verified_card(*params,model=protocol['model'],date=protocol['fixed_harmony_date'],
                    script=script,project=base.cohort.PROJECT,locks=node.RUNS,
                    cache=node.HOT/'physicsverifier_cache/oss120b_corrected',extra_env={},proof=proof)
        else:
            model = server.host.HOT/'models/gpt-oss-120b'
            service = server.service(*params)
        tokenizer = AutoTokenizer.from_pretrained(model,local_files_only=True)
        with service as url, httpx.Client(trust_env=False) as client:
            measure(url,tokenizer,client)
        require(measure(url)==read(out/'readout.json'), 'Replay mismatch')
        write(folder/'replay.json',dict(result=sha(out/'readout.json'),freeze=signature))
    detached(out,args.attempt,signature,run,args.action=='confirm',check_host=check)


if __name__=='__main__':
    main()
