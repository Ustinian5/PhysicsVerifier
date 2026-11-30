"""Run the family-split step-transfer pilot with an equal-budget no-memory control on node14."""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
import fcntl
from pathlib import Path
import re
import time
from unittest.mock import patch

import httpx

from rule_framework import step_transfer as method
from rule_framework.flat_skill_rag import FlatMemory
from scripts import audit_step_transfer as audit, run_scoped_construction as historical
from scripts import run_step_line_judge as judge

p, old, OUT = audit.p, audit.old, audit.OUT
vr, write, require = audit.vr, audit.write, audit.require
node, wire, native = p.node, p.wire, p.native
PORT = judge.PORT
ARMS = ('empty', *p.policy.ARMS)
REP = {'case_rag':'case','flat_skills':'skill','rule_tree':'rule'}
BUDGET = {'outline':4096,'build':4096,'check':6144}
CODE = (Path(method.__file__),Path(__file__),Path(__file__).with_name('score_step_transfer.py'))
PLAN = OUT/'plan.json'
OUTLINE_RECOVERY = 12288


def document(key, title, text):
    return dict(id=key, kind='case', title=title, text=text, source_ids=[key])


def freeze():
    node.node()
    cohorts = vr.read(OUT/'cohorts.json')
    target = {entry['id']:entry for split in ('development','confirmation') for entry in cohorts['splits'][split]}
    public = {}
    _, original = old.originals()
    receipt = vr.read(old.SOURCE/'step_judge_first_pass/publication.json')
    frozen = {b['id']:b['result_sha256'] for b in receipt['bindings'] if b['arm']=='pure'}
    for row in vr.read(old.SOURCE/'inputs.json'):
        sid = row['id']
        if sid not in target:
            continue
        base = original[sid,'pure']
        require(set(row)=={'question','context','prediction','id'} and vr.digest(row)==target[sid]['public_sha256']
                and vr.sha(Path(base['source']))==frozen[sid], 'Public problem or original checker changed')
        earlier = [dict(message=d['message'],quote=d['evidence']['quote']) for d in base['diagnostics']]
        require(not p.SENSITIVE.search(wire.compact([row,earlier])), 'Ineligible target')
        public[sid] = dict(row, earlier=earlier)
    require(set(public)==set(target), 'Missing public target')
    write(OUT/'public.json', public)
    rows = historical.corpus()
    _, families = audit.families()
    source = historical.SOURCE
    cases_file = source.parent/'libraries/cases.json'
    cases = vr.read(cases_file)
    require(len(cases)==989, 'Unexpected released complete-reference cases')
    catalog = {}
    for case in cases:
        sid, = case['source_ids']
        path = source/'experiences'/(sid+'.json')
        row = rows[sid]
        experience = vr.read(path)
        v = experience['value']
        roots = v['semantic_audit']['key_errors']
        if not roots or p.SENSITIVE.search(wire.compact([row,roots,case])):
            continue
        require(v['sample_id']==sid and sid in families, 'Unknown original first review')
        text = ' '.join(' '.join([r['message'],r['correction']]) for r in roots)
        catalog[sid] = dict(topic=v['topic_key'],family=families[sid],index=document(sid,row['question'][:350],text),
                            experience_sha256=vr.sha(path))
    require(all(isinstance(v['topic'],str) and '/' in v['topic'] for v in catalog.values()), 'Unknown taxonomy')
    write(OUT/'catalog.json',catalog)
    calibration = vr.read(OUT/'development/outlines.json')
    first_length = sum(v['status']=='content_failure' and vr.read(OUT/'development/outline/items'/
                       v['key']/'raw.json')['choices'][0]['finish_reason']=='length' for v in calibration.values())
    require(len(calibration)==12 and first_length==4,'Unexpected development calibration')
    spec = dict(cohorts=vr.sha(OUT/'cohorts.json'), public=vr.sha(OUT/'public.json'), catalog=vr.sha(OUT/'catalog.json'),
        source_cases_sha256=vr.sha(cases_file),reference_inputs=vr.sha(source/'inputs.json'),
        archived_baseline=vr.sha(OUT/'baseline.json'),judge=judge.contract(),arms=list(ARMS),budget=BUDGET,
        model=wire.MODEL, date=node.CHECK_DATE, temperature=0,top_p=1,reasoning_effort='medium',
        calibration=dict(first_plan=vr.sha(OUT/'design.json'),first_outlines=vr.sha(OUT/'development/outlines.json'),
            length_failures=first_length,scored_before_amendment=False),
        outline_recovery=dict(only_on='length',max_tokens=OUTLINE_RECOVERY,maximum_extra_calls=1),
        scheduling=dict(max_concurrent_sequences=4,development_port=PORT,confirmation_port=18083,
                        scoring_order=['development','confirmation']),
        files={f.name:vr.sha(f) for f in CODE},
        recipe='Problem-only checkpoints. Flat case and skill search the original error operation index. Tree routes domain then topic to leaves. Up to two primary historical families and one distinct same-topic historical peer per primary. Build only requested cards, solely from construction inputs. Append grounded diagnoses to frozen pure.',
        analysis='Score 12 development then 36 prespecified confirmation questions using one unchanged recipe. Paired question-level F1 contrasts vs frozen pure and equal-budget empty. A clear effect requires at least +5 F1 points and paired 95% interval above zero. For a bank-specific claim examine the contrast vs empty; all three arms are reported. No selection by confirmation scores.')
    write(PLAN,spec)


class Index:
    def __init__(self, catalog):
        self.rows = catalog
        self.flat = FlatMemory([v['index'] for v in catalog.values()])
        self.topics = defaultdict(list)
        self.domains = defaultdict(list)
        for sid, v in catalog.items():
            self.topics[v['topic']].append(sid)
        for topic in sorted(self.topics):
            self.domains[topic.split('/',1)[0]].append(topic)
        # Rank routing nodes on names and representative historical operations.
        summaries = {}
        for topic, ids in self.topics.items():
            exemplars = sorted(ids, key=lambda k:vr.digest(['step-transfer-route',k]))[:5]
            summaries[topic] = document(topic,topic.replace('_',' '), ' '.join(catalog[i]['index']['text'][:220] for i in exemplars))
        self.topic_memory = FlatMemory(list(summaries.values()))
        self.domain_memory = FlatMemory([document(d,d.replace('_',' '),' '.join(t.replace('_',' ') for t in ts))
                                         for d,ts in self.domains.items()])

    def select(self, query, tree=False):
        allowed, route = None, []
        if tree:
            domains = [h['id'] for h in self.domain_memory.search(query,2)]
            topics = [t for d in domains for t in self.domains[d]]
            route = [h['id'] for h in self.topic_memory.search(query,2,topics)]
            allowed = [k for t in route for k in self.topics[t]]
        selected, seen = [], set()
        for hit in self.flat.search(query,6,allowed):
            sid = hit['id']
            family = self.rows[sid]['family']
            if family not in seen:
                selected.append(sid)
                seen.add(family)
            if len(selected)==2:
                break
        return dict(ids=selected, route=route)

    def peer(self, sid):
        val = self.rows[sid]
        eligible = [s for s in self.topics[val['topic']] if self.rows[s]['family']!=val['family']]
        if not eligible:
            domain = val['topic'].split('/',1)[0]
            eligible = [s for t in self.domains[domain] for s in self.topics[t] if self.rows[s]['family']!=val['family']]
        matches = self.flat.search(val['index']['text'],1,eligible)
        return matches[0]['id'] if matches else None


def check_shape(value, schema):
    kind = schema['type']
    if kind=='object':
        require(isinstance(value,dict) and set(value)==set(schema['properties']), 'Unexpected object fields')
        for key, child in schema['properties'].items():
            check_shape(value[key],child)
    elif kind=='array':
        require(isinstance(value,list) and len(value)<=schema['maxItems'], 'Invalid list')
        for item in value:
            check_shape(item,schema['items'])
    elif kind=='integer':
        require(type(value) is int,'Invalid line number')
    else:
        require(isinstance(value,str) and ('enum' not in schema or value in schema['enum']), 'Invalid text')


def source_packet(sid, catalog, rows):
    row = rows[sid]
    path = historical.SOURCE/'experiences'/(sid+'.json')
    require(vr.sha(path)==catalog[sid]['experience_sha256'],'Different construction review')
    findings = vr.read(path)['value']['semantic_audit']['key_errors']
    return dict(problem=row['question'],context=row['context'],submission=row['prediction'],
        official_source=wire.extraction.reference_fields(row['official_reference']),
        previous_findings=[{k:r[k] for k in ('message','correction','line_start','line_end')} for r in findings])


@contextmanager
def builder_lock(tag):
    lock=OUT/'build'/'locks'/(tag+'.lock')
    lock.parent.mkdir(parents=True,exist_ok=True)
    with lock.open('a+') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        yield


def emit(folder, stage, data, prompt, schema, ctx, limit=None):
    body = wire.make_body(prompt,data,schema,limit or BUDGET[stage])
    tag = vr.digest(body)
    dest = folder/stage
    require(not p.SENSITIVE.search(wire.compact(data)), 'Ineligible material in actual model input')
    with builder_lock(tag) if stage=='build' else nullcontext():
        wire.one(dest,(tag,body),ctx.client,ctx.url,ctx.tokenizer,lambda v:check_shape(v,schema),OUT/'STOP')
    path = dest/'items'/tag/'result.json'
    rec = vr.read(path)
    value = rec.get('output') or {}
    if p.SENSITIVE.search(wire.compact(value)):
        value = {}
    return dict(key=tag, status=rec['state'], usable=bool(value), output=value, receipt_sha256=vr.sha(path))


def generate(stage, ctx):
    folder = OUT/stage
    cohort = vr.read(OUT/'cohorts.json')['splits'][stage]
    public = vr.read(OUT/'public.json')
    catalog = vr.read(OUT/'catalog.json')
    rows = historical.corpus()
    index = Index(catalog)
    ids = [item['id'] for item in cohort]
    def outline(sid):
        row = public[sid]
        packet = {k:row[k] for k in ('question','context')}
        first = emit(folder,'outline',packet,method.OUTLINE,method.OUTLINE_SCHEMA,ctx)
        if first['status']=='content_failure':
            raw = vr.read(folder/'outline/items'/first['key']/'raw.json')
            if raw['choices'][0]['finish_reason']=='length':
                retry = emit(folder,'outline',packet,method.OUTLINE,method.OUTLINE_SCHEMA,ctx,OUTLINE_RECOVERY)
                return dict(retry,first_length_key=first['key'])
        return first
    with ThreadPoolExecutor(max_workers=5) as workers:
        outlines = dict(zip(ids,workers.map(outline,ids)))
        write(folder/'checkpoints.json',outlines)
        selection = {}
        for sid,rec in outlines.items():
            value = rec['output']
            phrases = [q for q in value.get('queries',[]) if re.search('[A-Za-z]',q) and not re.search('[\u3400-\u9fff]',q)]
            query = ' '.join(phrases) or public[sid]['question']
            selection[sid] = dict(flat=index.select(query),tree=index.select(query,tree=True))
        write(folder/'routes.json',selection)
        needed = sorted({s for options in selection.values() for sel in options.values() for s in sel['ids']})
        def build(sid):
            peer = index.peer(sid)
            packet = dict(primary=source_packet(sid,catalog,rows),
                          contrast=source_packet(peer,catalog,rows) if peer else None)
            rec = emit(OUT,'build',packet,method.BUILD,method.BUILD_SCHEMA,ctx)
            v = rec['output']
            keep = (v.get('status')=='keep' and all(t.strip() for t in (v['case'],v['skill'],*v['rule'].values())))
            return dict(primary=sid, peer=peer, topic=catalog[sid]['topic'], kept=bool(keep), **rec)
        cards = dict(zip(needed,workers.map(build,needed)))
        write(folder/'cards.json',cards)
        jobs, bindings = {}, {}
        for sid in ids:
            row = public[sid]
            for arm in ARMS:
                selected = [] if arm=='empty' else selection[sid]['tree' if arm=='rule_tree' else 'flat']['ids']
                notes = [cards[k]['output'][REP[arm]] for k in selected if cards[k]['kept']]
                data = dict(problem=row['question'],public_context=row['context'],
                    numbered_student_solution=list(enumerate(row['prediction'].splitlines(),1)),
                    previous_findings=row['earlier'],independent_checkpoints=outlines[sid]['output'].get('checkpoints',[]),
                    historical_notes=notes)
                key = vr.digest(data)
                jobs[key] = data
                bindings[sid,arm] = dict(request_key=key,materials=[k for k in selected if cards[k]['kept']])
        def check(key):
            return emit(folder,'check',jobs[key],method.CHECK,method.CHECK_SCHEMA,ctx)
        reviews = dict(zip(jobs,workers.map(check,jobs)))
    publication = {}
    for (sid,arm), link in bindings.items():
        rec = reviews[link['request_key']]
        ds,rejections = method.publish(rec['output'],public[sid]['prediction'])
        publication.setdefault(sid,{})[arm] = dict(link,call=rec['key'],status=rec['status'],
                                                  diagnoses=ds, rejected=rejections)
    write(folder/'publication.json',dict(design=vr.sha(PLAN),questions=publication))


def execute(stage):
    from types import SimpleNamespace
    from transformers import AutoTokenizer
    from scripts import score_step_transfer as score
    node.node()
    spec = vr.read(PLAN)
    signature = vr.sha(PLAN)
    require(spec['judge']==judge.contract() and spec['files']=={f.name:vr.sha(f) for f in CODE}
            and all(vr.sha(OUT/(k+'.json'))==spec[k] for k in ('public','catalog','cohorts')), 'Changed pilot design')
    ctx = SimpleNamespace(url='',tokenizer=AutoTokenizer.from_pretrained(node.host.HOT/'models/gpt-oss-120b',local_files_only=True))
    folder=OUT/stage
    runner=OUT/'workers'/stage
    runner.mkdir(parents=True,exist_ok=True)
    with p.final.base.r.run_lock(runner/'active.lock'), ExitStack() as stack:
        p.final.base.runtime.wait_detached(runner,signature)
        ctx.client=stack.enter_context(httpx.Client(trust_env=False))
        stack.enter_context(patch.object(wire,'DATE',node.CHECK_DATE))
        port = spec['scheduling'][stage+'_port']
        url = f'http://127.0.0.1:{port}/v1'
        cluster = ExitStack()
        stack.callback(cluster.close)
        def open_service():
            if ctx.url:
                return
            cards = (6,5) if stage=='development' else (7,4)
            while True:
                require(not (OUT/'STOP').exists(),'Stop requested')
                snap=node.host.resources()
                gpu=next((g for g in cards if node.host.idle_card(dict(snap,gpus=[v for v in snap['gpus'] if int(v[0])==g]))),None)
                if gpu is not None:
                    break
                time.sleep(20)
            plan=dict(configuration_sha256=signature,configuration=dict(api_base=url,fixed_harmony_date=node.CHECK_DATE))
            original = node.host.service_script
            def batched(cfg):
                script, paths = original(cfg)
                require(script.count('--max-num-seqs 1 ')==1,'Different original batch limit')
                return script.replace('--max-num-seqs 1 ','--max-num-seqs 4 '),paths
            service_dir=runner/('service_run_'+str(len(list(runner.glob('service_run_*')))+1))
            service_dir.mkdir()
            cluster.enter_context(patch.object(node.host,'service_script',batched))
            cluster.enter_context(patch.object(native,'OUT',service_dir))
            cluster.enter_context(patch.object(native,'PORT',port))
            cluster.enter_context(native.service(plan,gpu))
            ctx.url=url
        if not (folder/'publication.json').exists():
            try:
                generate(stage,ctx)
            except wire.MissingResponse:
                open_service()
                generate(stage,ctx)
        if stage=='confirmation' and not (OUT/'development/results.json').is_file():
            cluster.close()
            ctx.url=''
            while not (OUT/'development/results.json').is_file():
                require(not (OUT/'STOP').exists(),'Stop requested before confirmation scoring')
                time.sleep(10)
        if not (folder/'results.json').exists():
            score.run(stage,url,open_service)
    write(runner/'completed.json',dict(design=signature,result=vr.sha(folder/'results.json')))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('freeze','run','confirm'))
    parser.add_argument('stage',nargs='?',choices=('development','confirmation'))
    args=parser.parse_args()
    if args.action=='freeze':
        freeze()
    elif not args.stage:
        parser.error('run and confirm require a stage')
    elif args.action=='confirm':
        node.confirm(OUT/'workers'/args.stage,vr.sha(PLAN))
    else:
        execute(args.stage)
