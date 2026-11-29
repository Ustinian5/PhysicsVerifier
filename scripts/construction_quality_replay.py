"""Repair only the two development methods that missed their own source and test them on separate passages."""
import hashlib
import re
from collections import Counter
from scripts.construction_quality_report import freeze, read, sha, transfer_scores
from scripts.run_corrected_extraction import reference_fields
from rule_framework import construction_quality as q


def contrast_pairs(root, origins):
    qa = root/'quality_qa'
    registry = read(qa/'sealed_repair_contrasts.json')['pairs']
    blocked = {r['family'] for r in read(root/'cohort.json')['items']}
    blocked.update(r['target_family'] for r in read(qa/'sealed_transfer.json')['tasks'])
    blocked.update(r['family'] for r in read(root/'confirmation_cohort.json')['items'])
    observed = set()
    for pair in registry:
        family = pair['family']
        if family in blocked or family in observed or pair['construction_source'] not in origins:
            raise ValueError('Contrast family overlaps another stage or lacks a registered method')
        original, edited = pair['original'], pair['edited']
        old, new = pair['one_change']
        if (hashlib.sha256(original.encode()).hexdigest()!=pair['original_sha256'] or old==new
                or original.count(old)!=1 or original.replace(old,new)!=edited):
            raise ValueError('Contrast changed beyond its registered substitution')
        observed.add(family)
    return registry


def agreement_tasks(root, stages):
    tasks = []
    for stage in stages:
        for file in sorted((root/stage/'items').glob('*/result.json')):
            final = read(file)
            if final['state'] != 'ok' or final['output']['decision'] != 'established':
                continue
            sid = file.parent.name
            facts = read(root/stage/'facts/items'/sid/'result.json')['output']['physical_check']
            lines = [s for s in re.split(r'\n+|(?<=[.!?])\s+', facts.strip()) if s]
            tasks.append(dict(id=sid, input=dict(public_derivation=[[i,s] for i,s in enumerate(lines,1)],
                              reference_review=final['output']['source_check'])))
    return tasks


def prepare_agreement(root, name, stages):
    cfg = dict(kind='agreement', tasks=agreement_tasks(root, stages), source_stages=list(stages),
               cohort_sha256=sha(root/'cohort.json'), prompt=q.AGREEMENT_PROMPT, schema=q.AGREEMENT, max_tokens=4096)
    freeze(root/name/'spec.json', cfg)


def prepare(root):
    qa = root/'quality_qa'
    bindings = read(qa/'transfer_binding.json')
    dev = read(root/'mini_libraries/development.json')
    stage = read(root/'selection.json')['stage']
    tasks = []
    for key, binding in bindings.items():
        if binding['mode'] != 'self_replay':
            continue
        app = read(root/'transfer/items'/key/'result.json')
        if app['state'] != 'ok' or app['output']['decision'] == 'violation':
            continue
        sid = binding['source']
        pack = read(root/'sources'/(sid+'.json'))
        row = pack['source']
        adjudication = read(root/stage/'items'/sid/'result.json')
        if adjudication['output']['decision'] != 'established':
            raise ValueError('Only a retained source may enter replay repair')
        data = dict(historical_problem=row['question'], public_context=row['context'],
                    student_answer_lines=[[i,s] for i,s in enumerate(row['prediction'].splitlines(), 1)],
                    construction_reference=reference_fields(row['official_reference']),
                    verified_finding=adjudication['output']['source_check'], failed_method=dev[sid]['skill']['text'],
                    application_on_this_historical_answer=app['output'])
        tasks.append(dict(id=sid,input=data))
    freeze(root/'repair/spec.json',dict(kind='repair', tasks=sorted(tasks,key=lambda v:v['id']),
           cohort_sha256=sha(root/'cohort.json'), prompt=q.REPLAY_REPAIR, schema=q.METHOD, max_tokens=8192))


def prepare_validation(root):
    qa = root/'quality_qa'
    dev = read(root/'mini_libraries/development.json')
    plan = read(root/'repair/spec.json')
    old_tasks = {r['id']:r['input'] for r in read(root/'transfer/spec.json')['tasks']}
    old_bindings = read(qa/'transfer_binding.json')
    rows = {r['id']:r for r in read(root/'cohort.json')['items']}
    methods, tasks, bindings, boundary = {}, [], {}, []
    for item in plan['tasks']:
        sid = item['id']
        result = read(root/'repair/items'/sid/'result.json')
        if result['state'] != 'ok' or not result['output']['methods']:
            continue
        pack = read(root/'sources'/(sid+'.json'))
        checked = dict(decision='established',source_check=item['input']['verified_finding'],
                       check=result['output']['methods'][0])
        methods[sid]=q.candidate_views(pack['source'],pack['root']['id'],rows[sid]['domain'],rows[sid]['topic'],checked)
    freeze(root/'mini_libraries/repaired_development.json', methods)

    def add(mode, origin, target, expected, question, passage, material, apply):
        key = hashlib.sha256(f'{mode}|{origin}|{target}'.encode()).hexdigest()
        tasks.append(dict(id=key,input=dict(problem=question,student_answer=passage,historical_material=material)))
        bindings[key]=dict(mode=mode,source=origin,target=target,expected=expected)
        if apply:
            boundary.append(key)

    for pair in contrast_pairs(root, {item['id'] for item in plan['tasks']}):
        sid=pair['construction_source']
        question=pair['question'] + ('\n'+pair['public_context'] if pair['public_context'] else '')
        for variant, label in [('original','consistent'),('edited','violation')]:
            passage=pair[variant]
            for arm, text, apply in [('fresh_pure','',False),('fresh_prior',dev[sid]['skill']['text'],True),
                                     ('fresh_repaired',methods.get(sid,{}).get('skill',{}).get('text',''),True)]:
                add(arm,sid,pair['id']+'/'+variant,label,question,passage,text,apply)

    for key,b in old_bindings.items():
        sid=b['source']
        if sid not in {v['id'] for v in plan['tasks']}:
            continue
        old=old_tasks[key]
        if b['mode']=='self_replay' or (b['mode']=='apply' and b['expected']=='not_applicable'):
            text=methods.get(sid,{}).get('skill',{}).get('text','')
            mode='repaired_source_replay' if b['mode']=='self_replay' else 'repaired_scope'
            add(mode,sid,b['target'],b['expected'],old['problem'],old['student_answer'],text,True)
        elif b['mode']=='new_rag':
            add('repaired_rag_repeat',sid,b['target'],b['expected'],old['problem'],old['student_answer'],
                methods.get(sid,{}).get('rag',''),False)
    freeze(qa/'repair_binding.json', bindings)
    freeze(root/'repair_validation/spec.json',dict(kind='blind',tasks=sorted(tasks,key=lambda t:t['id']),
            application_ids=sorted(boundary), cohort_sha256=sha(root/'cohort.json'),prompt=q.PASSAGE_PROMPT,
            application_prompt=q.APPLICATION_PROMPT,schema=q.BLIND,max_tokens=8192))


def acceptance(root):
    qa=root/'quality_qa'
    bindings=read(qa/'repair_binding.json')
    data=[]
    for key,b in bindings.items():
        result=read(root/'repair_validation/items'/key/'result.json')
        decision=result['output']['decision'] if result['state']=='ok' else result['state']
        data.append(dict(b, observed=decision, key=key))
    per_source={}
    repaired = read(root/'mini_libraries/repaired_development.json')
    for item in read(root/'repair/spec.json')['tasks']:
        sid = item['id']
        relevant=[r for r in data if r['source']==sid and r['mode'] in ('repaired_source_replay','repaired_scope','fresh_repaired')]
        counts = Counter((r['mode'],r['expected']) for r in relevant)
        required = {('repaired_source_replay','violation'):1,('repaired_scope','not_applicable'):1,
                    ('fresh_repaired','consistent'):2,('fresh_repaired','violation'):2}
        exact = sum(r['expected']==r['observed'] for r in relevant)
        per_source[sid] = dict(passed=sid in repaired and counts==required and exact==len(relevant),
                               tested=len(relevant), exact=exact)
    groups = {}
    for mode in sorted({r['mode'] for r in data}):
        arms = [r for r in data if r['mode']==mode]
        groups[mode]=dict(exact=sum(r['observed']==r['expected'] for r in arms),total=len(arms),
                          outcomes={e:dict(Counter(r['observed'] for r in arms if r['expected']==e))
                                    for e in sorted({r['expected'] for r in arms})})
    previous = [r for r in transfer_scores(root)['items'] if r['mode']=='new_rag']
    repeated = {r['target']:r for r in data if r['mode']=='repaired_rag_repeat'}
    combined = [repeated.get(r['target'],r) for r in previous]
    release = {sid:repaired[sid] for sid,receipt in per_source.items() if receipt['passed']}
    freeze(root/'mini_libraries'/'replay_passed.json',release)
    freeze(qa/'repair_results.json',dict(source=per_source,by_mode=groups,items=data,
           known_rag=dict(exact=sum(r['observed']==r['expected'] for r in combined),total=len(combined),
                          repeated=len(repeated),identical_reused=len(combined)-len(repeated))))
