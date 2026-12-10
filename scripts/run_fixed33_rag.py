"""Frozen review-only RAG supplement to the fixed-33 first-answer trial."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

from scripts import extend_fixed33_tree as full
from scripts import prepare_fixed33_solver as fixed

first, old, s, t = full.first, full.old, full.s, full.t
vr, require = full.vr, full.require
ROOT = first.OUT.parent / "solver_rag33_1210"
LOCAL = Path("results") / ROOT.name
ARMS = ("rag120b", "ragexpert")
PROMPT = "b8cba1fa22a317960c928925b9add276582b428ac132d05a2e265f47dae0431f"


def visible(audit):
    fields = ("line_start", "line_end", "message", "correction")
    return dict(status=audit["status"], summary=audit["summary"],
                key_errors=[{k: e[k] for k in fields} for e in audit["key_errors"]],
                uncertain=audit["uncertain"])


def normalize(response, body, _taxonomy=None):
    require(response["status"] == "completed" and response["model"] == body["model"]
            and response["reasoning"]["effort"] == "medium", "Expert response drift")
    text = "".join(v["text"] for m in response["output"] if m["type"] == "message"
                   for v in m["content"] if v["type"] == "output_text")
    return visible(t.sources.parse_json(text.strip())["semantic_audit"])


def write(folder):
    jobs = vr.read(ROOT / "authors.json")
    require(len(jobs) == 2 and all(vr.digest(v["request"]["instructions"]) == PROMPT
            for v in jobs.values()), "Wrong review release")
    old.save(ROOT / "freeze.json", dict(jobs=jobs, taxonomy={}))
    def verify(out):
        for sid, spec in jobs.items():
            card = vr.read(out / "rules" / (sid + ".json"))
            path, = [p for p in (out / "raw" / sid).glob("*.json") if vr.sha(p) == card["receipt"]]
            require(normalize(vr.read(path)["response"], spec["request"]) == card["value"],
                    "Invalid author receipt")
    with patch.multiple(full.author, normalize=normalize, verify=verify):
        full.write(folder)


def reviews(sid):
    u = fixed.BLIND / 'single_pass_expert_rag'
    f = sid + '.json'
    exp = LOCAL / 'experiences' / f
    ev, = vr.read(exp)['evidence']
    raw = vr.read(LOCAL / ev['file'])
    req = raw['request']
    if (u/'historical_inputs'/f).exists():
        body = vr.read(u/'historical_inputs'/f)
        key = vr.digest(body)
        require(vr.read(u/'historical_request_keys.json')[sid] == dict(key=key,receipt=vr.sha(exp)), sid)
        if (u/'author_reviews'/f).exists():
            rec = vr.read(u/'author_api/backup'/key/'response.json')
            z = rec.get('response',rec)
            receipt = vr.digest(z)
            require(receipt == vr.read(u/'author_reviews'/f)['first_response'], sid)
            expert = normalize(z,body)
        else:
            rec = vr.read(u/'archived_source_reviews.json')[sid]
            trace, = rec['origin']['trace']
            require(trace['request']==key==rec['first_request'] and rec['origin']['kind']=='archived_astra',sid)
            path = fixed.BLIND/'expert_rag_paired/sources'/f
            if not path.exists():
                path = fixed.BLIND/'expert_rag_small_library/reviews/expert'/f
            x = vr.read(path)
            receipt = trace['response']
            expert = visible(rec['review'])
            require(x['traces']==[trace] and visible(x.get('expert_audit',x.get('audit')))==expert,sid)
    else:
        c = fixed.BLIND/'codex_case_crosscheck'
        body = vr.read(c/'inputs'/f)
        key = vr.digest(body)
        require(vr.read(c/'production'/f)['receipt']==vr.sha(exp),sid)
        card = vr.read(LOCAL/'rules'/f)
        receipt = card['receipt']
        path, = [p for p in (LOCAL/'raw'/sid).glob('*.json') if vr.sha(p)==receipt]
        expert = normalize(vr.read(path)['response'],body)
        require(expert==card['value'] and key==card['request_hash']==vr.read(path)['request_hash'],sid)
    require(vr.sha(LOCAL/ev['file'])==ev['sha256'] and vr.digest(body['instructions'])==PROMPT
            and body['model']=='gpt-6.2-astra' and req['model'].endswith('/gpt-oss-120b')
            and raw['response']['model']==req['model'] and req['max_tokens']==body['max_output_tokens']==16384
            and req['reasoning_effort']==body['reasoning']['effort']=='medium'
            and req['messages']==[dict(role='system',content=body['instructions']),*body['input']], sid)
    audit = visible(t.sources.parse_json(raw['response']['choices'][0]['message']['content'])['semantic_audit'])
    require(audit==visible(vr.read(exp)['value']['semantic_audit']),sid)
    return dict(rag120b=audit,ragexpert=expert,request=key,expert_response=receipt,production=ev['sha256'])


def prepare():
    parent = old.LOCAL/'plan.json'
    prior = vr.read(parent)
    audit = vr.read(fixed.OUT/'audit.json')
    require(vr.sha(parent)=='0cfe5a86851d130048c6e4565c9d8ae9baff9b0751c9d8a670dba0d37e2f1f83'
            and vr.digest([r['skills'] for r in audit['rows']])==fixed.DELIVERIES, 'Panel drift')
    build = {q['id']:q for q in vr.read(fixed.ROOT/'corrected/source_screen/split.json')['build']}
    guard = fixed.trial.FamilyScreen([dict(id=q['id'],question=q['messages'][1]['content']) for q in prior['rows']])
    excluded = vr.read(fixed.BLIND/'gold_principle_trial/source_isolation_exclusions.json')
    sources, deliveries, rows = {}, {}, []
    for q,r in zip(prior['rows'],audit['rows'],strict=True):
        require(q['id']==r['source'] and q['index']==r['index'] and not r['isolation_hits'],'Target drift')
        ids = list(dict.fromkeys(audit['authors'][k]['source'] for k in r['skills']))
        deliveries[q['id']] = ids
        for sid in ids:
            if sid not in sources:
                require(sid not in excluded and not guard.matches(build[sid]),sid)
                sources[sid] = reviews(sid)
        row = {k:q[k] for k in ('id','index','messages')}
        for arm in ARMS:
            row[arm] = '\n\n'.join(json.dumps(dict(historical_library_case=dict(
                historical_review=sources[sid][arm])),ensure_ascii=False) for sid in ids)
        rows.append(row)
    require(len(rows)==len(deliveries)==33 and len(sources)==15 and sum(map(len,deliveries.values()))==44,'Wrong RAG panel')
    old.save(LOCAL/'review.json',dict(sources=sources,deliveries=deliveries))
    order = [q['index'] for q in sorted(rows,key=lambda q:len(json.dumps(q)),reverse=True)]
    plan = dict(rows=rows,shards={str(i):order[i::2] for i in range(2)},prior=vr.sha(parent),
                review=vr.sha(LOCAL/'review.json'),**{k:prior[k] for k in ('judge','rubric','seeds')})
    require(len(old.jobs(plan,ARMS))==198,'Missing RAG')
    old.save(LOCAL/'plan.json',plan)
    print(vr.sha(LOCAL/'plan.json'))


def score(plan):
    base = vr.read(old.OUT/'plan.json')
    require(vr.sha(old.OUT/'plan.json')==plan['prior'] and vr.sha(ROOT/'review.json')==plan['review']
            and vr.sha(old.OUT/'grades.json')==vr.read(old.OUT/'result.json')['grades']
            and all(plan[k]==base[k] for k in ('judge','rubric','seeds'))
            and old.jobs(plan,('pure',))==old.jobs(base,('pure',)), 'Changed baseline')
    answers = first.replay(old.OUT,base,old.ARMS)
    added = first.replay(ROOT,plan,ARMS)
    require(len(added)==198 and not answers.keys() & added.keys(),'Panel changed')
    answers.update(added)
    values = {a:[[answers[f'{i}-{seed}-{a}'] for seed in plan['seeds']] for i in range(1,34)]
              for a in ('pure',*ARMS)}
    old.save(ROOT/'result.json',dict(plan=vr.sha(ROOT/'plan.json'),grades=vr.sha(ROOT/'grades.json'),
             pure_grades=vr.sha(old.OUT/'grades.json'),counts={a:list(map(sum,v)) for a,v in values.items()},
             vs_pure={a:t.paired(values['pure'],values[a]) for a in ARMS},
             expert_vs_120b=t.paired(values[ARMS[0]],values[ARMS[1]])))


def configure_node():
    import os, socket
    global ROOT
    if socket.gethostname().split('.')[0]!='node13':
        return
    home = Path('/home/visitor/huhengyuan')
    hot = Path('/data2/visitor/huhengyuan')
    ROOT = hot/'physicsverifier_results'/LOCAL.name
    s.host.ROOT, s.host.HOT, s.host.ENV = home/'PhysicsVerifier', hot, home/'envs/physicsverifier'
    def check():
        require(Path.cwd()==s.host.ROOT and Path(sys.prefix)==s.host.ENV,'Wrong node13 runtime')
    s.check_host = check
    original = s.host.set_environment
    def environment():
        original()
        os.environ['PYTHONPATH'] = str(home/'envs/vllm_gptoss120b/lib/python3.10/site-packages')
    s.host.set_environment = environment
    (hot/'locks').mkdir(exist_ok=True)


def main():
    if sys.argv[1:] == ["prepare"]:
        prepare()
        return
    stage, fingerprint, attempt, mode, gpu = sys.argv[1:]
    configure_node()
    s.check_host()
    path = ROOT / ("authors.json" if stage == "author" else "plan.json")
    require(vr.sha(path) == fingerprint and mode in ("run", "confirm"), "Unfrozen input")
    sig = vr.digest([fingerprint, stage, gpu, vr.sha(Path(__file__)),
                     vr.sha(ROOT/"grades.json") if stage == "score" else None])
    dest = ROOT / stage
    def action(folder):
        plan = vr.read(path)
        if stage == "author":
            write(folder)
        elif stage == "score":
            score(plan)
        else:
            with patch.multiple(t, OUT=ROOT, ARMS=ARMS), patch.object(s, "jobs", old.jobs):
                if stage == "collect":
                    t.collect(plan)
                else:
                    require(stage in {"shard"+i for i in plan["shards"]}, "Unregistered stage")
                    t.solve(folder, dest, plan, int(stage[-1]), int(gpu))
    s.detached(dest, int(attempt), sig, action, mode == "confirm", check_host=s.check_host)


if __name__ == "__main__":
    main()
