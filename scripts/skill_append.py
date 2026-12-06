"""Lock the original pure review, audit omissions and score both matched supplements."""
import argparse
import json
import socket
import re
from scripts import replicate_expert_skill as trial

base, study = trial.base, trial.study
read, write, sha, digest, require = trial.read, trial.write, trial.sha, trial.digest, trial.require
DESIGN = study.DESIGN.parent/'skill_append'
NAME = 'append-v1'
MERGERS = ('append-parallel','append-reverse')
FILTERS = ('append-screen',*MERGERS)
REUSE_CONTROL = ('append-compact','append-anchor')
ARMS = ('pure','empty','skill')


def bind(results, out):
    papers = []
    old_rows = {r['id']:r for r in base.cohort.benchmark(results/'aligned_old99/evaluation')[0]}
    for panel in (trial.NAME,'pooled-operations'):
        old = out.parent/panel
        if panel==trial.NAME:
            _, rows = trial.prepare(old)
            registry = read(study.DESIGN/'fresh_result.json')['files']
        else:
            rows = [old_rows[sid] for sid,_ in read(old/'freeze.json')['order'][::2]]
            registry = read(study.DESIGN/'selection.json')['studies'][panel]['files']
        for file in ('freeze.json','published_checks.json','scoring/details.json','scoring/first_pass.json','readout.json'):
            require(sha(old/file)==registry[file], 'Changed historical data: '+file)
        pub = {p['id']:p for p in read(old/'published_checks.json') if p['arm']=='pure'}
        decisions = read(old/'scoring/decisions.json')
        actual = read(old/'scoring/details.json')['pure']
        hashes = []
        for sid,arm in read(old/'freeze.json')['order']:
            body = read(old/'requests'/arm/(sid+'.json'))
            hashes.append([sid,arm,digest(body)])
        require(digest(hashes)==read(old/'freeze.json')['requests'],'Changed historical requests')
        for row,expected in zip(rows,actual,strict=True):
            sid = row['id']
            body = read(old/'requests/skill'/(sid+'.json'))
            payload = json.loads(body['messages'][1]['content'])
            first = pub[sid]
            votes = [decisions[digest([sid,base.judge.lines.messages(row,d)])] for d in first['diagnostics']]
            require(score(row,first,votes)==expected,'Changed pure score')
            papers.append(dict(row=row,first=first,votes=votes,cards=payload['historical_skills'],panel=panel))
    require(len(papers)==len({p['row']['id'] for p in papers})==33,'Invalid panel coverage')
    write(out/'bundle.json',papers)


def score(row, item, votes):
    return base.judge.reuse.location.score_row(row,item,[v['effective_decision'] for v in votes],
                                               [v['span'] for v in votes])


def request(paper, arm, config, prompt):
    row = paper['row']
    history = paper['cards'] if arm=='skill' else []
    body = study.requests_for('claims',config,prompt,row,history)
    message = body['messages'][1]
    data = json.loads(message['content'])
    data['first_review'] = paper['first']['diagnostics']
    if 'ordinary' in paper:
        data['ordinary_review'] = paper['ordinary']
    message['content'] = json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|')
    base.checker.assert_no_control_tokens(body['messages'])
    return body


def validator(body,limit=2):
    passages = dict(json.loads(body['messages'][1]['content'])['student_passages'])
    def validate(obj):
        items = obj.get('additions')
        if not isinstance(items,list) or len(items)>limit:
            raise ValueError('Invalid supplement')
        diagnoses = []
        for item in items:
            if not isinstance(item,dict) or type(item.get('passage')) is not int or item['passage'] not in passages:
                raise ValueError('Invalid passage')
            diagnoses.append(dict(message=item.get('message'),evidence=dict(quote=passages[item['passage']].strip())))
        return base.checker.validate_diagnostics(dict(diagnostics=diagnoses))
    return validate


def novel_validator(body):
    parse = validator(body,1)
    def validate(obj):
        n = obj.get('passage')
        if type(n) is int and n==0 and obj.get('message')=='':
            return []
        return parse(dict(additions=[obj]))
    return validate


def witness_validator(body):
    payload = json.loads(body['messages'][1]['content'])
    limit = payload['test_slots']
    parse = validator(body,limit)
    def validate(obj):
        tests = obj.get('tests')
        if not isinstance(tests,list) or len(tests)>limit:
            raise ValueError('Invalid tests')
        for test in tests:
            if not isinstance(test,dict) or test.get('verdict') not in ('error','clear','unknown'):
                raise ValueError('Invalid verdict')
        return parse(dict(additions=[t for t in tests if t['verdict']=='error']))
    return validate


def compact(paper):
    bank = read(study.DESIGN/'operation_inputs.json')
    lines = (DESIGN/'compact.txt').read_text().splitlines()
    actions = dict(zip(sorted(bank),lines,strict=True))
    cards = []
    for card in paper['cards']:
        key = digest({k:card[k] for k in ('title','text')})
        cards.append(dict(title=bank[key]['title'],test=actions[key]))
    return dict(paper,cards=cards)


def anchor(paper):
    actions = (DESIGN/'compact.txt').read_text().splitlines()
    cues = dict(zip(actions,(DESIGN/'anchor.txt').read_text().splitlines(),strict=True))
    passages = study.claim_passages(paper['row']['prediction'])
    quoted = [d['evidence']['quote'].strip() for d in paper['first']['diagnostics']]
    cards = []
    for card in paper['cards']:
        terms = re.compile(cues[card['test']],re.I)
        ranked = []
        for n,part in enumerate(passages,1):
            hits = {t.lower() for t in terms.findall(part)}
            if not hits or any(q and q in part for q in quoted):
                continue
            weight = len(hits)*2 + int('=' in part) + int(any(c.isdigit() for c in part))
            ranked.append((-weight,n))
        starts = []
        for _,n in sorted(ranked):
            if all(abs(n-k)>1 for k in starts):
                starts.append(n)
            if len(starts)==3:
                break
        cards.append(dict(card,search_hints_only_not_error_labels=starts))
    return dict(paper,cards=cards)


def lock_ordinary(out,papers):
    prior = out.parent/NAME
    evidence = read(DESIGN/'results.json')['sha256']
    for f in ('published.json','merged.json','scoring/first_pass.json','freeze.json'):
        require(sha(prior/f)==evidence[f],'Ordinary review changed')
    pub = {x['id']:x for x in read(prior/'published.json') if x['arm']=='empty'}
    decisions = read(prior/'scoring/decisions.json')
    for p,expected in zip(papers,read(prior/'merged.json')['empty'],strict=True):
        row = p['row']
        sid = row['id']
        p['ordinary'] = pub[sid]['diagnostics']
        p['locked'] = dict(p['first'],diagnostics=p['first']['diagnostics']+p['ordinary'])
        p['votes'] += [decisions[digest([sid,base.judge.lines.messages(row,d)])] for d in p['ordinary']]
        require(score(row,p['locked'],p['votes'])==expected,'Ordinary decisions changed')


def guide_request(body):
    data = json.loads(body['messages'][1]['content'])
    visible = {k:data[k] for k in ('question','context','historical_skills')}
    messages = [dict(role='system',content=(DESIGN/'derive.txt').read_text().strip()),
                dict(role='user',content=json.dumps(visible,ensure_ascii=False).replace('<|','\\u003c|'))]
    base.checker.assert_no_control_tokens(messages)
    return dict(body,messages=messages)


def check_guide(obj):
    items = obj.get('tests')
    if not isinstance(items,list) or len(items)>6 or not all(isinstance(x,str) and x.strip() for x in items):
        raise ValueError('Expected up to six checks')
    return items


def with_guide(body,tests):
    data = json.loads(body['messages'][1]['content'])
    del data['historical_skills']
    data['independent_tests'] = tests
    messages = [body['messages'][0],dict(role='user',content=json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|'))]
    base.checker.assert_no_control_tokens(messages)
    return dict(body,messages=messages)


def screen_validator(candidates):
    def validate(obj):
        keep = obj.get('keep')
        if (not isinstance(keep,list) or
                any(type(i) is not int or not 1<=i<=len(candidates) for i in keep)
                or keep!=sorted(set(keep))):
            raise ValueError('Invalid candidate subset')
        return [candidates[i-1] for i in keep]
    return validate


def prepare(out,register=False):
    papers = read(out/'bundle.json')
    cfg = read(base.DESIGN/'protocol.json')
    witness = out.name=='append-witness'
    parallel = out.name in MERGERS
    screen = out.name in FILTERS
    if screen:
        source = out.parent/'append-compact'/'published.json'
        require(sha(source)==read(DESIGN/'optimization_results.json')['compact']['files']['published.json'],
                'Candidate drift')
        candidates = {(x['id'],x['arm']):x['diagnostics'] for x in read(source)}
        if parallel:
            other = out.parent/'append-witness'/'published.json'
            second = {(x['id'],x['arm']):x['diagnostics'] for x in read(other)}
            require(second.keys()==candidates.keys(),'Unpaired proposals')
            candidates = {k:(second[k]+v if out.name=='append-reverse' else v+second[k])
                          for k,v in candidates.items()}
    derive = out.name=='append-derive'
    novel = out.name=='append-novel'
    residual = novel or out.name=='append-residual'
    if residual:
        lock_ordinary(out,papers)
    prompt_file = DESIGN/('screen.txt' if screen else 'residual.txt' if residual else 'contrast.txt' if derive else 'check.txt')
    if parallel:
        prompt_file = DESIGN/'parallel.txt'
    if novel:
        prompt_file = DESIGN/'novel.txt'
    if witness:
        prompt_file = DESIGN/'witness.txt'
    prompt = prompt_file.read_text().strip()
    jobs = {}
    for i,p in enumerate(papers):
        if witness or residual or derive or out.name in REUSE_CONTROL:
            p = compact(p)
            if out.name=='append-anchor':
                p = anchor(p)
        for arm in (ARMS[1:] if i%2==0 else ARMS[:0:-1]):
            key = p['row']['id'],arm
            body = request(p,'empty' if screen else arm,cfg,prompt)
            if screen or witness:
                message = body['messages'][1]
                data = json.loads(message['content'])
                if witness:
                    data['test_slots'] = len(p['cards'])+1
                else:
                    del data['historical_skills']
                    data['candidates'] = candidates[key]
                message['content'] = json.dumps(data,ensure_ascii=False).replace('<|','\\u003c|')
                base.checker.assert_no_control_tokens(body['messages'])
            jobs[key] = body
    stamp = dict(bundle=sha(out/'bundle.json'),prompt=sha(prompt_file),design=sha(DESIGN/'README.md'),
                 judge=digest(base.judge.contract()),config=digest(cfg),jobs=[[s,a,digest(v)] for (s,a),v in jobs.items()])
    registry = DESIGN/'freeze.json'
    if out.name in REUSE_CONTROL:
        registry = DESIGN/'compact.json'
        stamp.update(parent=sha(DESIGN/'freeze.json'),method=sha(DESIGN/'compact.md'),actions=sha(DESIGN/'compact.txt'))
        if out.name=='append-anchor':
            registry = DESIGN/'anchor.json'
            stamp.update(method=sha(DESIGN/'anchor.md'),cues=sha(DESIGN/'anchor.txt'))
        old = read(DESIGN/'freeze.json')
        require(all(old[k]==stamp[k] for k in ('judge','config','prompt','bundle')), 'Changed control')
        require([v for v in old['jobs'] if v[1]=='empty']==[v for v in stamp['jobs'] if v[1]=='empty'],
                'Empty input drift')
    if residual:
        version = 'novel' if novel else 'residual'
        registry = DESIGN/(version+'.json')
        stamp.update(method=sha(DESIGN/(version+'.md')),actions=sha(DESIGN/'compact.txt'),
                     prior=sha(DESIGN/'results.json'))
        require(stamp['bundle']==read(DESIGN/'freeze.json')['bundle'],'Cohort drift')
    if derive:
        registry = DESIGN/'derive.json'
        stamp.update(method=sha(DESIGN/'derive.md'),actions=sha(DESIGN/'compact.txt'),
                     guides=[[s,a,digest(guide_request(v))] for (s,a),v in jobs.items()])
        require(stamp['bundle']==read(DESIGN/'freeze.json')['bundle'],'Cohort drift')
    if screen:
        version = out.name.removeprefix('append-')
        registry = DESIGN/(version+'.json')
        stamp.update(method=sha(DESIGN/(version+'.md')),candidates=sha(source))
        if parallel:
            stamp.update(second=sha(other))
            if out.name=='append-reverse':
                stamp.update(original=sha(DESIGN/'parallel.json'))
        require(stamp['bundle']==read(DESIGN/'compact.json')['bundle'],'Cohort drift')
    if witness:
        registry = DESIGN/'witness.json'
        stamp.update(method=sha(DESIGN/'witness.md'),actions=sha(DESIGN/'compact.txt'))
        require(stamp['bundle']==read(DESIGN/'compact.json')['bundle'],'Cohort drift')
    if register:
        write(registry,stamp)
    require(read(registry)==stamp,'Append registration mismatch')
    write(out/'freeze.json',stamp)
    return papers,jobs


def summary(details,votes):
    scores = {a:base.judge.judge.match.summarize(rows) for a,rows in details.items()}
    first = {a:base.judge.counts(v) for a,v in votes.items()}
    status = base.assess(dict(protocol=base.judge.contract()['protocol'],first_pass=first,
                        provisional_scores=scores,coverage=dict(papers=len(details['pure'])),
                        recorded_tasks={a:len(v) for a,v in details.items()}))
    roots = {a:{m['root_id'] for r in rows for m in r['matches']} for a,rows in details.items()}
    return dict(accepted=status['formal_metrics_released'],first_pass=first,scores=scores,
                new={a:sorted(roots[a]-roots['pure']) for a in ARMS[1:]},
                lost={a:sorted(roots['pure']-roots[a]) for a in ARMS[1:]},
                comparisons={a+'_vs_'+b:base.paired_f1(details[b],details[a])
                             for a,b in [('skill','pure'),('empty','pure'),('skill','empty')]})


def measure(out,papers,jobs,endpoint,tokenizer=None,client=None):
    cfg = read(base.DESIGN/'protocol.json')
    config = {k:cfg[k] for k in ('model','limits','fixed_harmony_date')}
    config.update(api_base=endpoint,online_reference_visible=False,freeze=read(out/'freeze.json'))
    plan = dict(configuration=config,configuration_sha256=digest(config))
    extra = {}
    derive = out.name=='append-derive'
    if derive:
        guided, receipts = {}, []
        for (sid,arm),body in jobs.items():
            folder = out/'guides'/arm/sid
            packet = guide_request(body)
            require(client is not None or (folder/'result.json').exists(),'Missing saved guide')
            result = base.transport.request_once(out,folder,packet['messages'],packet['max_tokens'],check_guide,
                                plan,tokenizer,client,available=config['limits']['request_timeout_seconds'])
            require(read(folder/'request.json')['request']==packet,'Incorrect guide input')
            guided[sid,arm] = with_guide(body,result['value'] or [])
            receipts.append(dict(id=sid,arm=arm,status=result['status'],guide=sha(folder/'result.json'),
                                 request=digest(guided[sid,arm])))
        write(out/'guide_receipts.json',receipts)
        jobs = guided
    for (sid,arm),body in jobs.items():
        folder = out/'checks'/arm/sid
        if out.name in REUSE_CONTROL and arm=='empty':
            prior = out.parent/NAME
            require(read(prior/'freeze.json')==read(DESIGN/'freeze.json'),'Control archive changed')
            folder = prior/'checks'/arm/sid
            old = dict(config,freeze=read(prior/'freeze.json'))
            plan_used = dict(configuration=old,configuration_sha256=digest(old))
            require((folder/'result.json').is_file(),'Missing prior result')
        else:
            plan_used = plan
        validate = validator(body,3 if derive else 2)
        if out.name=='append-novel':
            validate = novel_validator(body)
        if out.name=='append-witness':
            validate = witness_validator(body)
        if out.name in FILTERS:
            items = json.loads(body['messages'][1]['content'])['candidates']
            if not items:
                extra[sid,arm] = dict(diagnostics=[],failed=False,status='no_candidates')
                continue
            validate = screen_validator(items)
            if out.name=='append-reverse':
                prior = out.parent/'append-parallel'
                archived = prior/'checks'/arm/sid
                require(read(prior/'freeze.json')==read(DESIGN/'parallel.json'),'Original merger drift')
                if read(archived/'request.json')['request']==body:
                    folder = archived
                    require((folder/'result.json').is_file(),'Missing identical proposal review')
                    old = dict(config,freeze=read(prior/'freeze.json'))
                    plan_used = dict(configuration=old,configuration_sha256=digest(old))
        require(client is not None or (folder/'result.json').exists(),'Missing saved supplement')
        result = base.transport.request_once(out,folder,body['messages'],body['max_tokens'],validate,
                        plan_used,tokenizer,client,available=config['limits']['request_timeout_seconds'])
        require(read(folder/'request.json')['request']==body,'Incorrect actual input')
        kept = result['value'] or []
        if out.name in FILTERS and result['status']!='complete':
            kept = items
        extra[sid,arm] = dict(diagnostics=kept,failed=result['status']!='complete',
                              sha256=sha(folder/'result.json'),status=result['status'])
    write(out/'published.json',[dict(id=s,arm=a,**v) for (s,a),v in extra.items()])
    # Empty candidate lists have no model receipt. Bind the sealed empty list itself.
    for item in extra.values():
        if item['status']=='no_candidates':
            item['sha256'] = digest(item['diagnostics'])
    rows = [p['row'] for p in papers]
    coverage = dict(evaluated_questions=len(rows),evaluated_active_roots=sum(len(r['gt']) for r in rows))
    data = (rows,extra,coverage,dict(arms=list(ARMS[1:]),published=sha(out/'published.json')))
    if out.name in REUSE_CONTROL or out.name in FILTERS:
        _,_,tasks = base.judge.bind(out/'scoring',data,out/'blind_judge')
        prior = out.parent/('append-compact' if out.name in FILTERS else NAME)/'blind_judge'
        require(read(prior/'protocol.json')==base.judge.contract(),'Control judge changed')
        for key in tasks:
            original = prior/'judgments'/key
            if out.name in MERGERS and not (original/'result.json').is_file():
                original = out.parent/'append-witness'/'blind_judge'/'judgments'/key
            if out.name in FILTERS:
                require((original/'result.json').exists(),'Missing original decision')
            if (original/'result.json').exists():
                link = out/'blind_judge/judgments'/key
                if not link.exists():
                    link.parent.mkdir(parents=True,exist_ok=True)
                    link.symlink_to(original,target_is_directory=True)
                require(link.resolve()==original.resolve(),'Changed blind judgment')
    report = base.judge.evaluate(out/'scoring',data,out/'blind_judge',endpoint=endpoint,client=client,tokenizer=tokenizer)
    decisions = read(out/'scoring/decisions.json')
    merged, all_votes = {a:[] for a in ARMS},{a:[] for a in ARMS}
    for p in papers:
        row = p['row']
        sid = row['id']
        for arm in ARMS:
            additions = [] if arm=='pure' else extra[sid,arm]['diagnostics']
            votes = p['votes']+[decisions[digest([sid,base.judge.lines.messages(row,d)])] for d in additions]
            locked = p.get('locked',p['first'])
            item = dict(locked,diagnostics=locked['diagnostics']+additions)
            merged[arm].append(score(row,item,votes))
            all_votes[arm].append(votes)
    write(out/'merged.json',merged)
    result = dict(supplements=base.assess(report),failed=[list(k) for k,v in extra.items() if v['failed']])
    for panel in (trial.NAME,'pooled-operations','all'):
        indices = [i for i,p in enumerate(papers) if panel=='all' or p['panel']==panel]
        result[panel] = summary({a:[v[i] for i in indices] for a,v in merged.items()},
                                {a:[d for i in indices for d in v[i]] for a,v in all_votes.items()})
    if out.name in REUSE_CONTROL:
        require(merged['empty']==read(out.parent/NAME/'merged.json')['empty'],'Control changed on replay')
    write(out/'readout.json',result)
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=('register','run','confirm','replay'))
    parser.add_argument('--attempt',type=int,default=1)
    parser.add_argument('--version',choices=(NAME,*REUSE_CONTROL,'append-novel','append-witness',*FILTERS,'append-residual','append-derive'),default=NAME)
    args = parser.parse_args()
    on13 = socket.gethostname().split('.')[0]=='node13'
    check = trial.node.check_host if on13 else trial.server.node
    if args.action=='register':
        root = base.cohort.PROJECT/'results/qwen30b_step_verifier'
    else:
        check()
        root = trial.node.RUNS/'skill_transfer_inputs' if on13 else trial.server.host.HOT/'results/qwen30b_step_verifier'
    out = root/'english_blind_verifier'/study.AREA/args.version
    if args.action=='register':
        if args.version==NAME:
            bind(root,out)
        else:
            write(out/'bundle.json',read(out.parent/NAME/'bundle.json'))
        prepare(out,True)
    else:
        batch = prepare(out)
        if args.version in FILTERS and (out/'published.json').is_file():
            def rescore(folder):
                endpoint = 'http://127.0.0.1:'+('18253' if on13 else '18083')+'/v1'
                result = measure(out,*batch,endpoint)
                require(result==measure(out,*batch,endpoint),'Evidence replay mismatch')
                write(folder/'replay.json',dict(result=sha(out/'readout.json'),freeze=sha(out/'freeze.json')))
            trial.detached(out,args.attempt,sha(out/'freeze.json'),rescore,args.action=='confirm',check_host=check)
        else:
            trial.serve_batch(args,out,lambda *args:measure(out,*batch,*args),on13,check)
