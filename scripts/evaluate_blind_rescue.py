"""Paired replay of two blind readers followed by a material-assisted check where both are silent."""
import argparse
import json
from collections import Counter
from pathlib import Path

from scripts import audit_step_transfer as audit, run_step_line_judge as judge
from scripts import pilot_supplement_lines as line

p, vr, write, require = audit.p, audit.vr, audit.write, audit.require
BASE = p.archive.BASE
OUT = BASE / 'two_level_blind_rescue'
FRESH = BASE / 'fresh_pure_step_20261130'
PREVIOUS = BASE.parent / 'aligned_old99/final_revision_balanced'
BANKS = p.policy.ARMS
ALL = ('pure', 'two_blind', 'empty', *BANKS)


def freeze():
    files = [audit.old.SOURCE/'label_only_release.json', p.SOURCE/'metrics.json', PREVIOUS/'metrics.json',
             FRESH/'offline_replay.json', FRESH/'plan.json', FRESH/'summary.json', audit.OUT/'cohorts.json',
             line.OUT/'design.json', line.OUT/'results.json']
    files.extend(audit.OUT/group/'results.json' for group in ('development','confirmation'))
    write(OUT/'plan.json', dict(
        design='Protect the frozen pure output. A second independent blind reader may add a diagnosis on a '
               'distinct passage or mark an accepted final answer incorrect. Only when both readers publish no '
               'objection, use one additional check. The third reader receives either no historical material '
               'or one prespecified type. Never consult labels or judge outcomes to select an item.',
        passage='Skip an identical diagnosis or one sharing at least half of the shorter literal unique passage '
                'with an earlier published diagnosis, with at least 12 nonblank characters in the intersection. '
                'Keep ambiguously located or missing quotations for the ordinary blind judge to assess.',
        primary='Absolute F1 gain >=5 percentage points and lower paired 95% bound >0 on both levels vs pure. '
                'A material contribution additionally requires the same contrast against matched empty. '
                'Known retrospective cohorts support screening, not independent replication.',
        scopes={'step_all':99, 'final_all':467, 'matched_step_development':12,
                'matched_step_confirmation':36,'matched_final':64},
        sources='Full cohorts use the November English knowledge checks in slot three, with no matched '
                'third empty reader. Matched cohorts use earlier equal-budget material/empty variants of '
                'the checkpoint step check and line-grounded final check. The historical blank second '
                'reader is a fresh direct check for steps and a PREPARE followed by empty CHECK for finals.',
        inputs={str(x):vr.sha(x) for x in files}, implementation=vr.sha(Path(__file__)), human_gold=False))


def distinct(base, additions, prediction):
    """Select using only the frozen solution and the actual published claims."""
    selected = list(base)
    def span(d):
        quote = d['evidence']['quote'].strip()
        if len(quote) < 12 or prediction.count(quote) != 1:
            return None
        i = prediction.index(quote)
        return i, i+len(quote)
    spans = [span(d) for d in base]
    for d in additions:
        candidate = span(d)
        if any((x['message'], x['evidence']['quote']) == (d['message'], d['evidence']['quote']) for x in selected):
            continue
        if candidate:
            a,b = candidate
            duplicate = False
            for other in filter(None,spans):
                c,e = other
                lo,hi = max(a,c),min(b,e)
                if hi > lo and 2*(hi-lo) >= min(b-a,e-c) and len(''.join(prediction[lo:hi].split())) >= 12:
                    duplicate = True
                    break
            if duplicate:
                continue
        selected.append(d)
        spans.append(candidate)
    return selected


def final_pair(labels, left, right):
    first,second = [[p.paired.f1_terms(y,x) for y,x in zip(labels,group)] for group in (left,right)]
    return dict(p.paired.exact_swap(first,second),paired_bootstrap_ci95_pp=p.paired.bootstrap(labels,first,second))


def final_scores(ids, selections, labels, matched):
    truth = [labels[s]['verdict'] for s in ids]
    choices = ('pure','two_blind',*(('empty',) if matched else ()),*BANKS)
    groups = {a:[selections[s][a] for s in ids] for a in choices}
    result = {}
    for arm, group in groups.items():
        require(set(group) <= {'incorrect','correct'}, 'Protected final output not binary')
        m = p.metrics(truth,group)
        m.update(valid_binary=len(group),abstentions=0,content_failures=0)
        for ref in ('pure','two_blind',*(('empty',) if matched else ())):
            if ref != arm and (arm in BANKS or ref=='pure' or arm=='empty' and ref=='two_blind'):
                m['vs_'+ref] = final_pair(truth,groups[ref],group)
        result[arm] = m
    return result


def overlay(first,second):
    return 'incorrect' if 'incorrect' in (first,second) else first


def finals():
    cfg = vr.read(p.SOURCE/'plan.json')['configuration']
    require(vr.sha(p.SOURCE/'inputs.json')==cfg['released_files']['inputs'], 'Changed final inputs')
    rows = p.final.eligible_inputs(vr.read(p.SOURCE/'inputs.json'),cfg)
    files = vr.read(p.SOURCE/'metrics.json')['files']
    older = vr.read(PREVIOUS/'metrics.json')['files']
    prior = {r['id']:r for r in vr.read(PREVIOUS/'inputs.json')}
    pilot = vr.read(line.OUT/'decisions.json')
    require(vr.sha(line.OUT/'decisions.json')==vr.read(line.OUT/'results.json')['decisions_sha256'],'Changed matched readouts')
    full, matched, bindings, states = {}, {}, {}, Counter()
    for row in rows:
        sid = row['id']
        require(prior[sid]==row,'Final readers saw different problem or 30B answer')
        base = p.policy.verdict(p.frozen(p.source_path(sid,'pure'),files))
        path = PREVIOUS/'formal/pure'/vr.digest(sid)[:24]/'result.json'
        second = p.frozen(path,older)
        require(second['id']==sid and second['arm']=='pure' and second['input_sha256']==vr.digest(row)
                and not (second.get('retrieval') or {}).get('provided_complete_ids'), 'Incorrect empty second reader')
        # Its archived CHECK must attest a blank packet and the actual input before we can reuse it.
        check = [Path(f) for f in second['files'] if f.endswith('/check/request.json')]
        if check:
            require(len(check)==1 and vr.sha(check[0])==second['files'][str(check[0])], 'Changed old CHECK')
            msgs=vr.read(check[0])['request']['messages']
            body=json.JSONDecoder().raw_decode(msgs[1]['content'])[0]
            require(all(body[k]==row[k] for k in ('question','context','prediction')) and
                    json.JSONDecoder().raw_decode(msgs[-1]['content'])[0]=={'stage':'CHECK','Reference material':[]},
                    'Old no-material CHECK input differs')
        else:
            require(second['status']!='complete', 'Missing old CHECK')
        v2=p.policy.verdict(second)
        states[str(v2)]+=1
        common=overlay(base,v2)
        v={'pure':base,'two_blind':common}
        for arm in BANKS:
            v[arm]=overlay(common,p.policy.verdict(p.frozen(p.source_path(sid,arm),files)))
        full[sid]=v
        if sid in pilot:
            v={'pure':base,'two_blind':common}
            for arm in ('empty',*BANKS):
                v[arm]=('incorrect' if common=='incorrect' or pilot[sid]['line/'+arm]['upgrade'] else common)
            matched[sid]=v
        bindings[sid]=dict(row=vr.digest(row),second=str(path),sha256=vr.sha(path))
    require(len(full)==467 and len(matched)==64, 'Incomplete final cohorts')
    write(OUT/'final_publication.json',dict(full=full,matched=matched,bindings=bindings,second_states=dict(states)))
    # Only now may the scorer open the final labels.
    require(vr.sha(p.SOURCE/'labels_private.json')==cfg['released_files']['labels_private'], 'Changed final labels')
    gold=vr.read(p.SOURCE/'labels_private.json')
    return dict(full=final_scores(sorted(full),full,gold,False),matched=final_scores(sorted(matched),matched,gold,True))


def step_scores(group, verdicts, rows, records, matched):
    scores, details = {}, {}
    arms = ('pure','two_blind',*(('empty',) if matched else ()),*BANKS)
    for arm in arms:
        detail, values = [], []
        for sid, v in group.items():
            ds = v[arm]
            item = dict(records[sid,'pure'], diagnostics=ds)
            vals = [verdicts[sid,vr.digest([sid,judge.lines.messages(rows[sid],d)])] for d in ds]
            detail.append(judge.reuse.location.score_row(rows[sid],item,[x['effective_decision'] for x in vals],
                                                         [x['span'] for x in vals]))
            values.extend(vals)
        details[arm]=detail
        counts=judge.counts(values)
        scores[arm]=dict(audit.old.step.judge.match.summarize(detail),first_pass=counts,
                         passed=counts['technical_failure_rate'] is not None and counts['technical_failure_rate']<=.05)
        for ref in ('pure','two_blind',*(('empty',) if matched else ())):
            if ref in details and ref!=arm:
                scores[arm]['vs_'+ref]=p.policy.paired_f1(details[ref],detail)
    return scores,details


def steps():
    rows,records=audit.old.originals()
    archive,_=audit.legacy()
    publication,official=archive.amended_decisions(audit.old.SOURCE,rows)
    sources={(v['id'],v['arm']):v for v in publication['bindings']}
    fresh={}
    for path in FRESH.glob('gpu*/blind/records/*.json'):
        meta=vr.read(path)
        rec=vr.read(Path(meta['path']))
        require(meta['sha256']==vr.sha(Path(meta['path'])) and rec['id'] not in fresh,'Changed second step reader')
        fresh[rec['id']]=(rec,path.parents[1]/'judgments',meta)
    require(set(fresh)==set(rows) and len(rows)==99,'Incomplete step coverage')
    fcfg=vr.read(FRESH/'plan.json')['configuration']
    require(fcfg['arms']==['blind'] and vr.sha(FRESH/'inputs.json')==fcfg['inputs_sha256'],
            'Different fresh blind arm')
    frows={v['id']:v for v in vr.read(FRESH/'inputs.json')}
    previous={}
    for group in ('development','confirmation'):
        root=audit.OUT/group
        release,dec=vr.read(root/'publication.json'),vr.read(root/'decisions.json')
        manifest=vr.read(root/'results.json')
        require(vr.sha(root/'publication.json')==manifest['publication'] and
                vr.sha(root/'decisions.json')==manifest['decisions'],'Changed matched step outputs')
        for sid,arms in release['questions'].items():
            previous[sid]=(group, arms,dec)
    full, matched, decisions, selections = {}, {'development':{},'confirmation':{}},{},{}
    for sid,row in rows.items():
        rec,jfolder,meta=fresh[sid]
        require(all(frows[sid][k]==row[k] for k in ('question','prediction','context')), 'Fresh step input changed')
        requests=sorted(Path(meta['path']).parent.glob('turn*/request.json'))
        require(bool(requests),'Missing archived pure request')
        for path in requests:
            msg=vr.read(path)['request']['messages']
            public={k:row[k] for k in ('question','prediction','context')}
            require(json.JSONDecoder().raw_decode(msg[1]['content'])[0]==public and
                    [v['role'] for v in msg] in (['system','user'],['system','user','assistant','user']) and
                    (len(msg)==2 or msg[-1]['content'].startswith('Correct only the listed evidence quotations')
                     or msg[-1]['content'].startswith('Correct only the listed evidence quotes')),
                    'Fresh online inputs exceed blind-check or quotation-repair fields')
        def key(d):
            return vr.digest([sid,judge.lines.messages(row,d)])
        for arm in ('pure',*BANKS):
            r=records[sid,arm]
            bind=sources[sid,arm]
            require(vr.sha(Path(r['source']))==bind['result_sha256'] and [key(d) for d in r['diagnostics']]==bind['keys'],
                    'Step first-pass binding changed')
            for k in bind['keys']:
                decisions[sid,k]=official[k]
        base=records[sid,'pure']['diagnostics']
        extra=rec['diagnostics']
        for d in extra:
            k=key(d)
            path=jfolder/k
            require(vr.read(path/'request.json')['request']['messages']==judge.lines.messages(row,d),
                    'Unmatched fresh judge')
            saved=vr.read(path/'result.json')
            require(all(vr.sha(Path(name))==digest for name,digest in saved['files'].items()),'Changed fresh judge')
            value=saved['value'] or p.policy.release.revise_empty_root(row,saved,path)
            if value is None:
                require(saved['status']=='content_failure','Missing judgment')
                value=dict(location_status='content_failure',span=None,effective_decision=dict(
                    disposition='unclear',root_ids=[],source_quote='',rationale='Unusable first-round judgment.'))
            decisions.setdefault((sid,k),value)
        common=distinct(base,extra,row['prediction'])
        v={'pure':base,'two_blind':common}
        for arm in BANKS:
            v[arm]=common or distinct([],records[sid,arm]['diagnostics'],row['prediction'])
        full[sid]=v
        if sid in previous:
            stage,items,dec=previous[sid]
            v={'pure':base,'two_blind':common}
            for arm in ('empty',*BANKS):
                ds=items[arm]['diagnoses']
                for d in ds:
                    k=key(d)
                    decisions.setdefault((sid,k),dec[k])
                v[arm]=common or distinct([],ds,row['prediction'])
            matched[stage][sid]=v
        selections[sid]=dict(fresh=meta['sha256'],original=sources[sid,'pure']['result_sha256'])
    write(OUT/'step_publication.json',dict(full=full,matched=matched,bindings=selections))
    result,details={},{}
    for name,v in [('full',full),*matched.items()]:
        result[name],details[name]=step_scores(v,decisions,rows,records,name!='full')
    write(OUT/'step_details.json',details)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('command',choices=('freeze','run','confirm'))
    args=cli.parse_args()
    p.node.node()
    if args.command=='freeze':
        freeze()
        return
    signature=vr.sha(OUT/'plan.json')
    if args.command=='confirm':
        p.node.confirm(OUT,signature)
        return
    cfg=vr.read(OUT/'plan.json')
    require(cfg['implementation']==vr.sha(Path(__file__)) and all(vr.sha(Path(n))==v for n,v in cfg['inputs'].items()),
            'Frozen replay configuration changed')
    with p.final.base.r.run_lock(OUT/'active.lock'):
        p.final.base.runtime.wait_detached(OUT,signature)
        step=steps()
        write(OUT/'step_scores.json',step)
        final=finals()
        write(OUT/'final_scores.json',final)
        write(OUT/'release.json',dict(design=signature,outputs={f.name:vr.sha(f) for f in
              [OUT/(n+'.json') for n in ('step_publication','final_publication','step_details','step_scores','final_scores')]}))


if __name__=='__main__':
    main()
