"""Blind secondary physics audit of every diagnosis in the two frozen single-pass arms."""
import argparse
from collections import Counter
from scripts import prepare_gold_principle_trial as trial
from scripts import score_step_exam_reference as paired

read, freeze, require, digest, sha = trial.read, trial.freeze, trial.require, trial.digest, trial.sha
INSTRUCTION = '''Independently adjudicate a physics step-verification experiment. Use the problem, official material, student solution and labelled roots. The candidate diagnoses are shuffled; authorship and any supplied principles are hidden. For each candidate, determine whether it correctly identifies a genuine uncorrected error in this student's solution for this problem. Check the physical direction, model assumptions and requested output; sharing a topic, criticizing a correct answer or an alternative equivalent method does not count. A student's transient mistake that the solution has already explicitly repaired does not count. If the official material and a labelled root are in tension, explain the physics and do not reward a physically unjustified criticism. Distinguish a sound criticism outside the listed roots. Return JSON {"judgments":[{"index":<given index>,"category":"matched|valid_other|unsupported","root_ids":[<only matching root IDs>],"target_quote":"<exact short continuous excerpt from the actual student solution when valid>","reason":"<short physical reason>"}]}. Include every candidate exactly once. Do not infer which group a candidate belongs to. Use plain English or Unicode for mathematical symbols.'''


def masked_packet(sid,row,groups,official):
    keys={digest([sid,d['message'],d['evidence']['quote']]):dict(message=d['message'],quote=d['evidence']['quote'])
          for g in groups.values() for d in g['diagnostics']}
    sequence=sorted(keys, key=lambda k:digest(['independent_physics_20261203',k]))
    body=dict(question=row['question'],context=row['context'],student_solution=row['prediction'],official_material=official,
              reference_roots=row['roots'],candidates=[dict(index=i,**keys[k]) for i,k in enumerate(sequence)])
    return body,sequence


def save_judgments(sid,row,body,sequence,judgments,receipt):
    require(sorted(e['index'] for e in judgments)==list(range(len(sequence))),'Incomplete independent physics review')
    valid_ids={r['root_id'] for r in row['roots']}
    checked={}
    for e in judgments:
        ids=e['root_ids']; kind=e['category']; quote=e['target_quote']; ok=bool(quote) and quote in row['prediction']
        require(isinstance(ids,list) and set(ids)<=valid_ids and kind in ('matched','valid_other','unsupported') and
                (kind=='matched')==bool(ids) and e['reason'].strip(),'Unknown independent judgment')
        checked[sequence[e['index']]]=dict(category=kind,root_ids=ids,quote=quote,verbatim=ok,reason=e['reason'])
    freeze(trial.OUT/'physics_audit'/sid/'checked.json',dict(checks=checked,packet=digest(body),keys=sequence,
           receipt=sha(receipt) if sequence else None))
    print(sid,'reviewed',len(checked),flush=True)


def audit_batch(job,rows,pub,reference):
    n,ids=job
    sources={s:masked_packet(s,rows[s],pub[s],reference[s]) for s in ids}
    active=[s for s in ids if sources[s][1]]
    for s in set(ids)-set(active):
        save_judgments(s,rows[s],*sources[s],[],None)
    if active:
        packets={f'P{i+1}':sources[s][0] for i,s in enumerate(active)}
        reply,receipt=trial.batch_response('blind_physics_review',n,INSTRUCTION,packets)
        for k,s in zip(packets,active):
            save_judgments(s,rows[s],*sources[s],reply[k]['judgments'],receipt)


def summarize(rows, pub):
    from rule_framework import step_match
    assignment=read(trial.OUT/'assigned.json')['selections']
    counts={a:Counter() for a in ['pure','expert']}
    groups={a:[] for a in counts}
    detailed={}
    for sid,arms in pub.items():
        values=read(trial.OUT/'physics_audit'/sid/'checked.json')['checks']
        detailed[sid]={}
        roots=[r['root_id'] for r in rows[sid]['roots']]
        for a,v in arms.items():
            judgements=[values[digest([sid,d['message'],d['evidence']['quote']])] for d in v['diagnostics']]
            decisions=[]
            for item in judgements:
                matched=item['category']=='matched' and item['verbatim']
                decisions.append(dict(disposition='same_root' if matched else 'other_claim',root_ids=item['root_ids'] if matched else [],
                                      source_quote=item['quote'] if item['verbatim'] else '',rationale=item['reason']))
            rescored=step_match.score_row(rows[sid],v,decisions)
            matches={m['root_id'].split('/')[-1] for m in rescored['matches']}
            by_type=Counter(j['category'] for j in judgements)
            by_type['valid_unlocatable']=sum(j['category']!='unsupported' and not j['verbatim'] for j in judgements)
            counts[a].update(by_type)
            detailed[sid][a]=dict(roots=sorted(matches),designated=assignment[sid]['root'] in matches,types=dict(by_type))
            groups[a].append(dict(id=sid,gt=len(roots),hits=len(matches),locatable=len(judgements),published=len(judgements),
                                  failed=v['failed'],unclear=0,unresolved_overlap=[]))
    out={}
    for name,ids in [('all',list(pub)),('new_to_single_pass',[s for s in pub if not assignment[s]['prior_single_pass']])]:
        if not ids:continue
        sub={a:[x for x in group if x['id'] in ids] for a,group in groups.items()}
        out[name]=dict(all_published={a:step_match.summarize(group)['all_published'] for a,group in sub.items()},
                       counts={a:{k:sum(x[k] for x in group) for k in ('hits','gt','published')} for a,group in sub.items()},
                       paired_f1=paired.paired_f1(sub['pure'],sub['expert']),
                       designated_gain=[s for s in ids if detailed[s]['expert']['designated'] and not detailed[s]['pure']['designated']],
                       designated_loss=[s for s in ids if detailed[s]['pure']['designated'] and not detailed[s]['expert']['designated']])
    freeze(trial.OUT/'physics_audit/readout.json',dict(subsets=out,by_paper=detailed,categories=counts,
           protocol='Independent Codex physical sensitivity, all published diagnoses as denominator, one match per diagnosis and per root.',
           instruction=INSTRUCTION,publication=sha(trial.OUT/'publication.json'),human_gold=False))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('--jobs',type=int,default=3);args=cli.parse_args()
    reference=read(trial.OUT/'selector_references.json');pub=read(trial.OUT/'publication.json')
    rows={r['id']:r for r in trial.judge.benchmark(trial.BENCH)[0]}
    trial.pool_run(list(enumerate(trial.chunks(sorted(pub),4),1)),lambda job:audit_batch(job,rows,pub,reference),args.jobs)
    summarize(rows,pub)
