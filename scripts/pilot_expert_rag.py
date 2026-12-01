"""Paired step-level test of curated RAG examples against the frozen 120B verifier on node14."""
import argparse
import json
import re
from pathlib import Path
from unittest.mock import patch

from scripts import merge_blind_step_diagnoses as merge
from scripts import score_step_transfer as scorer

trial = merge.trial
t = trial.trial
read, write, require = t.vr.read, t.write, t.require
sha, digest = t.vr.sha, t.vr.digest
DATA = Path(__file__).resolve().parents[1] / 'experiments/expert_rag_development.json'
PARENT = t.OUT
DEV = PARENT / 'development'
CAL = merge.OUT / 'calibration'
OUT = PARENT.parent / 'expert_rag_development'
CODE = (*merge.CODE, Path(scorer.__file__), Path(__file__), DATA)
ARMS = ('empty', 'original_auto', 'expert_fixed_route', 'expert_reindexed',
        'original_direct', 'expert_direct')
PORT = t.judge.PORT


def freeze():
    spec = read(DATA)
    truth = spec['target_relevance']
    cards = {c['source_id']: c for c in spec['cards']}
    dev = {r['id'] for r in read(PARENT/'cohorts.json')['splits']['development']}
    require(len(cards) == len(truth) == 6 and set(truth) <= dev and
            {r['source_id'] for r in truth.values()} == set(cards), 'Changed curated study')
    original = read(PARENT/'catalog.json')
    plan = read(PARENT/'plan.json')
    require(sha(PARENT/'catalog.json') == plan['catalog'] and sha(PARENT/'public.json') == plan['public']
            and t.judge.contract() == plan['judge'], 'Frozen retrieval or judge changed')
    corpus = t.historical.corpus()
    targets = read(PARENT/'public.json')
    registry = t.audit.FamilyScreen(read(t.old.SOURCE/'inputs.json'))
    revised = original.copy()
    for source, card in cards.items():
        source_input = t.source_packet(source, original, corpus)
        candidates = [dict(id=source, question=source_input['problem'], context=source_input['context'],
                           prediction=source_input['submission']),
                      dict(id=source, question=card['case'])]
        for row in candidates:
            require(not registry.matches(row) and not t.p.SENSITIVE.search(t.wire.compact(row)),
                    'Ineligible or overlapping historical case: '+source)
        # Same source, title, family and distractors. Only the indexed narrative is changed.
        item = original[source]
        revised[source] = dict(item, index=dict(item['index'], text=card['case']))
    require(len({original[k]['family'] for k in cards}) == len(cards), 'Repeated historical family')
    indices = [t.Index(original), t.Index(revised)]
    outlines, old_routes = read(DEV/'checkpoints.json'), read(DEV/'routes.json')
    routing = {}
    public = {}
    for sid, relevant in truth.items():
        row = targets[sid]
        previous = outlines[sid]['output']
        phrases = [q for q in previous.get('queries', []) if re.search('[A-Za-z]', q)
                   and not re.search('[\u3400-\u9fff]', q)]
        query = ' '.join(phrases) or row['question']
        before, after = [index.select(query)['ids'] for index in indices]
        require(before == old_routes[sid]['flat']['ids'], 'Cannot reproduce original BM25')
        routing[sid] = dict(original=before, reindexed=after, designated=relevant['source_id'],
                            used_question_fallback=not phrases, query=query)
        public[sid] = dict(row, checkpoints=previous.get('checkpoints', []))
    write(OUT/'public.json', public)
    write(OUT/'routes.json', routing)
    retrieval = {}
    for mode in ('original', 'reindexed'):
        ranks = [r[mode].index(r['designated'])+1 if r['designated'] in r[mode] else 0
                 for r in routing.values()]
        retrieval[mode] = dict(top_two_hits=sum(bool(i) for i in ranks), questions=len(ranks),
                               mrr_at_two=sum(1/i for i in ranks if i)/len(ranks))
    write(OUT/'retrieval.json', dict(catalog_size=len(original), scores=retrieval,
                                     query_fallbacks=sum(r['used_question_fallback'] for r in routing.values())))
    files = [PARENT/'plan.json', PARENT/'catalog.json', DEV/'checkpoints.json', DEV/'routes.json',
             DEV/'cards.json', DEV/'publication.json', CAL/'publication.json', CAL/'details.json']
    write(OUT/'plan.json', dict(code={p.name:sha(p) for p in CODE}, public=sha(OUT/'public.json'),
        routes=sha(OUT/'routes.json'), inputs={str(p):sha(p) for p in files}, arms=list(ARMS),
        judge=plan['judge'], retrieval=sha(OUT/'retrieval.json'), human_gold=False,
        comparison='Original and replacement cases on fixed routes; replacing the six indexed narratives; '
                   'one designated case supplied directly, comparing ordinary construction with the authored version. '
                   'All arms share the original protected readings, checkpoints, CHECK, merge and first-pass judge. '
                   'One designated source per question, no claim that other sources are irrelevant.'))


def generate(ctx):
    spec = read(DATA)
    expert = {entry['source_id']:entry['case'] for entry in spec['cards']}
    routes, targets = read(OUT/'routes.json'), read(OUT/'public.json')
    catalog = read(PARENT/'catalog.json')
    index = t.Index(catalog)
    corpus = t.historical.corpus()
    original_cards = read(DEV/'cards.json')
    previous = read(DEV/'publication.json')['questions']
    merged = read(CAL/'publication.json')
    emit = t.emit

    def cached(folder, stage, data, prompt, schema, context, limit=None):
        body = t.wire.make_body(prompt, data, schema, limit or t.BUDGET[stage])
        key = digest(body)
        for archive in (OUT, DEV, PARENT, CAL, trial.STEP, trial.STEP/'replication'):
            item = archive/stage/'items'/key
            if (item/'result.json').is_file():
                require(read(item/'request.json') == body, 'Different request under same key')
                return emit(archive, stage, data, prompt, schema, context, limit)
        return emit(OUT, stage, data, prompt, schema, context, limit)

    def ordinary(source):
        if source in original_cards:
            record = original_cards[source]
        else:
            peer = index.peer(source)
            packet = dict(primary=t.source_packet(source, catalog, corpus),
                          contrast=t.source_packet(peer, catalog, corpus) if peer else None)
            record = cached(OUT, 'build', packet, t.method.BUILD, t.method.BUILD_SCHEMA, ctx)
            value = record['output']
            kept = value.get('status') == 'keep' and all(s.strip() for s in (
                value['case'], value['skill'], *value['rule'].values()))
            original_cards[source] = record = dict(record, kept=kept)
        return record['output']['case'] if record['kept'] else None

    publication = {}
    with patch.object(t, 'emit', cached):
        for sid, route in routes.items():
            row = targets[sid]
            base = merged[sid]['arms']['two_blind']
            groups = {}
            for arm in ARMS:
                selected = route['original']
                if arm == 'empty':
                    selected = []
                elif arm == 'expert_reindexed':
                    selected = route['reindexed']
                elif arm.endswith('_direct'):
                    selected = [route['designated']]
                notes, delivered = [], []
                for source in selected:
                    note = expert[source] if arm.startswith('expert') and source in expert else ordinary(source)
                    if note:
                        delivered.append(source)
                        notes.append(note)
                packet = dict(problem=row['question'], public_context=row['context'],
                              numbered_student_solution=list(enumerate(row['prediction'].splitlines(), 1)),
                              previous_findings=row['earlier'], independent_checkpoints=row['checkpoints'],
                              historical_notes=notes)
                result = cached(OUT, 'check', packet, t.method.CHECK, t.method.CHECK_SCHEMA, ctx)
                additions, rejected = t.method.publish(result['output'], row['prediction'])
                kept, trace = merge.select(OUT, row['question'], base, additions, ctx)
                diagnoses = base + kept
                if arm in ('empty', 'original_auto'):
                    old_arm = 'empty' if arm == 'empty' else 'case_rag'
                    require(previous[sid][old_arm]['call'] == result['key'] and
                            diagnoses == merged[sid]['arms'][old_arm], 'Control differs from published run')
                groups[arm] = dict(sources=delivered, check=result['key'], state=result['status'],
                                   rejected=rejected, merge=trace, diagnoses=diagnoses)
            publication[sid] = groups
            write(OUT/'questions'/(sid+'.json'), groups)
    write(OUT/'publication.json', publication)


def score(ctx):
    publication = read(OUT/'publication.json')
    rows, old = t.old.originals()
    archive, _ = t.audit.legacy()
    _, known = archive.amended_decisions(t.old.SOURCE, rows)
    known = {**known, **read(DEV/'decisions.json')}
    fresh = {}
    for path in trial.replay.FRESH.glob('gpu*/blind/records/*.json'):
        record = read(path)
        fresh[record['detail']['id']] = path.parents[1]/'judgments'
    decisions = {}
    cfg = t.judge.contract()
    reference = read(CAL/'details.json')['arms']
    details, metrics = {}, {}
    for arm in ARMS:
        results, judgments = [], []
        for sid, groups in publication.items():
            row = rows[sid]
            diagnostics = groups[arm]['diagnoses']
            values = []
            for d in diagnostics:
                messages = t.judge.lines.messages(row, d)
                key = digest([sid, messages])
                if key not in decisions:
                    if key in known:
                        decisions[key] = known[key]
                    else:
                        saved = fresh[sid]/key
                        root = saved.parents[1] if (saved/'result.json').is_file() else OUT/'blind_judge'
                        endpoint = ctx.url or f'http://127.0.0.1:{PORT}/v1'
                        with patch.object(scorer, 'OUT', root.parent if root.name=='blind_judge' else OUT):
                            if root == OUT/'blind_judge':
                                with patch.object(scorer, '_client', ctx.client if ctx.url else None), \
                                     patch.object(scorer, '_tokenizer', ctx.tokenizer):
                                    _, value = scorer.evaluate((key, row, messages, cfg, endpoint))
                                if value is None:
                                    raise t.wire.MissingResponse
                            else:
                                require(read(saved/'request.json')['request']['messages'] == messages,
                                        'Different prior blind decision')
                                rec = read(saved/'result.json')
                                value = rec['value'] or t.p.policy.release.revise_empty_root(row, rec, saved)
                                if value is None:
                                    require(rec['status']=='content_failure', 'Unexpected archive state')
                                    value = dict(location_status='content_failure', span=None, effective_decision=dict(
                                        disposition='unclear', root_ids=[], source_quote='', rationale='Unusable first round.'))
                        decisions[key] = value
                values.append(decisions[key])
            result = t.judge.reuse.location.score_row(row, dict(old[sid,'pure'],diagnostics=diagnostics),
                [v['effective_decision'] for v in values], [v['span'] for v in values])
            if arm in ('empty','original_auto'):
                old_arm = 'empty' if arm == 'empty' else 'case_rag'
                control = next(r for r in reference[old_arm] if r['id']==sid)
                require(result == control, 'Published control score failed to reproduce')
            results.append(result)
            judgments.extend(values)
        details[arm] = results
        metrics[arm] = dict(t.old.step.judge.match.summarize(results), first_pass=t.judge.counts(judgments))
    write(OUT/'decisions.json', decisions)
    write(OUT/'details.json', details)
    write(OUT/'results.json', dict(scores=metrics, retrieval=read(OUT/'retrieval.json'),
                                   publication=sha(OUT/'publication.json'), design=sha(OUT/'plan.json')))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action', choices=('freeze','run','confirm'))
    action = cli.parse_args().action
    t.node.node()
    if action == 'freeze':
        freeze()
    elif action == 'confirm':
        t.node.confirm(OUT, sha(OUT/'plan.json'))
    else:
        plan = read(OUT/'plan.json')
        require(plan['routes'] == sha(OUT/'routes.json') and plan['judge'] == t.judge.contract() and
                all(sha(Path(p)) == h for p,h in plan['inputs'].items()), 'Frozen inputs changed')
        with patch.object(trial,'TRIAL_FILES',CODE), trial.runtime(OUT,(7,6,5,4),PORT) as (ctx, start), \
             patch.object(t,'OUT',OUT):
            for stage in (generate, score):
                try:
                    stage(ctx)
                except t.wire.MissingResponse:
                    start()
                    stage(ctx)


if __name__ == '__main__':
    main()
