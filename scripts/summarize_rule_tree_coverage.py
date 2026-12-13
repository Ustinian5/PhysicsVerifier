"""Summarize the frozen 99-paper coverage audit without judging predictions again."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


RECORD = Path(__file__).resolve().parents[1] / 'experiments' / 'rule_tree_coverage_99.json'


def summarize(data):
    cases = data['cases']
    delivered = [rid for case in cases.values() for rid in case['given_ids']]
    eligible = [c['eligible'] for c in cases.values() if c['given_ids']]
    counts = dict(papers=len(cases), with_roots=sum(bool(c['roots']) for c in cases.values()),
                  roots=sum(len(c['roots']) for c in cases.values()), queries_ok=len(eligible),
                  delivered=len(delivered), distinct=len(set(delivered)), median_pool=median(eligible))
    common = set(data['common_words'])
    counts['both_domains_common_terms_only'] = sum(
        len(c['domain_terms']) == 2 and all(set(terms) <= common for terms in c['domain_terms'].values())
        for c in cases.values())
    return dict(corpus=counts, Gemini_direct_split=pilot_overlap(data),
                **{m: compare(cases, m) for m in ('120B', 'Gemini')})


def pilot_overlap(data):
    """Check the unchanged leaf IDs, without pooling B1 and direct-pass scores."""
    cases = data['cases']
    pilot = json.loads(RECORD.with_name('gemini_direct20_result.json').read_text(encoding='utf-8'))
    assert pilot['catalog_sha256'] == data['source_sha256']['published_catalog']
    tested = {row[0] for row in pilot['per_question']}
    assert len(tested) == 20 and tested <= cases.keys()
    for sid in tested:
        assert pilot['ordered_delivery_ids'].get('rule_tree_' + sid, []) == cases[sid]['given_ids']
    result = {}
    for name, papers in [('tested', tested), ('remaining', cases.keys() - tested)]:
        counts = [sum(r['given'][0] == 'D' for r in cases[s]['roots'].values()) for s in papers]
        result[name] = dict(papers=len(papers), with_direct=sum(n > 0 for n in counts), direct=sum(counts))
    return result


def compare(cases, model):
    arms = {arm: Counter() for arm in ('pure', 'empty', 'tree')}
    changes = {grade: Counter() for grade in 'DPN'}
    missed, outside, lost, control, delivery = Counter(), Counter(), Counter(), Counter(), Counter()
    by_type = defaultdict(Counter)
    by_paper = defaultdict(set)
    sensitivity = [Counter(), Counter()]
    for sid, case in cases.items():
        sent, roots = case['given_ids'], case['roots']
        assert len(sent) in (0, 6) and len(set(sent)) == len(sent)
        assert set(case['cited_ids']).issubset(sent)
        pure, empty, tree = case['outcomes'][model]
        for arm, (status, published, hits) in zip(arms, (pure, empty, tree)):
            assert len(hits) <= published and len(hits) == len(set(hits)) and set(hits) <= roots.keys()
            assert (status == 'query_failed') == (arm != 'pure' and not sent)
            arms[arm].update(hits=len(hits), published=published, unmatched=published-len(hits),
                             published_on_zero_root=published if not roots else 0)
        for key, row in roots.items():
            grade, rid, _ = row['given']
            other, alt, _ = row['other']
            assert (grade in 'DP') == bool(rid) and (not rid or rid in sent)
            assert (other in 'DP') == bool(alt) and alt not in sent
            assert (grade == 'D') == (other == '-')
            if alt:
                assert (row['blocked_at'] == 'no_query') == (not sent)
                if sent:
                    assert (row['blocked_at'] == 'domain') == (row['other_domain'] not in case['domain_terms'])
            before, after = key in pure[2], key in tree[2]
            change = ('kept' if after else 'lost') if before else ('added' if after else 'missed')
            changes[grade][change] += 1
            kind = by_type[row['type']]
            kind['roots'] += 1
            if change == 'lost':
                reason = tree[0] if tree[0] != 'ok' else 'silent' if not tree[1] else 'published'
                lost[reason] += 1
                state = empty[0] if empty[0] != 'ok' else 'hit' if key in empty[2] else 'miss'
                control[state] += 1
            if before:
                continue
            direct = 'D' in (grade, other)
            kind.update(pure_misses=1, found_direct=int(direct), delivered_direct=int(grade == 'D'))
            missed['D' if direct else 'P' if 'P' in (grade, other) else 'N'] += 1
            for review, grades in zip(sensitivity, row['prior_grades']):
                review.update(found=int('D' in grades), sent=int(grades[0] == 'D'),
                              added=int(grades[0] == 'D' and after))
            if direct:
                by_paper['found'].add(sid)
            if grade == 'D':
                by_paper['sent'].add(sid)
                delivery.update(sent=1, hit=int(after))
            elif other == 'D':
                outside[row['blocked_at']] += 1
                by_paper['blocked'].add(sid)
    return dict(arms=arms, changes_by_delivered_grade=changes, pure_misses_by_library_grade=missed,
                direct_delivery_on_misses=delivery, missed_witness_blocked_at=outside,
                papers_with_pure_misses={k: len(v) for k, v in by_paper.items()},
                lost_tree_output=lost, lost_empty_control=control, by_type=by_type,
                initial_and_second_review_on_misses=sensitivity)


if __name__ == '__main__':
    record = json.loads(RECORD.read_text(encoding='utf-8'))
    totals = summarize(record)
    if totals != record['summary']:
        raise ValueError('Published summary differs from the per-root audit')
    print(json.dumps(totals, ensure_ascii=False, indent=2))
