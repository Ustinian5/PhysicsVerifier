"""Original wording only. Blind reading, symmetric allegation matching, one-way conflict check."""
from functools import partial
import json
import re

from rule_framework.verified_resume import digest
from scripts import run_claims33 as run

require = run.require
ROLES = ('reject', 'assert', 'context', 'use')
KINDS = ('specific', 'omission', 'result', 'vague')
VIEWS = ('open', 'open_near', 'locked', 'locked_near')
ORDER = run.base.SEED
# Treat TeX as one phrase. Never divide a formula at a comma or a vertical bar.
FORMULA = re.compile(r'(?s)\\\(.*?\\\)|\\\[.*?\\\]|\$\$.*?\$\$|(?<!\\)\$(?:\\.|[^$\\])+\$')
DIVIDE = re.compile(r'(?<=[.!?;,。！？；，])(?=\s)|\n+|[“”"]|'
                    r'(?=\s+(?:but|whereas|because|since|although|instead|therefore|so|hence|'
                    r'which|while|thus|rather than|if|unless|even assuming|assuming|using|implies)\b)', re.I)


def fragments(text):
    cuts = {0, len(text)}
    last = 0

    def split(start, end):
        for found in DIVIDE.finditer(text, start, end):
            cuts.update(found.span())

    for m in FORMULA.finditer(text):
        split(last, m.start())
        cuts.update(m.span())
        last = m.end()
    split(last, len(text))
    edges = sorted(cuts)
    parts = []
    start = 0
    for end in edges[1:]:
        if re.search(r'\w', text[start:end]):
            parts.append(text[start:end])
            start = end
    if start < len(text):
        if parts:
            parts[-1] += text[start:]
        else:
            parts = [text]
    require(parts and ''.join(parts) == text, 'Text segmentation changed the message')
    return [[i, t] for i, t in enumerate(parts, 1)]


def fields(value, keys):
    require(isinstance(value, dict) and set(value) == set(keys), 'Unexpected fields')


def ids(arr, n, nonempty=False):
    require(isinstance(arr, list) and (not nonempty or arr)
            and all(type(i) is int and 1 <= i <= n for i in arr)
            and len(set(arr)) == len(arr), 'Invalid fragment list')
    return set(arr)


def validate_points(n, value):
    fields(value, ['points'])
    require(isinstance(value['points'], list), 'Missing points')
    for p in value['points']:
        fields(p, (*ROLES, 'kind'))
        require(p['kind'] in KINDS, 'Bad argument type')
        for role in ROLES:
            ids(p[role], n)
    return value


def validate_veto(n, value):
    fields(value, ('status', 'ids'))
    require(value['status'] in ('clear', 'conflict', 'unclear'), 'Bad contradiction status')
    require(bool(ids(value['ids'], n)) == (value['status'] != 'clear'), 'Missing or unexpected evidence')
    return value


def eligible(point, stance):
    return set(point[stance]).difference(*(point[r] for r in ROLES if r != stance))


def validate_match(n, locked, table, value):
    fields(value, ('types', 'links', 'unresolved'))
    kinds = value['types']
    require(isinstance(kinds, dict) and all(v in KINDS for v in kinds.values()), 'Invalid types')
    if locked is not None:
        require(kinds == {}, 'Changed locked types')
    else:
        require(set(kinds) == {str(i) for i in range(1, len(kinds)+1)}, 'Bad point numbers')
    seen = set()
    for field in ('links', 'unresolved'):
        require(isinstance(value[field], list), 'Bad attribution records')
        for rec in value[field]:
            fixed = field == 'links'
            fields(rec, ('statement', 'point', 'ids', 'stance' if fixed else 'possible_stances'))
            s, p = rec['statement'], rec['point']
            require(type(p) is int and 1 <= p <= len(locked if locked is not None else kinds)
                    and s in table and (p, s) not in seen, 'Unknown or repeated reading')
            seen.add((p, s))
            evidence = ids(rec['ids'], n, True)
            stances = [rec['stance']] if fixed else rec['possible_stances']
            require(isinstance(stances, list) and stances and len(stances) == len(set(stances))
                    and set(stances) <= {'assert', 'reject'}, 'Bad stance')
            if locked is not None:
                point = locked[p-1]
                require(evidence <= set().union(*(point[a] for a in stances))
                        and all(evidence & eligible(point, a) for a in stances),
                        'Evidence outside locked stance')
    return value


def task(k, name, row, instruction, packet, validator):
    body = json.dumps(packet, ensure_ascii=False, sort_keys=True, separators=(',', ':')).replace('<|', '\\u003c|')
    messages = [dict(role='system', content=instruction), dict(role='user', content=body)]
    return k, name, row, messages, digest([row['id'], messages]), validator


def primary(rows, panel, proposed, prompts):
    tasks, index = {}, {}
    for k, roots in proposed.items():
        if not roots:
            continue
        d = panel['jobs'][k]
        row = rows[d['i']-1]
        seg = fragments(d['diagnosis']['message'])
        t = task(k, 'blind', row, prompts['blind'], dict(segments=seg), partial(validate_points, len(seg)))
        index[k] = t[4]
        tasks.setdefault(t[4], t)
    return index, sorted(tasks.values(), key=lambda t: digest([ORDER, t[4]]))


def vocabulary(bench, target, seed, include):
    """Program keeps the key and masks both sides of every genuine contrast."""
    source = bench[target]
    own = source['atoms']
    others, comparisons = [], []
    if include:
        for e in source['contrasts']:
            others.extend(bench[e['peer']]['atoms'] if e['peer'] in bench else [e['statement']])
            comparisons.append(dict(shared=e['shared'], distinction=e['axis']))
    texts = sorted(set(own + others), key=lambda s: digest([ORDER, seed, s]))
    table = {f'S{i}': t for i, t in enumerate(texts, 1)}
    # The decoder for this request cannot nominate a neighboring root.
    lookup = {name: own.index(t)+1 for name, t in table.items() if t in own}
    return table, comparisons, lookup


def display(segments, points):
    if points is None:
        return dict(mode='open', segments=segments)
    material = []
    for i, p in enumerate(points, 1):
        selected = set().union(*(p[r] for r in ROLES))
        material.append(dict(p, point=i, segments=[s for s in segments if s[0] in selected],
                             eligible_ids={role: sorted(eligible(p, role)) for role in ('assert','reject')}))
    return dict(mode='locked', arguments=material)


def secondary(rows, panel, proposed, prompts, rubric, first, blind):
    tasks, index = {}, {}
    for k, roots in proposed.items():
        d = panel['jobs'][k]
        row = rows[d['i']-1]
        if not roots:
            continue
        diagnosis = d['diagnosis']
        q = diagnosis['quote']
        locator = q if q.strip() and row['prediction'].count(q) == 1 else None
        seg = fragments(diagnosis['message'])
        points = blind[first[k]].get('points')
        bench = rubric[row['id']]
        by_id = {r['root_id']: r for r in row['roots']}
        index[k] = {}
        for root in sorted(roots):
            card, r = bench[root], by_id[root]
            reference = {v:r[v] for v in ('claim','premises','correct_relation')}
            reference.update(evidence=[a['text'] for a in card['anchors']], conflicts=[card['conflict']])
            t = task(k, 'veto', row, prompts['veto'],
                     dict(segments=seg, locator=locator, reference=reference),
                     partial(validate_veto, len(seg)))
            tasks.setdefault(t[4], t)
            link = dict(veto=t[4])
            for view in VIEWS:
                locked = view.startswith('locked')
                if locked and points is None:
                    link[view] = None
                    continue
                selected = points if locked else None
                table, diff, lookup = vocabulary(bench, root, row['id'], view.endswith('_near'))
                # Both variants use exactly the same keys. Make the types of the
                # empty and nonempty maps explicit without supplying any answer.
                schema = dict(types='{}' if locked else 'point number to specific/omission/result/vague, {} if empty',
                              links='array', unresolved='array')
                t = task(k, view, row, prompts['match'], dict(points=display(seg, selected),
                         locator=locator, statements=table, comparison=diff, output_fields=schema),
                         partial(validate_match, len(seg), selected, table))
                tasks.setdefault(t[4], t)
                link[view] = dict(response=t[4], decode=lookup)
            index[k][root] = link
    return index, sorted(tasks.values(), key=lambda t: digest([ORDER, t[4]]))


def coverage(routes, points, decision, decode):
    """AND within one argument, OR across routes. Missing is not uncertain."""
    kinds = decision['types'] if points is None else {str(i): p['kind'] for i,p in enumerate(points, 1)}
    facts = {int(p): set() for p in kinds}
    for field in ('links','unresolved'):
        for rec in decision[field]:
            if rec['statement'] not in decode:
                continue
            signs = [rec['stance']] if field == 'links' else rec['possible_stances']
            n = str(decode[rec['statement']])
            facts[rec['point']].update(('+' if sign == 'assert' else '-')+n for sign in signs)
        for j, path in enumerate(routes):
            for p, terms in facts.items():
                if kinds[str(p)] in path['kinds'] and set(path['terms']) <= terms:
                    return dict(coverage='present' if field == 'links' else 'unclear', point=p, route=j+1)
    return dict(coverage='absent')


def verdict(cover, veto):
    if cover == 'absent' or veto == 'conflict':
        return 'reject'
    if cover == 'unclear' or veto == 'unclear':
        return 'unclear'
    return 'credit'


def outcome(row, decisions):
    if 'failure' in decisions.values():
        return run.base.fallback('Technical failure on at least one required reading')
    if 'unclear' in decisions.values():
        return run.base.lines.validate(row, dict(disposition='unclear', root_ids=[],
            start_line=None, end_line=None, rationale='Unresolved attribution or objection'))
    approved = {r for r,v in decisions.items() if v == 'credit'}
    return run.policy.project(row, approved, 'Evidence attribution with no material contradiction.')


def resolve(rows, panel, first, rubric, index, blind, pairs, answers):
    results = {view:dict(first) for view in VIEWS}
    trace = {}
    for k, refs in pairs.items():
        row = rows[panel['jobs'][k]['i']-1]
        trace[k] = {}
        for root, link in refs.items():
            vet = answers[link['veto']]
            record = trace[k][root] = {}
            for view in VIEWS:
                item = link[view]
                match = answers[item['response']] if item else {}
                if 'links' not in match or 'status' not in vet:
                    record[view] = dict(decision='failure')
                    continue
                points = blind[index[k]]['points'] if view.startswith('locked') else None
                c = coverage(rubric[row['id']][root]['routes'], points, match, item['decode'])
                record[view] = dict(c, veto=vet['status'], decision=verdict(c['coverage'],vet['status']))
        for view in VIEWS:
            results[view][k] = outcome(row, {r: rec[view]['decision'] for r,rec in trace[k].items()})
    return results, trace
