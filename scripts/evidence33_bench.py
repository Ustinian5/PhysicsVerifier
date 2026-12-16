"""Compile the blind supplement. No published critique or judgment is used to set a rule."""
import re
from pathlib import Path

from rule_framework.verified_resume import read, sha, digest
from scripts import run_context33 as parent

ROOT = Path('results/local_judge33_evidence_20261216')
DESIGN = Path('experiments/diagnosis_evidence.md')
require, write = parent.run.require, parent.write


def prompts():
    texts = [part.split(chr(96)*3)[0].strip() for part in DESIGN.read_text().split(chr(96)*3+'text')[1:]]
    require(len(texts) == 5, 'Unexpected prompt source')
    return dict(zip(('author', 'audit', 'blind', 'match', 'veto'), texts, strict=True))


def packet(i, row, cards, options):
    data = read(ROOT.parent / parent.run.base.NAME / 'author' / f'{i:02}' / 'packet.json')
    data.pop('instruction')
    require(all(data[k] == row[v] for k, v in dict(
        active='roots', solution='prediction', problem='question', context='context').items()),
        'Mismatch between full reference input and frozen paper')
    return dict(data, cards=cards[row['id']], options=options[row['id']])


def checked_text(x):
    require(isinstance(x, str) and x.strip() and '<|' not in x, 'Invalid text')
    return x.strip()


def path_terms(path, n):
    require(isinstance(path, list) and path, 'Missing conjunction')
    omission = path[0].startswith('o')
    entries = [path[0][int(omission):], *path[1:]]
    require(all(re.fullmatch(r'[+-][1-9]\d*', x) and int(x[1:]) <= n for x in entries)
            and len({x[1:] for x in entries}) == len(entries), 'Invalid or contradictory path')
    return dict(terms=entries, kinds=['specific', 'omission'] if omission else ['specific'])


def excerpt(text, start, stop):
    lines = text.splitlines()
    require(1 <= start <= stop <= len(lines), 'Invalid lines')
    return checked_text('\n'.join(lines[start-1:stop]))


def compile_paper(data, entries):
    roots = {r['root_id']: r for r in data['active']}
    require(set(roots) == set(entries) == set(data['cards']), 'Missing reference ID')
    bench, seen = {}, set()
    for k, root in roots.items():
        item = entries[k]
        require(set(item) == {'scope', 'atoms', 'routes', 'near', 'conflict'}, f'Wrong fields {k}')
        atoms = item['atoms']
        require(isinstance(atoms, list) and len(atoms) >= 2 and len(set(atoms)) == len(atoms),
                'Need distinct statements')
        paths = [path_terms(p, len(atoms)) for p in item['routes']]
        require(paths and isinstance(item['near'], list), 'Empty path list')
        card = data['cards'][k]
        anchors = []
        for j, ev in enumerate(card['evidence'], 1):
            if ev['role'] in ('source', 'repeated_use'):
                fragment = excerpt(data['solution'], *ev['lines'])
                anchors.append(dict(index=j, lines=ev['lines'], role=ev['role'], text=fragment, sha=digest(fragment)))
        require(anchors and data['solution'].count(root['quote']) == 1, 'Missing unique source')
        bench[k] = dict(root_id=k, scope=checked_text(item['scope']), atoms=list(map(checked_text, atoms)),
                        routes=[dict(p, anchors=[a['index'] for a in anchors]) for p in paths],
                        conflict=checked_text(item['conflict']), anchors=anchors,
                        basis=data['basis'][k], contrasts=[])
    for k, item in entries.items():
        for raw in item['near']:
            other, shared, axis, left, right, both, *extra = map(checked_text, raw)
            edge = tuple(sorted((k, other)))
            require(k != other and edge not in seen, 'Duplicate or self contrast')
            seen.add(edge)
            contrast = dict(peer=other, shared=shared, axis=axis, own_only=left, peer_only=right, both=both)
            if other in bench:
                require(not extra, 'Scored neighbor must refer to own propositions')
                bench[other]['contrasts'].append(dict(contrast, peer=k, own_only=right, peer_only=left))
            else:
                match = re.fullmatch(r'L(\d+)-(\d+)', other)
                require(match and len(extra) == 1, 'Unbound non-scoring statement')
                text = excerpt(data['solution'], *map(int, match.groups()))
                contrast.update(quote=text, sha=digest(text), statement=extra[0])
            bench[k]['contrasts'].append(contrast)
    for item in bench.values():
        item['contrasts'].sort(key=lambda v: v['peer'])
    return bench


def load_piece(folder, i):
    return read(ROOT / folder / f'{i:02}.json')


def review(i, data, final):
    name = f'{i:02}.json'
    draft, blind, audit = (load_piece(x, i) for x in ('author', 'blind', 'audit'))
    require(sha(ROOT/'author'/name) == audit['source'] and sha(ROOT/'blind'/name) == audit['blind'],
            'Review source changed')
    require(set(draft) == set(blind) == set(audit['review']) == set(data['cards']), 'Incomplete review')
    changes = {}
    resolved = ROOT/'resolution'/name
    if resolved.exists():
        result = read(resolved)
        require(result['audit'] == sha(ROOT/'audit'/name), 'Changed audit')
        changes = result['review']
    result = {}
    for k, item in audit['review'].items():
        checked_text(blind[k])
        checked_text(item['reason'])
        require(item['decision'] in ('accept','revise','unresolved'), 'Unknown review')
        if item['decision'] == 'accept':
            require(not item['patch'], 'Undeclared revision')
        elif final:
            require(k in changes, 'Missing independent resolution for '+k)
        patch = item['patch']
        if k in changes:
            checked_text(changes[k]['reason'])
            patch = changes[k]['patch']
        result[k] = dict(draft[k], **patch)
    require(set(changes) <= set(draft), 'Unknown revised root')
    return result


def build(rows, final=True):
    cards = read(parent.ROOT/'cards.json')
    options = read(ROOT.parent/parent.run.NAME/'claims.json')
    bench, receipts = {}, {}
    for i, row in enumerate(rows, 1):
        data = packet(i, row, cards, options)
        require(load_piece('packets', i) == data, 'Blind packet changed')
        try:
            bench[row['id']] = compile_paper(data, review(i, data, final))
        except Exception as exc:
            raise ValueError(f'Supplement {i}: {exc}') from exc
        receipts[row['id']] = {part: sha(ROOT/part/f'{i:02}.json')
                               for part in ('packets','author','blind','audit','resolution')
                               if (ROOT/part/f'{i:02}.json').exists()}
    return bench, receipts
