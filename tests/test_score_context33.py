import json
import unittest

from rule_framework.verified_resume import digest
from scripts import score_context33 as scorer


def raw(hit):
    return dict(disposition='same_root' if hit else 'other_claim', root_ids=['E1'] if hit else [],
                start_line=1, end_line=1, rationale='sign')


def fixture():
    rows, groups, jobs, first = [], [], {}, {}
    for i in (1, 2):
        sid = str(i)
        rows.append(dict(id=sid, prediction='x=1', roots=[dict(root_id='E1', quote='x=1')],
                         gt=[dict(error_id=sid+'/E1', start_char=0, end_char=3)], unresolved=[]))
        yes, no = sid+'y', sid+'n'
        for key in (yes, no):
            jobs[key] = dict(i=i, diagnosis=dict(message=key, quote='x=1'))
            first[key] = raw(key == yes)
        for arm in scorer.base.ARMS:
            keys = [no] if arm in ('U', 'rules') else [yes, yes, no]
            groups.append(dict(i=i, keys=keys, arm=arm, status='complete', failed=False))
    panel = dict(jobs=jobs, groups=groups)
    spec = dict(primary='judge1', replication='judge2', unit='paper', all_published=True,
                metric='valid_exact_root_set', bootstrap=200, max_positive_drop=.03,
                noninferiority=.03, max_f1_gap=.015, max_gain_gap=.02,
                contrasts=[['V', 'U'], ['linked', 'rules']])
    plan = dict(seed=20261216, study=spec, rows=digest(rows), panel=digest(panel))
    control = dict(codex=dict(judge1=first, judge2=dict(first)))
    full = {k: scorer.base.lines.validate(rows[jobs[k]['i'] - 1], r) for k, r in first.items()}
    prior = {k: full[k[0] + 'n'] for k in first}
    return rows, panel, plan, control, dict(full=full, local=dict(prior), prior=prior)


class ContextComparison(unittest.TestCase):
    def test_deduplication_and_assignment(self):
        result = scorer.score(*fixture())
        json.dumps(result, allow_nan=False)
        self.assertEqual((result['diagnoses'], result['published']), (4, 40))
        self.assertEqual(result['totals']['full']['V']['hits'], 2)
        self.assertEqual(result['totals']['full']['V']['all_published']['f1'], .5)
        for ref in result['comparisons'].values():
            self.assertEqual(ref['full_minus_local']['ci'], [.5, .5])
            self.assertEqual(ref['methods']['full']['vs_peer']['ci'], [0., 0.])
            self.assertTrue(ref['passes'])
            self.assertEqual(ref['methods']['full']['pairs']['matched'], 2)
            for name in ('V-U', 'linked-rules'):
                prior = ref['methods']['prior']['relative']['contrasts'][name]
                self.assertEqual((prior['gain'], prior['reference'], prior['diff']), (0., .5, -.5))
                self.assertFalse(ref['methods']['local']['passes_gain'][name])

    def test_swapping_references_and_cluster_intervals(self):
        rows, panel, plan, control, decisions = fixture()
        control['codex']['judge2']['2y'] = raw(False)
        ref = scorer.score(rows, panel, plan, control, decisions)['comparisons']
        self.assertEqual(ref['judge1']['methods']['full']['scores']['rate'], 1.)
        self.assertEqual(ref['judge2']['methods']['full']['scores']['rate'], .75)
        self.assertEqual(ref['judge2']['full_minus_local']['ci'], [-.5, .5])
        self.assertFalse(ref['judge2']['gates']['context_improves'])
        self.assertEqual(ref['judge2']['methods']['full']['pairs']['extra'], 1)

    def test_invalid_and_unclear_never_match_a_rejection(self):
        rows, panel, plan, control, decisions = fixture()
        decisions['full']['1n'] = scorer.base.fallback('invalid citation')
        decisions['full']['2n'] = scorer.base.lines.validate(rows[1], dict(raw(False), disposition='unclear'))
        result = scorer.score(rows, panel, plan, control, decisions)
        ref = result['comparisons']['judge1']
        self.assertFalse(ref['gates']['accepted'])
        self.assertFalse(ref['passes'])
        self.assertEqual(ref['methods']['full']['scores']['outcomes']['unusable'], 2)
        self.assertEqual(ref['methods']['full']['scores']['strict'], 2)
        self.assertEqual(result['release']['full']['first_pass']['U']['technical_failures'], 1)

    def test_multiple_roots_counted_separately(self):
        _, _, _, _, values = fixture()
        ref = values['full']
        trial = dict(ref, **{'1y': scorer.base.fallback('invalid')})
        trial['2y'] = dict(ref['2y'], effective_decision=dict(disposition='same_root', root_ids=['E1', 'E2']))
        counts = scorer.pair_counts(ref, trial)
        self.assertEqual(counts, dict(reference=2, credited=2, matched=1, missed=0, extra=1,
                                      unusable_diagnoses=1, positives_on_unusable=1))

    def test_missing_or_changed_submission_is_rejected(self):
        rows, panel, plan, control, decisions = fixture()
        del decisions['full']['1n']
        with self.assertRaises(ValueError):
            scorer.score(rows, panel, plan, control, decisions)
        panel['groups'][0]['keys'] = []
        with self.assertRaisesRegex(ValueError, 'Different papers'):
            scorer.score(rows, panel, plan, control, decisions)
