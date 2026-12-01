from scripts import run_small_rag_study as study


class ClearScreen:
    def matches(self, record):
        return []


def test_each_author_publishes_independently_from_the_whole_cohort():
    rows = {s:dict(question='A physics exercise on ' + s, prediction='A student solution.') for s in ('x', 'y', 'z')}
    screens = (ClearScreen(), ClearScreen(), set())
    reviews = {
        'x': dict(status='error_found', audit=dict(status='error_found', key_errors=['induced charge'])),
        'y': dict(status='no_error_found', audit=dict(status='no_error_found', key_errors=[])),
        'z': dict(status='invalid', audit=None),
    }
    changed = dict(reviews, y=dict(status='error_found', audit=dict(status='error_found', key_errors=['capacitance'])))
    def included(values, policy):
        return [v['id'] for v in study.case_documents(values, rows, policy, screens)]
    assert included(reviews, 'all_valid') == included(changed, 'all_valid') == ['x', 'y']
    assert included(reviews, 'errors') == ['x']
    assert included(changed, 'errors') == ['x', 'y']


def test_queries_search_one_shared_index_and_can_return_different_rankings():
    def articles(reviews):
        return [study.t.document(k, 'Physics exercise', v) for k,v in reviews.items()]
    public = {'first':dict(question='test one', queries=['lens']),
              'second':dict(question='lens', queries=[])}
    for notes, expected in [
        ({'x':'lens', 'y':'lens focus', 'z':'torque'}, ['x', 'y']),
        ({'x':'torque', 'y':'lens focus', 'z':'lens'}, ['z', 'y']),
    ]:
        groups = study.retrieve(articles(notes), public)
        assert [[h['id'] for h in row['hits']] for row in groups.values()] == [expected, expected]
        assert groups['first']['fallback'] is False and groups['second']['fallback'] is True
