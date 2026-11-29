"""Pair the new libraries with the frozen blind baseline and library-independent queries."""
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from scripts import run_aligned_step_evaluation as step
from scripts import run_structured_final as structured

final, vr, require = structured.final, step.vr, step.require
STEP_PLAN = '2072905a732781680bd9be371fe9b03d60696975037fd6ab625c0e55ce8a85ba'
FINAL_PLAN = '3b4b9d585f91f7c7c6563d2cffc954b9538bad6b27dffdabd92cec5290866863'
FINAL_REPLAY = 'e551812391b49c2c05fcf904e785f23e337df0511ce7f4284fa69694fb1ea705'


def link_frozen(target, source):
    original = source.resolve(strict=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.is_symlink():
        target.symlink_to(original)
    require(target.resolve(strict=True) == original, 'Incorrect frozen evidence link')


def step_prefixes(out, previous, plan):
    require(vr.sha(previous/'plan.json') == STEP_PLAN, 'Different frozen step comparison')
    c, old = plan['configuration'], vr.read(previous/'plan.json')['configuration']
    keys = ('model','fixed_harmony_date','online_reference_visible','controls','sample_ids','limits',
            'budget_limits','prepare_instruction','query_max_tokens','prompt_profile')
    require(all(c[k] == old[k] for k in keys), 'Different blind step preparation')
    rows = c['controls'] + [r for r in vr.read(out/'inputs.json') if r['id'] in c['sample_ids']]
    for row in rows:
        relative = Path('queries')/vr.digest(row['id'])[:24]
        original = previous/relative
        raw = vr.read(original/'raw.json')
        req, response = vr.read(original/'request.json'), vr.read(original/'response.json')
        require(req['request_sha256'] == step.base.r.sha256_value(req['request']) and
                req['request']['messages'] == step.base.p.query_messages(row, english=True) and
                response['raw_sse_sha256'] == vr.sha(original/'raw.json') and
                raw['model'] == req['request']['model'] == step.base.r.EXPECTED_MODEL and
                response['model_ids'] == [step.base.r.EXPECTED_MODEL],
                'Different original step query or response')
        for name in ('request.json','raw.json','response.json'):
            link_frozen(out/relative/name, original/name)
        # Invalid shared queries are reproduced by the ordinary failure recorder from the same raw response.
        effective = Path('effective_inputs')/(vr.digest(raw['prompt_token_ids'])+'.json')
        final.immutable(out/effective, vr.read(previous/effective))


def final_comparison(out, previous, inputs, results, library):
    require(vr.sha(previous/'plan.json') == FINAL_PLAN and vr.sha(previous/'offline_replay.json') == FINAL_REPLAY,
            'Different frozen structured final-answer comparison')
    archive = vr.read(previous/'plan.json')
    require(vr.digest(archive['configuration']) == archive['configuration_sha256'] ==
            vr.read(previous/'offline_replay.json')['configuration_sha256'], 'Different archived final plan')
    inputs.mkdir(parents=True, exist_ok=True)
    if not (inputs/'plan.json').exists():
        final.prepare(inputs, results, material_parent=library)
    cfg = final.verify(inputs)['configuration']
    old = archive['configuration']
    keys = ('model','contract','eligible_ids','held_ids','registered_questions','limits','fixed_harmony_date',
            'prompt_profile','online_reference_visible','frozen_benchmark')
    require(all(cfg[k] == old[k] for k in keys) and
            all(cfg['released_files'][k] == old['released_files'][k] for k in
                ('pilot_inputs','bench_release','labels_private','inputs','dispositions')) and
            old['output_formats']['query'] == structured.fmt.QUERY and
            old['output_formats']['verdict'] == structured.fmt.VERDICT, 'Different blind final inputs or output formats')
    formats = dict(old['output_formats'], parent_plan_sha256=vr.sha(inputs/'plan.json'),
                   library_acceptance_sha256=vr.sha(library/'construction_acceptance.json'))
    for n, h in formats['code'].items():
        source = structured.PLUGIN.parent if n in (structured.PLUGIN.name, Path(structured.fmt.__file__).name) else Path(__file__).parent
        require(vr.sha(source/n) == h, 'Structured decoding code changed')
    cfg = dict(cfg, api_base=old['api_base'], output_formats=formats, blind_request_source_sha256=FINAL_PLAN)
    for k in cfg['released_files']:
        link_frozen(out/(k+'.json'), inputs/(k+'.json'))
    final.immutable(out/'plan.json', dict(configuration=cfg, configuration_sha256=vr.digest(cfg)))
    return final.verify(out), archive


@contextmanager
def paired_final_requests(out, previous, plan, archive):
    """Only the direct pure CHECK and shared PREPARE can point to a previous response."""
    folders = {}
    for phase, name in [('pilot','pilot_inputs'),('formal','inputs')]:
        rows = vr.read(out/(name+'.json'))
        if phase == 'formal':
            rows = final.eligible_inputs(rows, plan['configuration'])
        for row in rows:
            key = vr.digest(row['id'])[:24]
            for suffix in (Path('queries')/key, Path('pure')/key/'check'):
                relative = phase/suffix
                require((previous/relative/'result.json').is_file(), 'Missing frozen blind response')
                link_frozen(out/relative, previous/relative)
                folders[out/relative] = (previous/relative).resolve(strict=True)
    with structured.constrained_transport():
        saved = final.saved_request

        def read(folder, messages, max_tokens, validator, current, **kwargs):
            if folder in folders:
                require(current == plan and folder.resolve(strict=True) == folders[folder], 'Blind replay binding changed')
                return saved(folders[folder], messages, max_tokens, validator, archive, **kwargs)
            return saved(folder, messages, max_tokens, validator, current, **kwargs)

        with patch.object(final, 'saved_request', read):
            yield
