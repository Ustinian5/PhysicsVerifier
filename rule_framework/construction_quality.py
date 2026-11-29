"""Shared output contracts for the small construction-quality study."""


def fields(properties):
    return dict(type='object', properties=properties, required=list(properties), additionalProperties=False)


TEXT = {'type': 'string', 'minLength': 1}
CHECK = fields(dict(when=TEXT, test=TEXT, accepts=TEXT))
BUILD = fields(dict(decision=dict(type='string', enum=['established', 'unsupported', 'unresolved']),
                    source_check=TEXT, check={'anyOf': [CHECK, {'type': 'null'}]}))
BLIND = fields(dict(decision=dict(type='string', enum=['violation', 'consistent', 'not_applicable', 'unresolved']),
                    evidence=TEXT))


def validate(data, kind):
    schema = BUILD if kind == 'build' else BLIND
    if not isinstance(data, dict) or set(data) != set(schema['required']):
        raise ValueError('Unexpected output fields')
    if data['decision'] not in schema['properties']['decision']['enum']:
        raise ValueError('Unexpected decision')
    text = data['source_check' if kind == 'build' else 'evidence']
    if not isinstance(text, str) or not text.strip():
        raise ValueError('Missing supporting explanation')
    if kind == 'build' and data['check'] is not None:
        item = data['check']
        if (data['decision'] != 'established' or not isinstance(item, dict) or set(item) != set(CHECK['required'])
                or any(not isinstance(s, str) or not s.strip() for s in item.values())):
            raise ValueError('Invalid candidate for the source decision')


RECONSTRUCTION = fields(dict(requested=TEXT, student=TEXT, independent_check=TEXT))
ESTABLISHED = fields(dict(decision={'enum': ['established']}, source_check=TEXT,
                          check={'anyOf': [CHECK, {'type': 'null'}]}))
WITHHELD = fields(dict(decision={'enum': ['unsupported', 'unresolved']}, source_check=TEXT,
                       check={'type': 'null'}))
CONDITIONAL_BUILD = dict(anyOf=[ESTABLISHED, WITHHELD])

RECONSTRUCT_PROMPT = """Read the public physics problem and the student's complete solution. Work out what the question asks and independently check the calculation or reasoning around the highlighted lines. Follow the student's definitions and later corrections. For an apparent omission, inspect the complete solution. Compare expressions algebraically, numerically or through the relevant physical law. If the wording permits two different physical quantities or lacks a necessary condition, explain which conclusions each interpretation supports.

Return one English JSON object. In requested, state the public deliverable. In student, identify the relevant lines and what they actually do. In independent_check, show the shortest calculation or argument that tests that step and state its scope."""

RECONCILE_PROMPT = """Decide whether the proposed historical accusation survives an independent physics check. You have the public task, complete student answer, construction reference, proposed accusation and a separate reconstruction by another session of the same model. Verify the reconstruction yourself. Judge only the physical issue alleged. A different genuine flaw belongs to a different record.

For a claimed omission, identify the public instruction requiring it. A point in the marking guide alone does not make an intermediate method or phrase mandatory. For a discrepancy, put the two expressions under the same definitions, units, limits and boundary conditions, then test whether they disagree. Check what the cited lines actually do. Two reasonable readings that give different answers warrant unresolved unless the public task selects one. If the allegation fails, explain the counterexample using this answer.

Return one English JSON object. decision is established, unsupported or unresolved. source_check gives the decisive comparison and distinguishes an error in a step from its effect on the final answer. For an established error, check may contain one transferable test with when (facts necessary to apply it), test (the calculation or observation that demonstrates a violation) and accepts (a correct alternative). The test must work using only a new problem and its submitted solution. Use null if no transferable test follows. For unsupported or unresolved, check is null."""

APPLICATION_PROMPT = """Apply the supplied historical check to the current problem and quoted solution passage. Inspect its assumptions, recompute the relation under the student's definitions, and accept equivalent methods and units. Return violation for a demonstrated contradiction within the check, consistent for an applicable check that passes, not_applicable when this passage lacks the operation or physical conditions the check requires, or unresolved when information needed to distinguish these possibilities is missing. Evaluate only the quoted passage.

Return one English JSON object containing decision and evidence. Give the calculation or quote that supports the decision."""


PASSAGE_PROMPT = """Check the submitted passage from a student's solution to the current physics problem. Decide whether the passage makes a demonstrable local physics or calculation error. Check the work in its own units and conventions. Any supplied historical material describes a different problem and can be mistaken. Account for equivalent forms, approximations and rounding.

Return one English JSON object containing decision and evidence. Use violation for an established local error, consistent when the passage checks out, or unresolved when essential information is missing. Support the decision with a calculation or an identifiable statement from the passage."""


def candidate_views(source, root_id, domain, topic, result):
    """Project one eligible 120B output into three traceable pilot views, without rewriting its physics."""
    validate(result, 'build')
    if result['decision'] != 'established' or result['check'] is None:
        return None
    from rule_framework.verifier_english import QUESTION, ANSWER
    key = source['id'] + '/' + root_id
    check = result['check']
    method = '\n'.join(f'{label}: {check[field]}' for label, field in (
        ('Applies when', 'when'), ('Test', 'test'), ('Accepts', 'accepts')))
    case = QUESTION + source['question']
    if source.get('context'):
        case += '\nPublic context\n' + source['context']
    case += (ANSWER + source['prediction'] + '\n\nVerified historical claim\n' + result['source_check']
             + '\n\nTransferable check\n' + method)
    return dict(root=key, rag=case, skill=dict(root=key, text=method),
                tree_leaf=dict(root=key, domain=domain, topic=topic, text=method))


FACTS = fields(dict(public_task=TEXT, student_claim=TEXT, physical_check=TEXT,
                    arithmetic={'type': 'array', 'maxItems': 3, 'items': TEXT}))
VERDICT = fields(dict(evidence=TEXT, verdict={'type': 'string', 'enum': ['confirmed', 'rejected', 'indeterminate']}))
METHOD = fields(dict(methods={'type': 'array', 'maxItems': 1, 'items': CHECK}))

FACT_PROMPT = """Independently check a passage in a physics solution. Read the public question and complete answer. Identify the requested observable, the student's definitions and the operation in the highlighted lines. Read forward for a correction. Work out whether that operation follows from the premises. If the lines only introduce the question, examine the completed answer for the actual deliverable.

Return one English JSON object. public_task states what the question asks. student_claim describes the student's step, including its location. physical_check gives an independent derivation or an equivalent valid reading. In arithmetic put up to three constant arithmetic expressions for decisive numerical equalities, copied from the operands of the calculation before its result. The program evaluates these. Use decimal or scientific literals, pi, sqrt, parentheses, +, -, *, / and **. Use an empty list for symbolic or qualitative arguments."""

VERDICT_PROMPT = """Evaluate only the cited accusation about the historical student answer. You have the actual public question and complete solution, a separate reconstruction, the full construction reference, and numeric evaluations of expressions proposed by that reconstruction. Check that the evaluated operands and units are the ones in the solution. The reconstruction and prior accusation are fallible. Match the student's own definitions and later corrections. If two methods are claimed to disagree, reduce them to the same observable. An allegation of missing work must identify a deliverable the public question actually requests. Where the public wording allows two different observables, explicitly distinguish them.

Return one English JSON object. Write evidence first: show the decisive relation or named deliverable and the student's result. State which part of the allegation follows, including the direction of any effect you report. Always supply evidence, including for rejected and uncertain claims. Then give verdict: confirmed for a demonstrated error in this claim, rejected when the cited step is valid or the alleged requirement is only a grading preference, indeterminate when the available problem does not decide the claim."""

DISTILL_PROMPT = """Turn this established local physics error into one short method a verifier could apply to a different submitted solution. The verifier sees the new problem and the new student's solution. Give the necessary physical conditions, the concrete calculation or observable contradiction, and an equivalent correct method or convention it should accept. Keep universal relations and units. Use a tolerance only when implied by significant figures or an explicit approximation. Leave out historical numbers, grading preferences, and particular answer keys.

Return an English JSON object with methods, an array of zero or one object with when, test and accepts. Use an empty array if the source supports no transferable check."""


def validate_stage(data, stage):
    schemas = {'reconstruct': RECONSTRUCTION, 'facts': FACTS, 'verdict': VERDICT, 'method': METHOD}
    if not isinstance(data, dict) or set(data) != set(schemas[stage]['required']):
        raise ValueError('Unexpected phase output fields')
    for key, value in data.items():
        if key in ('methods', 'arithmetic'):
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Missing text in ' + key)
        if stage != 'reconstruct' and value.strip().lower() in {'n/a', 'none', 'null'}:
            raise ValueError('Empty evidence placeholder in ' + key)
    if stage == 'facts' and (not isinstance(data['arithmetic'], list) or len(data['arithmetic']) > 3
                             or not all(isinstance(x, str) for x in data['arithmetic'])):
        raise ValueError('Invalid arithmetic requests')
    if stage == 'verdict' and data['verdict'] not in VERDICT['properties']['verdict']['enum']:
        raise ValueError('Invalid source verdict')
    if stage == 'method':
        methods = data['methods']
        if not isinstance(methods, list) or len(methods) > 1:
            raise ValueError('Invalid number of methods')
        if methods:
            validate(dict(decision='established', source_check='validated', check=methods[0]), 'build')
            if methods[0] is None:
                raise ValueError('Empty method')
