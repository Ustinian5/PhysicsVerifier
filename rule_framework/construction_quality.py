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


def validate_stage(data, stage):
    schemas = {'reconstruct': RECONSTRUCTION, 'facts': FACTS, 'verdict': VERDICT, 'grounded_verdict': GROUNDED_VERDICT, 'method': METHOD, 'abstraction': ABSTRACTION}
    if not isinstance(data, dict) or set(data) != set(schemas[stage]['required']):
        raise ValueError('Unexpected phase output fields')
    for key, value in data.items():
        if key in ('methods', 'arithmetic') or (key == 'public_requirement' and value is None):
            continue
        if not isinstance(value, str) or not value.strip():
            raise ValueError('Missing text in ' + key)
        if stage != 'reconstruct' and value.strip().lower() in {'n/a', 'none', 'null'}:
            raise ValueError('Empty evidence placeholder in ' + key)
    if stage == 'facts' and (not isinstance(data['arithmetic'], list) or len(data['arithmetic']) > 3
                             or not all(isinstance(x, str) for x in data['arithmetic'])):
        raise ValueError('Invalid arithmetic requests')
    if stage == 'grounded_verdict' and data['basis'] not in GROUNDED_VERDICT['properties']['basis']['enum']:
        raise ValueError('Invalid basis')
    if stage in ('verdict', 'grounded_verdict') and data['verdict'] not in VERDICT['properties']['verdict']['enum']:
        raise ValueError('Invalid source verdict')
    if stage == 'method':
        methods = data['methods']
        if not isinstance(methods, list) or len(methods) > 1:
            raise ValueError('Invalid number of methods')
        if methods:
            validate(dict(decision='established', source_check='validated', check=methods[0]), 'build')
            if methods[0] is None:
                raise ValueError('Empty method')


GROUNDED_VERDICT = fields(dict(evidence=TEXT, basis={'enum':['contradiction','missing_deliverable','no_demonstration']},
                               public_requirement={'anyOf':[TEXT, {'type':'null'}]},
                               verdict=VERDICT['properties']['verdict']))

GROUNDED_PROMPT = """Test one historical accusation against the student's submitted solution. Start with the public question and the independent reconstruction. Work out what the student actually asserted, under which definitions and for which observable. Use the complete construction reference to check that reasoning. Verify numerical operands against the student's text; a pair of evaluated sides may differ by rounding.

A physical contradiction needs a derivation from the public conditions that fails on this student's step. A ratio between the student's result and a reference number cannot establish a mechanism. If the public task allows distinct physical observables and the student's interpretation is valid for one of them, give indeterminate unless the wording selects the intended one. For a missing deliverable, quote the public instruction that requests that deliverable or logically requires the missing case. A request to compute a quantity does not require naming an intermediate method or distribution. If an alternative derivation supplies the requested observable, reject the omission accusation. Evaluate the stated cause even when a different part of the answer is wrong.

Return one English JSON object. evidence gives the decisive calculation or contrast in all cases. basis is contradiction, missing_deliverable, or no_demonstration. public_requirement is a verbatim excerpt of the public question for a claimed missing deliverable and null otherwise. verdict is confirmed if the alleged error follows, rejected if the allegation fails on this solution, or indeterminate if the available facts do not settle the claim."""


ABSTRACTION = fields(dict(operation=TEXT, necessary_conditions=TEXT, invariant=TEXT, valid_alternative=TEXT))

ABSTRACT_PROMPT = """A source review has already established a local mistake. Describe the smallest operation that broke in a way that can be instantiated on a second, unseen problem. Some numerical data have been replaced by role tokens. They are historical inputs and results; do not reconstruct them. Identify which parts of the apparatus, proper names, numerical answers and downstream consequences can be changed while preserving this exact mistake. Leave those incidental details out of the output. Retain a physical object or geometry only when changing it invalidates the governing relation.

Write an English JSON object. operation names the action being checked, necessary_conditions states its physical or mathematical prerequisites, invariant gives a symbolic relation or observable comparison in quantities supplied by the new solution, and valid_alternative gives a different valid route or notation. Use symbols or quantity names for all measured values, a real relation for the check, and no invented tolerance."""


def mask_case_values(evidence):
    """Hide measured decimal / multi-digit case values on the abstraction path, retaining small symbolic factors."""
    import re
    number = r'(?<![A-Za-z0-9_])(?:\d+(?:[.,]\d+)?|\.\d+)(?:…|\.\.\.)?'
    power = r'(?:\s*[×·*]\s*10\s*(?:\^\s*\{?[+−–\-]?\d+\}?|[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+)|[Ee][+\-]?\d+)'
    identities = {}

    def replace(match):
        value = match.group()
        if value.isdigit() and len(value) == 1:
            return value
        if value not in identities:
            identities[value] = '[source value ' + str(len(identities) + 1) + ']'
        return identities[value]

    return re.sub(number + '(?:' + power + ')?', replace, evidence)


def check_from_basis(basis):
    """Bind a 120B-authored relation to the current student's work without another rewrite."""
    validate_stage(basis, 'abstraction')
    return dict(when=basis['necessary_conditions'],
                test='Use the quantities claimed in the submitted solution to test this relation. ' + basis['invariant'],
                accepts=basis['valid_alternative'])


REPLAY_REPAIR = """Repair a historical checking method that missed its own verified error. Examine the actual student's step, complete construction reference, established finding, failed method and failed application on that same source. Find how an answer with this mistake could pass the old test. Produce a discriminating check of the quantity the student actually reported. Require evidence that would distinguish correct execution from merely writing the right formula. For a numerical result, use a short independent estimate, bracket or inverse substitution that can expose a wrong magnitude; specify which observed value enters it. For a qualitative claim, use a physical consequence that differs under the two interpretations.

Write a method usable in another problem without its answer key or the historical apparatus. Include a brief worked contrast using other quantities if it makes the distinction executable. Accommodate rounding, equivalent notation and valid alternatives. If the verified error gives no discriminating test, leave methods empty.

Return an English JSON object with methods, an array of zero or one object containing when, test and accepts."""


AGREEMENT = fields(dict(decision={'enum':['same_error','supports_student','different_or_inconclusive']},
                        evidence_lines={'type':'array','items':{'type':'integer','minimum':1},'maxItems':4}))

AGREEMENT_PROMPT = """Compare two completed reviews of a historical physics solution. The first was written using only the public problem and student answer. The second also had access to the construction reference. Decide whether the first review itself demonstrates the same invalid student operation as the second. Use what the first review actually concluded and derived. A shared formula, a matching official value, or an unrelated error is insufficient. If the first review derives or defends the student's relation while the second rejects it, classify supports_student. If the first review leaves the point open, use different_or_inconclusive.

Return an English JSON object with decision (same_error, supports_student or different_or_inconclusive) and evidence_lines (up to four line numbers from public_derivation). For same_error, select the lines that establish the student's error."""


def confirmed_by_both(output, lines):
    if set(output) != {'decision', 'evidence_lines'} or output['decision'] not in AGREEMENT['properties']['decision']['enum']:
        raise ValueError('Unknown agreement decision')
    ids = output['evidence_lines']
    if not isinstance(ids, list) or len(ids) > 4 or any(type(i) is not int or not 1 <= i <= len(lines) for i in ids):
        raise ValueError('Invalid public derivation line')
    if output['decision'] == 'same_error' and not ids:
        raise ValueError('No independent supporting line')
    return output['decision'] == 'same_error'
