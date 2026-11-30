"""English construction prompts for error experiences with explicit applicability."""
from rule_framework.construction_quality import fields, TEXT, CHECK

CARD = fields(dict(title=TEXT, **CHECK['properties']))
NULL = {'type':'null'}
OUTCOME = {'anyOf': [
    fields(dict(decision={'enum':['transfer']}, finding=TEXT, card=CARD)),
    fields(dict(decision={'enum':['grading_only','unsupported','uncertain','local_only']}, finding=TEXT, card=NULL)),
]}
CHALLENGE = {'anyOf': [
    fields(dict(decision={'enum':['keep']}, reason=TEXT, card=NULL)),
    fields(dict(decision={'enum':['narrow']}, reason=TEXT, card=CARD)),
    fields(dict(decision={'enum':['withhold']}, reason=TEXT, card=NULL)),
]}

DIRECT = """Review the proposed error in the historical student's work using the public question and its complete official solution and marking notes. Decide whether the student really made this error. Extract a check for other physics solutions only if it works without access to their answer keys. Give the physical assumptions, what to test and an acceptable alternative. If the difference is only about scoring or presentation, record grading_only.

Return one English JSON object. decision is transfer, grading_only, unsupported, uncertain or local_only. finding gives the source-specific evidence. Only transfer has a card with title, when, test and accepts. Use null for other decisions."""

DISTILL = """You are preparing a historical physics case for a verifier that will never see a new problem's answer key. Your job is to decide exactly what the source teaches.

Read the actual question and the student's definitions. Check the independent public derivation against the complete official reference and the alleged error. Trace the particular step, including any later correction. A different answer, a missed marking point, or omitted intermediate notation alone does not establish a physical mistake. When the two derivations disagree, resolve the disagreement with an equation, a boundary case or a consequence of the public data. If a quantity was requested but never supplied, identify the public request.

For a demonstrated error, imagine a correct solution that looks like the alleged mistake: an alternative derivation, convention, approximation or boundary condition. Would it pass your proposed test? Give the shortest check that distinguishes these cases using quantities the new student actually reports. Include just the assumptions that change its verdict. An absent method matters only when the new question expressly requires it. Keep historical scores, answer values and unrequested accuracy cutoffs out of the transferable check. A valid source-specific correction may have no transferable check.

Return one English JSON object. decision is transfer, grading_only, unsupported, uncertain or local_only. finding names the historical step and the decisive evidence. For transfer, card contains title, when (observable prerequisites), test (a concrete operation and what outcome demonstrates a violation), and accepts (a nearby valid solution and why it passes). Otherwise card is null."""

CHALLENGE_PROMPT = """Try to disprove this proposed physics check before it is published. First verify that the same alleged historical error can be demonstrated from the public problem and student answer. Check any conflicting independent derivation directly. Next construct the closest physically correct solution that uses a different method, symbol, sign convention or accuracy and still satisfies the proposed trigger. Apply the proposed test to it. Also try the test on the student's actual incorrect operation. A correct formula written above a wrong substitution cannot rescue the reported value.

Keep the check if it distinguishes the two. Narrow it only when you can repair a real counterexample while preserving the demonstrated source error. Withhold it if it rests on a grading preference, an unproved source accusation, an unavailable key/figure, or an unresolvable ambiguity. A missing requested deliverable can transfer as a conditional check against the new question. Keep the repair short and respect the precision of the new data.

Return one English JSON object. decision is keep, narrow or withhold. reason gives the tested counterexample and the decisive contrast. Only narrow has a revised card with title, when, test and accepts. Otherwise card is null."""

PRINCIPLE = fields(dict(relation=TEXT, prerequisites=TEXT, failure_operation=TEXT))
WITNESS = {'anyOf':[
    fields(dict(decision={'enum':['supported']}, finding=TEXT,
                public_step={'type':'integer','minimum':1}, principle=PRINCIPLE)),
    fields(dict(decision={'enum':['grading_only','unsupported','uncertain','local_only']},
                finding=TEXT, public_step=NULL, principle=NULL))]}
WITNESS_PROMPT = """Decide whether an alleged historical error can teach another physics checker. You have the public problem, numbered student solution, complete official materials, and a second derivation made without the key. A derivation can make a mistake, including the official one.

Read what the student actually concluded. Compare both sides in the student's own variables, units and sign convention. To accept, cite the numbered step of the independent derivation that actually disproves the same student operation. Check the algebra or arithmetic yourself. A mistake made by the key, by a critic, or somewhere else in the student's answer does not substantiate the allegation. For a missing result, the public question must request it and the completed solution must actually omit it. A valid alternative derivation passes even when the marking notes reward a different presentation.

Return one English JSON object. For supported, give the source-specific finding, public_step (one independent derivation line), and principle. In principle write the physical relation, its prerequisites and the invalid operation using general quantities. Keep case measurements, solution values, scores and figure labels in finding. For grading_only, unsupported, uncertain or local_only, give the reason in finding and use null for public_step and principle."""
COMPILE_PROMPT = """Write a short physics check from this principle for a verifier reading a different student's solution. It has access only to that new problem and what its student wrote.

Use the quantities, conventions and precision in the new submission. Specify an operation the verifier can perform on the page and the result that would contradict the student's claim. Describe one closely related correct calculation that passes, even though it uses a different route or convention. If a correct solution could skip the proposed operation, say what it must actually claim before this check applies. A missing quantity is relevant only if the new problem asks for it. Keep the check symbolic where the inputs vary. If no discriminating test survives changing the data, choose local_only.

Return one English JSON object. Give decision (transfer or local_only), a short finding explaining that decision, and card. Only transfer has a card containing title, when, test and accepts. Otherwise card is null."""
COMPILED = {'anyOf':[OUTCOME['anyOf'][0],fields(dict(decision={'enum':['local_only']},finding=TEXT,card=NULL))]}
TRIAL_CARD = fields(dict(card=CARD, comparison_problem=TEXT, comparison_passage=TEXT))
RELATION = fields(dict(title=TEXT,conditions=TEXT,invariant=TEXT,equivalence=TEXT))
RELATION_PROMPT = """Write a compact physics reference entry for someone checking a new solution. You receive a relation and its proposed prerequisites. Verify both; correct or drop an unnecessary prerequisite. State the relation in symbols or words, define its observables, and specify the physical regime in which it holds. Include one equivalent form or valid alternative convention. Keep the statement general under a change of input values. If the relation cannot be verified as stated, return null.

Return an English JSON object with one field, entry. An entry contains title, conditions, invariant and equivalence. State facts. Do not write a grading instruction, require named steps or assign a target numerical answer."""
RELATION_OUTPUT=fields(dict(entry={'anyOf':[RELATION,NULL]}))
BOUNDED_RELATION_PROMPT = RELATION_PROMPT.replace('Include one equivalent form or valid alternative convention.',
    'Before writing, test a sign change, a boundary value and a change of units wherever admissible. Distinguish magnitudes from signed components, exact equality from proportionality, and sufficient conditions from necessary ones. Include an equivalent form valid on the stated domain.')


def validate_relation(data):
    if not isinstance(data,dict) or set(data)!={'entry'}:
        raise ValueError('Unexpected relation response')
    entry=data['entry']
    if entry is not None and (not isinstance(entry,dict) or set(entry)!=set(RELATION['properties'])
            or not all(isinstance(v,str) and v.strip() for v in entry.values())):
        raise ValueError('Incomplete physical relation')


def relation_card(entry):
    return dict(title=entry['title'],when=entry['conditions'],
                test=entry['invariant']+' Compare this relation with the quantities actually claimed in the new solution, in consistent units and conventions.',
                accepts=entry['equivalence']+' A missing intermediate expression alone supplies no contradiction.')
TRANSFER_TRIAL_PROMPT = """Write one reusable physics test for this relation. State what the new student must actually have claimed before the test applies. Recompute the observable from the new problem's own data and compare it to the student's reported observable. For an equality, deviations in either direction matter. For a bound, first establish which inequality the problem requires. For an integer minimum, apply the bound and then test minimality. If the new solution obtains an equivalent answer, it may use any method. A symbol, an intermediate step or an experimental measurement absent from the new submission cannot by itself support a diagnosis.

Also construct a small, physically consistent example with different inputs and a legitimate alternative route or convention. Work out its correct answer in the passage so another reviewer can check it. The example is for testing this card and is never published.

Return one English JSON object with card (title, when, test, accepts), comparison_problem and comparison_passage."""


def validate_trial(data):
    if set(data) != {'card','comparison_problem','comparison_passage'} or not all(
            isinstance(data[k],str) and data[k].strip() for k in ('comparison_problem','comparison_passage')):
        raise ValueError('Incomplete transfer contrast')
    validate_card(data['card'])


def validate_witness(data, *, steps):
    if set(data) != {'decision','finding','public_step','principle'} or not isinstance(data['finding'],str) or not data['finding'].strip():
        raise ValueError('Incomplete witness')
    if data['decision']=='supported':
        line=data['public_step']
        principle=data['principle']
        if (type(line) is not int or not 1 <= line <= len(steps) or not isinstance(principle,dict)
                or set(principle)!=set(PRINCIPLE['properties'])
                or not all(isinstance(v,str) and v.strip() for v in principle.values())):
            raise ValueError('Invalid independent witness or transferable relation')
    elif data['decision'] not in WITNESS['anyOf'][1]['properties']['decision']['enum'] or data['public_step'] is not None or data['principle'] is not None:
        raise ValueError('Invalid withheld witness')


def validate_card(card):
    if set(card) != set(CARD['properties']) or any(not isinstance(s,str) or not s.strip() for s in card.values()):
        raise ValueError('Incomplete physics check')


def validate_output(data, *, challenge=False):
    text = 'reason' if challenge else 'finding'
    schema = CHALLENGE if challenge else OUTCOME
    if not isinstance(data,dict) or set(data) != {'decision',text,'card'}:
        raise ValueError('Unexpected physics review fields')
    choices = {s for variant in schema['anyOf'] for s in variant['properties']['decision']['enum']}
    if data['decision'] not in choices or not isinstance(data[text],str) or not data[text].strip():
        raise ValueError('Missing decision or evidence')
    needs_card = data['decision'] == ('narrow' if challenge else 'transfer')
    if needs_card:
        validate_card(data['card'])
    elif data['card'] is not None:
        raise ValueError('Withheld content cannot become a rule')
