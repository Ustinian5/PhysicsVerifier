"""Apply an archived physics check to a claim in a numbered, unedited answer."""
import math
import re

from rule_framework import bound_skill_check as bound
from rule_framework import grounded_skill_check as local


BIND = """Use the assigned check to test one additional claim in this student's answer. The record contains the original question, the full numbered answer, and diagnoses already reported. The check can be applicable even if the student used another method: two quantities asserted to coexist must satisfy the relevant physical relation. Establish the physical assumptions in this problem. Search the whole answer for the actual quantities, including later recapitulations or corrections. The index is an aid; all numbered lines are authoritative. Do not choose another physical check.

Select the line or short passage that actually asserts the claim. For a numerical disagreement give the student's value and an independent calculation in THE SAME units. Supply three calculator expressions: observed, expected, and tolerance (an absolute allowance in those units derived from the least precise inputs, approximations and the precision of the claim). Write arithmetic only: plain numbers, parentheses, + - * / **, pi, sqrt, sin, cos, tan, asin, acos, atan, log, exp or abs. Put units, conversions, line references and assumptions in the explanation. Prefer units that make the calculation transparent. A correct step can carry an approximate number.

For an algebraic, geometric or qualitative disagreement, give the student's relation, the constraint in this particular setup, and a concrete incompatible consequence. An equivalent derivation, a missing explanation, or an invented condition is insufficient. Do not turn an uncomputed numerical difference into a verbal objection. If this check finds no applicable new claim, return status skip.

Return JSON with status (test or skip). For test include start_line, end_line, kind (numeric or analytic), claim, assumptions, independent_check, basis, and, for numeric only, observed, expected and tolerance as arithmetic strings."""

DECIDE = """Evaluate the selected local test against the original problem and the student's actual assertion. The historical method and the proposed test can both be wrong. Use the student's later corrections and the assumptions of THIS problem. For a numeric claim use the machine values and check the units and tolerances against the quoted precision. For an analytic claim identify a specific incompatible relation, sign, physical state or admissible counterexample under the student's own conditions. Do not substitute a different criticism. Return contradiction only for a new, substantiated error not already in the recorded diagnoses. If the test is insufficient use inconclusive; if it agrees use consistent. Return JSON with decision (contradiction, consistent, inconclusive, or already_reported) and a concise reason containing the specific claim and comparison."""

NUMBER = re.compile(r'(?<![A-Za-z\d])\d[\d,]*(?:\.\d+)?')
UNITS = re.compile(r'\b(?:AU|au|yrs?|years?|days?|hours?|minutes?|seconds?|kg|g|km|cm|mm|m|s|Hz|N|Pa|J|K|eV|V|T|rad|deg|degrees?)\b')


def evidence_index(lines, terms):
    """Collect joint claims as well as passages nearest the operation's search terms."""
    windows = bound.passages(lines, terms)
    joint = []
    for number, line in enumerate(lines, 1):
        values = set(NUMBER.findall(line))
        units = set(UNITS.findall(line))
        if len(values) >= 2 and units:
            joint.append((len(units), min(4, len(values)), number, line))
    joint.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return dict(passages=windows, lines_with_quantities=[dict(line=i, text=s) for _, _, i, s in sorted(joint[:14], key=lambda x: x[2])])


def parse_test(value, lines):
    if isinstance(value, dict) and value.get('status') == 'skip':
        return dict(status='skip')
    if not isinstance(value, dict) or value.get('status') != 'test' or value.get('kind') not in ('numeric', 'analytic'):
        raise ValueError('Missing or unknown test type')
    lo, hi = value.get('start_line'), value.get('end_line')
    if type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi <= len(lines):
        raise ValueError('Unlocatable claim')
    quote = '\n'.join(lines[lo-1:hi])
    keys = ['claim', 'assumptions', 'independent_check', 'basis']
    if value['kind'] == 'numeric':
        keys.extend(('observed', 'expected', 'tolerance'))
    if not quote.strip() or any(not isinstance(value.get(k), str) or not value[k].strip() for k in keys):
        raise ValueError('Incomplete comparison')
    return dict(status='test', kind=value['kind'], start_line=lo, end_line=hi, student_quote=quote, **{k:value[k] for k in keys})


def comparison(test):
    if not test or test['status'] != 'test' or test['kind'] != 'numeric':
        return {}
    result = {k:local.calculate(test[k]) for k in ('observed', 'expected', 'tolerance')}
    if any('value' not in r for r in result.values()) or result['tolerance']['value'] < 0:
        return dict(results=result, status='unavailable')
    observed, expected, tolerance = (result[k]['value'] for k in ('observed', 'expected', 'tolerance'))
    gap = abs(observed - expected)
    if not math.isfinite(gap):
        return dict(results=result, status='unavailable')
    return dict(results=result, gap=gap, status='disagree' if gap > tolerance else 'agree')


def publish(test, calculated, decision):
    if not test or test['status'] != 'test' or decision.get('decision') != 'contradiction':
        return None
    if test['kind'] == 'numeric' and calculated.get('status') != 'disagree':
        return None
    return dict(message=decision['reason'], evidence=dict(quote=test['student_quote']), reference_ids=[])
