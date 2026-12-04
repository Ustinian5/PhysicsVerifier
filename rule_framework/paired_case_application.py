"""Test a current physical claim and look for the student's subsequent disposition of it."""
import re

from rule_framework import skill_application as application


PLAN = '''Choose one physical relation worth checking in a solution to this problem. If a subject is supplied, choose within it. Give the relation and what would physically disprove it, in ordinary language or equations. Return JSON {"check":"..."}.'''

BIND = '''Use the assigned check to find one additional physical mistake in the current student's answer. A historical record describes a different problem. Transfer a relation only where its physical assumptions hold here. Use only the current question and student's answer for the quantities in today's test. All numbered lines belong to the current student. The student may have explored and then rejected an idea. A missing justification, a different solution or a statement conditional on a premise does not establish a contradiction.

For a numerical test, calculate the asserted and independently expected values in the same unit. Give arithmetic expressions using plain numbers, + - * / **, parentheses, pi and elementary functions. Give an absolute tolerance in those units reflecting stated precision. For an analytic test give a specific equation, sign, admissible state or observable that cannot coexist with the student's claim in this problem. If no such test applies, return {"status":"skip"}.

For a test return JSON {"kind":"numeric or analytic","start_line":1,"end_line":1,"comparison":"Identify the student's assertion, the applicable conditions, and the incompatible consequence or independent check."}. For numeric tests also include observed, expected and tolerance as arithmetic expressions.'''

DECIDE = '''Decide whether the recovered student claim is a new, demonstrated contradiction in THIS answer. Check the physical assumptions and the scope of the quoted course of reasoning against the rest of the answer. The later passages are leads, not a summary. If the student explicitly abandoned the very assertion without subsequently relying on it, use retracted. If the objection only states that a premise is unproved, use inconclusive. For a numerical claim use the program's comparison and verify its inputs and units. For an analytic claim require two incompatible implications in this problem, not a criticism of presentation. Ignore numbers that belong only to a historical problem. Return JSON {"decision":"contradiction, consistent, retracted, inconclusive, or already_reported","reason":"Specific evidence for this decision."}.'''


def plan(value):
    result = value.get('check') if isinstance(value, dict) else value
    if not isinstance(result, str) or not result.strip():
        raise ValueError('Missing physical check')
    return result


def binding(value, lines):
    if not isinstance(value, dict):
        raise ValueError('Missing claim')
    if value.get('status') == 'skip':
        return dict(status='skip')
    kind = value.get('kind')
    lo, hi = value.get('start_line'), value.get('end_line')
    if kind not in ('analytic', 'numeric') or type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi <= len(lines):
        raise ValueError('Unknown test or invalid line range')
    quote = '\n'.join(lines[lo-1:hi])
    explanation = value.get('comparison')
    if not quote.strip() or not isinstance(explanation, str) or not explanation.strip():
        raise ValueError('Missing claim or physical comparison')
    test = dict(status='test', start_line=lo, end_line=hi, student_quote=quote, kind=kind, comparison=explanation)
    if kind == 'numeric':
        for key in ('observed', 'expected', 'tolerance'):
            v = value.get(key)
            if type(v) not in (int, float, str) or not str(v).strip():
                raise ValueError('Missing numerical comparison')
            test[key] = str(v)
    return test


def later_passages(lines, test):
    if not test or test['status'] != 'test':
        return []
    words = lambda s: set(re.findall(r'[a-z]{4,}', s.lower()))
    terms = words(test['student_quote']) - {'that','this','with','there','then','from','therefore','which'}
    indicator = re.compile(r'\b(?:wrong|incorrect|mistake|discard|reject|instead|actually|cannot|not|contradicts?)\b', re.I)
    candidates = []
    for i in range(test['end_line'], len(lines)):
        if indicator.search(lines[i]):
            overlap = len(terms & words(' '.join(lines[max(test['end_line'], i-1):i+2])))
            if overlap:
                candidates.append((overlap,i))
    chosen = sorted(i for _,i in sorted(candidates, reverse=True)[:6])
    return [dict(line=i+1, text='\n'.join(lines[i:min(i+2,len(lines))])) for i in chosen]


def decision(value):
    if isinstance(value, dict) and value.get('decision') == 'retracted' and isinstance(value.get('reason'), str) and value['reason'].strip():
        return dict(decision='retracted', reason=value['reason'])
    return application.local.verdict(value)
