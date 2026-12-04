"""Commit to a physics operation before reading the student answer, then bind its operands."""
import math
import re
from collections import Counter

from rule_framework import grounded_skill_check as local


PLAN = """Choose ONE test of a physical claim that might appear in a solution of the given problem. You have not seen the student's answer. When an archived skill is supplied, encode the specific operation that skill teaches; keep its applicability conditions. Do not substitute a related final-answer calculation. With a subject alone, devise your own test in that subject. With neither, devise your own best test. The target may contain no relevant claim.

Write a short operation, the condition under which it applies, what disagreement would be decisive, and up to eight search terms likely to appear near the student claim. Use the student's likely vocabulary and common aliases. When a quantitative test can be expressed in canonical units, name the operands and provide the expression that would calculate the expected quantity or residual. The arithmetic engine accepts numbers, named operands, parentheses, + - * / **, pi and elementary functions. Describe the comparison standard, including any claimed value or tolerance needed. Keep a physical or symbolic test when numeric evaluation is unnecessary.

Return JSON {"operation":"...","applies_when":"...","criterion":"...","terms":["..."],"operands":{"name":"meaning and unit"},"expression":"..."}. An empty expression is appropriate for a qualitative test."""

BIND = """Apply the assigned operation to ONE concrete claim in the student answer. You may only test that operation. A different interesting error or a correct final result does not answer this task. Candidate passages were found by word matching and may be irrelevant; the entire answer is included. Find the student's assertion about the quantities or physical constraint the operation actually tests. Verify applicability against the current question and later corrections. If it does not apply or the step is already diagnosed, say so.

For a numeric operation, map each named operand to a number in the requested units. Use numbers from this answer or question, explicit unit conversions or justified physical constants; never invent missing quantities. For an algebraic or qualitative step, identify the student's relation and an independent relation with the same quantities in this problem. A missing preferred method is not evidence of error.

Return JSON {"status":"bound|inapplicable|insufficient|already_reported","start_line":1,"end_line":1,"claim":"...","comparison":"...","values":{"operand":"numeric expression"},"basis":"source for operands or physical premises"}. Use null line bounds and empty values when unbound."""

DECIDE = """Judge the selected student claim using only the registered operation. Check whether the current problem actually meets its conditions. For a numeric test compare the returned value with the student's value or the required residual, accounting for units and rounding. For a symbolic test show the incompatible relations in the current setup. For a qualitative test give the particular premise and what it implies for the very same claim. An unproved premise alone, an alternate approach, or an already corrected line is insufficient.

Return JSON {"decision":"contradiction|consistent|inconclusive|already_reported","reason":"..."}. Publish a contradiction only if the recovered student passage makes the challenged claim, the evidence establishes its error, and it adds a different error to the recorded diagnoses. A correct final answer can coexist with an incorrect step."""


def operation(value):
    text_keys = ('operation','applies_when','criterion','expression')
    if not isinstance(value,dict) or not all(isinstance(value.get(k),str) for k in text_keys):
        raise ValueError('Incomplete operation')
    if not all(value[k].strip() for k in text_keys[:3]):
        raise ValueError('Missing physical test')
    operands,terms=value.get('operands'),value.get('terms')
    if (not isinstance(operands,dict) or len(operands)>12 or
            not all(re.fullmatch(r'[A-Za-z][A-Za-z0-9_]*',k) and isinstance(v,str) and v.strip() for k,v in operands.items())):
        raise ValueError('Invalid operand definitions')
    if not isinstance(terms,list) or not all(isinstance(t,str) for t in terms):
        raise ValueError('Invalid search terms')
    return {k:value[k] for k in (*text_keys,'terms','operands')}


def binding(value, lines):
    states=('bound','inapplicable','insufficient','already_reported')
    if not isinstance(value,dict) or value.get('status') not in states:
        raise ValueError('Invalid binding status')
    state=value['status']
    if state!='bound':
        return dict(status=state,student_quote='',basis=str(value.get('basis') or ''),values={})
    strings=('claim','comparison','basis')
    if not all(isinstance(value.get(k),str) and value[k].strip() for k in strings):
        raise ValueError('Missing claim or comparison')
    vals=value.get('values');lo,hi=value.get('start_line'),value.get('end_line')
    if not isinstance(vals,dict) or any(type(v) not in (int,float,str) for v in vals.values()):
        raise ValueError('Invalid operand values')
    if type(lo) is not int or type(hi) is not int or not 1<=lo<=hi<=len(lines):
        raise ValueError('Unlocatable claim')
    quote='\n'.join(lines[lo-1:hi])
    if not quote.strip():
        raise ValueError('Empty claim range')
    return dict(status=state,start_line=lo,end_line=hi,student_quote=quote,values=vals,
                **{k:value[k] for k in strings})


def execute(plan, bound):
    if not plan or not bound or bound['status']!='bound' or not plan['expression'].strip():
        return {}
    vals={}
    for k,v in bound['values'].items():
        if k in plan['operands']:
            parsed=local.calculate(str(v))
            if 'value' in parsed:
                vals[k]=parsed['value']
    def replace(match):
        word=match.group()
        return '('+repr(vals[word])+')' if word in vals else word
    filled=re.sub(r'\b[A-Za-z][A-Za-z0-9_]*\b',replace,plan['expression'])
    return dict(registered_expression=plan['expression'],bound_values=vals,**local.calculate(filled))


def passages(lines, terms, limit=4):
    def words(text):
        return {t.lower().rstrip('s') for t in re.findall(r'[A-Za-z]{2,}',text)}
    ignore={'and','the','for','with','from','value','student','quantity','change','that','using','claimed'}
    keys=set().union(*(words(t) for t in terms))-ignore
    if not keys:
        return []
    parts=[words(l)&keys for l in lines]
    df=Counter(k for p in parts for k in p)
    weights={k:math.log1p(len(lines)/(1+n)) for k,n in df.items()}
    candidates=[]
    for i,part in enumerate(parts):
        if part:
            nearby=set().union(*parts[max(0,i-1):i+2])
            score=sum(weights[k] for k in sorted(part))+.3*sum(weights[k] for k in sorted(nearby-part))
            candidates.append((-score,i))
    out=[]
    for _,i in sorted(candidates):
        lo,hi=max(0,i-1),min(len(lines),i+2)
        if any(lo < end and start-1 < hi for start,end in out):
            continue
        out.append((lo+1,hi))
        if len(out)==limit:
            break
    return [dict(start=a,end=b,text='\n'.join(lines[a-1:b])) for a,b in sorted(out)]
