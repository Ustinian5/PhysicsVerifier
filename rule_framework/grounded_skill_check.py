"""Locate one student claim, execute its proposed numerical test, then judge that claim."""
import ast
import json
import math
import operator


LOCATE = """You are checking a physics student's answer. Select one particular claim worth testing that is not already covered by the recorded diagnoses. A historical note, if present, can suggest a test. Decide from this problem which parts of it apply. With no useful note, choose your own best physical test. Read the full answer, including later corrections.

Identify the student's specific claim and the shortest continuous range of their numbered lines that contains it. Work out an independent test of that same quantity or statement using the current problem. For a numerical claim, give the numerical expression(s) whose evaluated values would settle the comparison, with units and the origin of the operands in the test description. A calculator accepts literal numbers, parentheses, + - * / **, pi, sqrt, sin, cos, tan, asin, acos, atan, log, exp and abs (angles in radians). For a symbolic or qualitative claim, give the relevant physical constraint and its implication in this particular setup. Omitting a check from the student's presentation does not establish a contradiction.

Return JSON with start_line, end_line, student_claim, test, and calculations (a list of up to three numeric expression strings). Use null line bounds and an empty list if no specific new claim warrants testing."""

DECIDE = """Assess the one selected claim in the student's answer. You have the full answer, the original diagnoses, and a proposed local test with any calculator results. Both the proposed test and any historical note are fallible. Verify the applicability, origin of the operands, units, approximations and whether the student later corrected the claim. For a qualitative test, derive what is constrained by this particular problem. A genuine internal contradiction can be a step error even if the rounded final answer survives.

Return JSON with decision (contradiction, consistent, inconclusive, or already_reported) and reason (one concise statement). For contradiction, state what the student asserted, what this problem implies, and the specific disagreement. A missing verification, an unused alternative solution, or disagreement with a historical problem alone is insufficient. If no claim is selected, return inconclusive."""


def messages(system, packet):
    body = json.dumps(packet, ensure_ascii=False).replace('<|', '\\u003c|')
    return [dict(role='system', content=system), dict(role='user', content=body)]


def target(row, anchor):
    return dict(question=row['question'], context=row['context'],
                student_lines=list(enumerate(row['prediction'].splitlines(), 1)),
                recorded_diagnoses=[dict(message=d['message'], quote=d['evidence']['quote']) for d in anchor])


def local_test(value, lines):
    if not isinstance(value, dict):
        raise ValueError('Expected a local test object')
    lo, hi = value.get('start_line'), value.get('end_line')
    forms = value.get('calculations')
    if not isinstance(forms, list) or len(forms) > 3 or any(not isinstance(s, str) for s in forms):
        raise ValueError('Expected up to three calculator expressions')
    claim, test = value.get('student_claim'), value.get('test')
    if not isinstance(claim, str) or not isinstance(test, str):
        raise ValueError('Expected a claim and a test description')
    quote = ''
    if lo is not None or hi is not None:
        if type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi <= len(lines):
            raise ValueError('Selected line range is outside the student answer')
        quote = '\n'.join(lines[lo-1:hi])
        if not quote.strip() or not claim.strip() or not test.strip():
            raise ValueError('The local test needs a claim, a test and student evidence')
    return dict(start_line=lo, end_line=hi, student_claim=claim, test=test,
                calculations=forms, student_quote=quote)


FUNCTIONS = {name: getattr(math, name) for name in ('sqrt', 'sin', 'cos', 'tan', 'asin', 'acos', 'atan', 'log', 'exp')}
FUNCTIONS['abs'] = abs
OPERATORS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
             ast.Pow: operator.pow}


def calculate(expression):
    """Evaluate bounded, real arithmetic on literals; never execute generated code."""
    def number(value):
        if type(value) not in (float, int) or not math.isfinite(value):
            raise ValueError('outside real arithmetic')
        return float(value)

    def evaluate(node):
        if isinstance(node, ast.Constant):
            return number(node.value)
        if isinstance(node, ast.Name) and node.id == 'pi':
            return math.pi
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = evaluate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1024:
                raise ValueError('exponent out of range')
            return number(OPERATORS[type(node.op)](left, right))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS
                and len(node.args) == 1 and not node.keywords):
            return number(FUNCTIONS[node.func.id](evaluate(node.args[0])))
        raise ValueError('unsupported calculator expression')

    try:
        if not expression.strip() or len(expression) > 256:
            raise ValueError('expression length out of range')
        tree = ast.parse(expression.strip(), mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 100:
            raise ValueError('expression too complex')
        return dict(expression=expression, value=evaluate(tree.body))
    except (ValueError, TypeError, SyntaxError, ArithmeticError, RecursionError) as error:
        return dict(expression=expression, unavailable=type(error).__name__)


def verdict(value):
    choices = ('contradiction', 'consistent', 'inconclusive', 'already_reported')
    if (not isinstance(value, dict) or value.get('decision') not in choices
            or not isinstance(value.get('reason'), str) or not value['reason'].strip()):
        raise ValueError('Missing local decision or reason')
    return dict(decision=value['decision'], reason=value['reason'])
