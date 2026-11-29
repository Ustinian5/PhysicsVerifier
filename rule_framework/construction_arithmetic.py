"""Evaluate short constant expressions authored by the physics reviewer."""
import ast
import math
import operator
import re


def calculate(expression, *, extended=False):
    if not isinstance(expression, str) or not 0 < len(expression) <= 180:
        raise ValueError('Invalid expression length')
    tree = ast.parse(expression.strip(), mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 70:
        raise ValueError('Expression too large')

    def evaluate(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            value = float(node.value)
        elif isinstance(node, ast.Name) and node.id == 'pi':
            value = math.pi
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = (-1 if isinstance(node.op, ast.USub) else 1) * evaluate(node.operand)
        elif isinstance(node, ast.BinOp):
            operators = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
                         ast.Div: operator.truediv, ast.Pow: math.pow}
            operation = operators.get(type(node.op))
            if operation is None:
                raise ValueError('Unrecognized operation')
            left, right = evaluate(node.left), evaluate(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 300:
                raise ValueError('Power outside numeric range')
            value = operation(left, right)
        elif (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in (('sqrt', 'exp') if extended else ('sqrt',))
              and len(node.args) == 1 and not node.keywords):
            fn = math.sqrt if node.func.id == 'sqrt' else math.exp
            value = fn(evaluate(node.args[0]))
        else:
            raise ValueError('Unrecognized numeric expression')
        if not math.isfinite(value):
            raise ValueError('Non-finite evaluation')
        return value

    return evaluate(tree.body)


def receipts(expressions, *, equations=False):
    output = []
    for expression in expressions:
        try:
            parts = re.split(r'\s*(?:≈|≃|~=|==|=)\s*', expression) if equations else [expression]
            if len(parts) == 2:
                output.append(dict(expression=expression, left_value=format(calculate(parts[0], extended=equations), '.15g'),
                                   right_value=format(calculate(parts[1], extended=equations), '.15g')))
            else:
                output.append(dict(expression=expression, value=format(calculate(expression, extended=equations), '.15g')))
        except (ArithmeticError, SyntaxError, ValueError) as exc:
            output.append(dict(expression=expression, unavailable=type(exc).__name__))
    return output
