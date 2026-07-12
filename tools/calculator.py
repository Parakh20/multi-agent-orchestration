"""Safe arithmetic evaluator exposed as an agent Tool.

Uses an AST whitelist instead of eval()/exec() to avoid arbitrary code
execution from model- or user-supplied expressions.
"""
import ast
import math
import operator

from tools import Tool

_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.FloorDiv: operator.floordiv,
}
_UNARY_OPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}
_ALLOWED_FUNCS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "min": min,
    "max": max,
}
_ALLOWED_NAMES = {"pi": math.pi, "e": math.e}
MAX_EXPRESSION_LENGTH = 200


class _UnsafeExpressionError(ValueError):
    pass


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        return _BIN_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _ALLOWED_FUNCS:
        args = [_eval_node(a) for a in node.args]
        return _ALLOWED_FUNCS[node.func.id](*args)
    if isinstance(node, ast.Name) and node.id in _ALLOWED_NAMES:
        return _ALLOWED_NAMES[node.id]
    raise _UnsafeExpressionError(f"Disallowed expression element: {ast.dump(node)}")


async def calculate(expression: str) -> str:
    expression = expression.strip()
    if not expression:
        return "Error: expression must not be empty."
    if len(expression) > MAX_EXPRESSION_LENGTH:
        return f"Error: expression exceeds {MAX_EXPRESSION_LENGTH} characters."

    try:
        # mode="eval" only parses to an AST here; _eval_node walks that AST
        # against a hard-coded operator/function whitelist, no code execution.
        tree = ast.parse(expression, mode="eval")
        result = _eval_node(tree.body)
    except (_UnsafeExpressionError, SyntaxError, ZeroDivisionError, ValueError, TypeError) as exc:
        return f"Error: could not evaluate expression ({exc})."
    return str(result)


calculator_tool = Tool(
    name="calculator",
    description=(
        "Evaluate a mathematical expression (arithmetic, sqrt, log, trig, etc.) "
        "and return the numeric result as a string."
    ),
    input_schema={
        "type": "object",
        "properties": {
            "expression": {
                "type": "string",
                "description": "A math expression, e.g. '2 * (3 + 4) / sqrt(16)'.",
            },
        },
        "required": ["expression"],
    },
    func=calculate,
)


if __name__ == "__main__":
    import asyncio

    print(asyncio.run(calculate("2 * (3 + 4) / sqrt(16)")))
    print(asyncio.run(calculate("__import__('os').system('echo unsafe')")))
