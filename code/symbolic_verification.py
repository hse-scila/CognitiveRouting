"""Check explicit ODE solutions and keep symbolic failures visible in results."""

import json
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
from pathlib import Path

import sympy as sp
from sympy.core.function import AppliedUndef
from sympy.parsing.latex import parse_latex
from sympy.parsing.latex.errors import LaTeXParsingError

from steering_io import closing_brace, extract_boxed


_X = sp.Symbol("x", real=True)
_Y, _DY, _DDY = sp.symbols("y theta_{1} theta_{2}")
_FIRST_DERIVATIVE = re.compile(r"(?<![a-zA-Z\\])y\s*(?:\^\{\s*\\prime\s*\}|[′'])\s*(?:\(\s*x\s*\))?")
_SECOND_DERIVATIVE = re.compile(
    r"(?<![a-zA-Z\\])y\s*(?:\^\{\s*\\prime\s*\\prime\s*\}|″|[′']{2})\s*(?:\(\s*x\s*\))?"
)
_FUNCTIONS = {
    "asin": "arcsin", "acos": "arccos", "atan": "arctan", "acot": "arccot",
    "tg": "tan", "ctg": "cot", "ctan": "cot", "arctg": "arctan", "arcctg": "arccot",
    "sh": "sinh", "ch": "cosh",
}
_ALIASES = re.compile(r"\\(" + "|".join(_FUNCTIONS) + r")\b")
_COT_AT = re.compile(
    r"\\left\.\s*\\frac\{d\}\{d\s*(?P<var>\\xi_\{\d+\})\}\s*"
    r"\\(?:operatorname\{ctan\}|cot)\{?\\left\(\s*(?P=var)\s*\\right\)\}?\s*"
    r"\\right\|_\{\\substack\{\s*(?P=var)\s*=\s*(?P<point>[^{}]+?)\s*\}\}"
)
_COT_DERIVATIVE = re.compile(
    r"\\frac\{d\}\{d\s*x\}\s*\\(?:operatorname\{ctan\}|cot)\{?\\left\(\s*x\s*\\right\)\}?"
)
_VARIABLE_BEFORE_PAREN = re.compile(r"(?<![A-Za-z\\])(?:[xe]|[A-Zck](?:_\{\d+\})?)\s*(?=\()")
_FUNCTION_ARGUMENT = re.compile(
    r"\\(?:(?:arc)?(?:sin|cos|tan|cot|sec|csc)h?|ln|log|exp)\b"
    r"(?:\s*[\^_]\s*(?:\{[+-]?\d+\}|\d))?\s*\{"
)
_CONSTANT = re.compile(r"(?:[A-Zck](?:_\{\d+\})?)\Z")
_PARSE_ERRORS = (LaTeXParsingError, ValueError, TypeError, NotImplementedError, ArithmeticError, RecursionError)


def _latex(text):
    text = text.strip()
    for start, end in (("$$", "$$"), ("$", "$"), (r"\[", r"\]"), (r"\(", r"\)")):
        if text.startswith(start) and text.endswith(end):
            text = text[len(start):-len(end)].strip()
            break
    text = text.replace("−", "-").replace(r"\mathrm{e}", "e")
    text = _COT_AT.sub(lambda m: r"(-1/\sin^{2}(" + m["point"] + "))", text)
    text = _COT_DERIVATIVE.sub(lambda _: r"(-1/\sin^{2}(x))", text)
    text = re.sub(r"\\operatorname\s*\{([A-Za-z]+)\}", r"\\\1", text)
    text = _ALIASES.sub(lambda m: "\\" + _FUNCTIONS[m[1]], text)
    text = re.sub(r"(?<![A-Za-z\\])(sh|ch)\s*(?=\()", lambda m: "\\" + _FUNCTIONS[m[1]], text)
    text = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|bigg|Bigg|big|Big|displaystyle)\b", "", text)
    text = text.replace(r"\lvert", "|").replace(r"\rvert", "|")
    text = re.sub(r"(?<![A-Za-z\\])([A-Zck])(\d+)\b", r"\1_{\2}", text)
    return text.strip()


def _expr(text):
    if not text or "..." in text or r"\ldots" in text or r"\cdots" in text:
        raise ValueError("Missing or incomplete expression")
    # ANTLR can consume a following factor as part of a braced function argument.
    characters = list(text)
    for match in _FUNCTION_ARGUMENT.finditer(text):
        end = closing_brace(text, match.end())
        if end is None:
            raise ValueError("Unclosed function argument")
        characters[match.end() - 1] = "("
        characters[end] = ")"
    text = "".join(characters)
    text = _VARIABLE_BEFORE_PAREN.sub(lambda m: m[0].rstrip() + r"\cdot ", text)
    expr = parse_latex(text, strict=True)
    if not isinstance(expr, sp.Expr) or expr.has(AppliedUndef, sp.Integral):
        raise ValueError("Expected a finite expression without unevaluated integrals")
    expr = expr.xreplace({sp.Symbol("x"): _X, sp.Symbol("e"): sp.E, sp.Symbol("pi"): sp.pi})
    expr = expr.replace(lambda item: isinstance(item, sp.Float), lambda item: sp.Rational(str(item)))
    expr = expr.doit()
    if expr.has(sp.nan, sp.zoo, sp.oo, -sp.oo):
        raise ValueError("Nonfinite expression")
    return expr


@lru_cache(maxsize=1024)
def _parse_equation(equation):
    text = _latex(equation)
    text = _SECOND_DERIVATIVE.sub(lambda _: r"\theta_{2}", text)
    text = _FIRST_DERIVATIVE.sub(lambda _: r"\theta_{1}", text)
    text = re.sub(r"\by\s*\{?\s*\(\s*x\s*\)\s*\}?", "y", text)
    lhs, rhs = text.split("=")
    residual = _expr(lhs) - _expr(rhs)
    if residual.free_symbols - {_X, _Y, _DY, _DDY}:
        raise ValueError("Unsupported symbols in the equation")
    if _DDY in residual.free_symbols:
        return residual, 2
    if _DY in residual.free_symbols:
        return residual, 1
    raise ValueError("Expected a first- or second-order ODE")


def _parse_solution(answer):
    text = _latex(extract_boxed(answer) or answer)
    if "=" in text:
        lhs, text = text.split("=")
        if not re.fullmatch(r"y\s*(?:\{?\s*\(\s*x\s*\)\s*\}?)?", lhs.strip()):
            raise ValueError("Expected an explicit solution for y(x)")
    solution = _expr(text.strip())
    constants = sorted(solution.free_symbols - {_X}, key=str)
    if any(not _CONSTANT.fullmatch(str(constant)) for constant in constants):
        raise ValueError("Unsupported variable or integration constant")
    return solution, constants


def _is_zero(expr):
    expr = sp.simplify(expr.doit())
    if expr.is_zero is not None:
        return expr.is_zero
    # Differentiating log(|x|) may leave an exceptional branch at a singularity.
    if isinstance(expr, sp.Piecewise):
        regular = [value for value, _ in expr.args if not value.has(sp.nan, sp.zoo, sp.oo, -sp.oo)]
        if regular and all(value.is_zero is True for value in regular):
            return True
    equals_zero = expr.equals(0)
    if equals_zero is not None:
        return equals_zero
    # An exact counterexample can disprove an identity even if simplification
    # could not decide it. Skip points at which the residual is undefined.
    for point in (sp.Rational(1, 4), sp.Rational(1, 3), sp.Rational(1, 8)):
        sample = expr.subs(_X, point)
        if sample.is_finite is True and sample.is_real is True and sample.is_zero is False:
            return False
    return None


def _family_status(solution, constants, order):
    if len(constants) < order:
        return "incorrect"
    directions = [solution.diff(constant) for constant in constants]
    if any(direction.has(*constants) for direction in directions):
        # A nonlinear reparametrization may restrict the range of a constant.
        return "unverified"
    independence = directions
    if order == 2:
        independence = [a * b.diff(_X) - b * a.diff(_X) for a, b in combinations(directions, 2)]
    zeros = [_is_zero(direction) for direction in independence]
    if False in zeros:
        return "correct"
    return "unverified" if None in zeros else "incorrect"


def verify_solution(equation: str, answer: str) -> str:
    """Check the ODE residual and the dimension of an explicit solution family."""
    if not answer.strip():
        return "no_answer"
    try:
        residual, order = _parse_equation(equation)
    except _PARSE_ERRORS:
        return "equation_parse_error"
    try:
        solution, constants = _parse_solution(answer)
    except _PARSE_ERRORS:
        return "answer_parse_error"
    try:
        substitutions = {_Y: solution, _DY: solution.diff(_X)}
        if order == 2:
            substitutions[_DDY] = solution.diff(_X, 2)
        zero = _is_zero(residual.xreplace(substitutions))
        if zero is None:
            return "unverified"
        if not zero:
            return "incorrect"
        return _family_status(solution, constants, order)
    except (ValueError, NotImplementedError, ArithmeticError, RecursionError):
        return "unverified"


class SymbolicVerifier:
    """Run symbolic checks in a reusable subprocess with a per-answer deadline."""

    def __init__(self, timeout_seconds: float = 5.0):
        try:
            antlr_version = version("antlr4-python3-runtime")
        except PackageNotFoundError:
            antlr_version = ""
        if not antlr_version.startswith("4.11."):
            raise ImportError("Install the symbolic verification dependencies from code/requirements-symbolic.txt")
        if timeout_seconds <= 0:
            raise ValueError("Symbolic verification timeout must be positive")
        self.timeout_seconds = timeout_seconds
        self._process = None
        self._reader = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self._process is not None:
            self._process.kill()
            self._process.wait()
            self._process.stdin.close()
            self._process.stdout.close()
            self._reader.shutdown()
            self._process = None
            self._reader = None

    def _start(self):
        self._process = subprocess.Popen(
            [sys.executable, "-X", "utf8", "-u", str(Path(__file__).resolve())],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8",
        )
        self._reader = ThreadPoolExecutor(max_workers=1)
        ready = self._reader.submit(self._process.stdout.readline)
        try:
            if ready.result(timeout=15).strip() != "ready":
                raise RuntimeError("Symbolic verification worker did not start")
        except (TimeoutError, RuntimeError):
            self.close()
            raise RuntimeError("Could not start symbolic verification") from None

    def verify(self, equation: str, answer: str) -> str:
        if not answer.strip():
            return "no_answer"
        if self._process is None:
            self._start()
        try:
            self._process.stdin.write(json.dumps([equation, answer]) + "\n")
            self._process.stdin.flush()
            reply = self._reader.submit(self._process.stdout.readline)
            status = reply.result(timeout=self.timeout_seconds).strip()
        except TimeoutError:
            self.close()
            return "timeout"
        except (OSError, ValueError):
            self.close()
            raise RuntimeError("Symbolic verification worker stopped") from None
        if not status:
            self.close()
            raise RuntimeError("Symbolic verification worker stopped")
        return status

    def evaluate_generation(self, equation, generation):
        status = self.verify(equation, generation.answer)
        return {
            "generated_text": generation.text,
            "generated_tokens": generation.token_count,
            "stop_reason": generation.stop_reason,
            "answer_status": generation.answer_status,
            "symbolic_status": status,
            "symbolic_correct": status == "correct",
        }


if __name__ == "__main__":
    print("ready", flush=True)
    for line in sys.stdin:
        print(verify_solution(*json.loads(line)), flush=True)
