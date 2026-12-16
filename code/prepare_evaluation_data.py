"""Generate and verify fresh inference-only validation and final-test data."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory

import sympy as sp
from sympy.parsing.latex.errors import LaTeXParsingError

from evaluation_protocol import ROOT, SEED, SPLIT_COUNTS, sha256
from regenerate_polynomial_test import (
    TARGET_NAME, equation_key, generate_solution, other_equation_keys, polynomial_profile, read_target,
    sheet_rows,
)
from symbolic_verification import SymbolicVerifier, _X, _Y, _DY, _DDY, _parse_equation


_C1, _C2 = sp.symbols("C_1 C_2")
_FIELDS = ("evaluation_id", "equation", "true_answer", "type_eq")
_SEPARABLE_FACTORS = tuple(
    transform(k * _X)
    for k in (1, 2)
    for transform in (sp.exp, sp.log, sp.sin, sp.cos, sp.tan, sp.cot,
                      sp.asin, sp.acos, sp.atan, sp.acot, lambda x: 1 / sp.log(x))
) + (_X, _X**2, _X**3, 1 / _X, 1 / _X**2)


def first_order(primitive):
    eq = r"y^{\prime}=" + sp.latex(sp.expand(primitive.diff(_X)))
    return eq, "y=" + sp.latex(primitive) + "+C"


def separable(rng):
    a, b, c, d = rng.sample(_SEPARABLE_FACTORS, 4)
    return first_order(a*b + rng.choice((-1, 1))*c*d)


def homogeneous(a, b, c):
    midpoint = sp.Rational(-b, 2*a)
    discriminant = b*b - 4*a*c
    if discriminant == 0:
        return (_C1 + _C2*_X) * sp.exp(midpoint*_X)
    gap = sp.sqrt(abs(discriminant)) / (2*abs(a))
    if discriminant > 0:
        return _C1*sp.exp((midpoint-gap)*_X) + _C2*sp.exp((midpoint+gap)*_X)
    return sp.exp(midpoint*_X) * (_C1*sp.sin(gap*_X) + _C2*sp.cos(gap*_X))


def nonhomogeneous(rng):
    a = rng.choice((-5, -4, -3, -2, -1, 1, 2, 3, 4, 5))
    b, c = rng.randint(-5, 5), rng.randint(-5, 5)
    k = rng.choice((1, 2))
    primitive = rng.choice((
        _X, _X**2, _X**3, sp.exp(k*_X), sp.sin(k*_X), sp.cos(k*_X),
        sp.sinh(k*_X), sp.cosh(k*_X),
    ))
    forcing = sp.expand(a*primitive.diff(_X, 2) + b*primitive.diff(_X) + c*primitive)
    if forcing == 0:
        return None
    lhs = rf"{a}y^{{\prime\prime}}{b:+d}y^{{\prime}}{c:+d}y"
    return lhs + "=" + sp.latex(forcing), "y=" + sp.latex(homogeneous(a, b, c) + primitive)


def matched_separable(rng):
    """Draw two products in the notation used by the original training sheets."""
    factors = [(_X**i, "x" if i == 1 else f"x^{{{i}}}") for i in (1, 2, 3)]
    for k, arg in ((1, "x"), (2, r"2 \cdot x")):
        # A symbolic e retains log(e) in the derivative, as in the training inputs.
        factors.append((sp.Symbol("e")**(k*_X), "e^{" + arg + "}"))
        for fn, name in ((sp.log, "ln"), (sp.sin, "sin"), (sp.cos, "cos"),
                         (sp.tan, "tg"), (sp.cot, "ctg"), (sp.asin, "arcsin"),
                         (sp.acos, "arccos"), (sp.atan, "arctg"), (sp.acot, "arcctg")):
            factors.append((fn(k*_X), rf"\{name}({arg})"))

    def product():
        (a, left), (b, right) = rng.sample(factors, 2)
        if rng.choice((False, True)):
            b, right = 1/b, r"\frac{1}{" + right + "}"
        return a*b, left + r" \cdot " + right

    a, left = product()
    b, right = product()
    sign = rng.choice((-1, 1))
    if not a.has(_X) or not b.has(_X) or not (a + sign*b).has(_X):
        return None
    eq = r"y^{\prime}=" + sp.latex((a + sign*b).diff(_X))
    return eq, "y=" + left + ("+" if sign == 1 else "-") + right + "+C"


def matched_nonhomogeneous(rng, templates):
    """Sample the operator and single forcing term independently before solving."""
    lhs = rng.choice(templates)[0]
    rhs = rng.choice(templates)[1]
    equation = lhs + "=" + rhs
    y = sp.Function("y")(_X)
    residual, _ = _parse_equation(equation)
    ode = residual.xreplace({_Y: y, _DY: y.diff(_X), _DDY: y.diff(_X, 2)})
    hint = "nth_linear_constant_coeff_undetermined_coefficients"
    try:
        solution = sp.dsolve(ode, y, hint=hint)
    except NotImplementedError:
        # A resonant sinh/cosh can require separate exponential terms.
        if not ode.has(sp.sinh, sp.cosh):
            return None
        try:
            solution = sp.dsolve(ode.rewrite(sp.exp).expand(), y, hint=hint)
        except NotImplementedError:
            return None
    return equation, sp.latex(solution)


def generate_splits(dataset_dir, seed, *, matched=False):
    legacy = dataset_dir / TARGET_NAME
    legacy_rows, _ = read_target(legacy, legacy)
    legacy_keys = [equation_key(row.equation) for row in legacy_rows]
    used = other_equation_keys(dataset_dir, legacy) | set(legacy_keys)
    if matched:
        for split in SPLIT_COUNTS:
            with (dataset_dir.parent / "evaluation" / f"{split}.csv").open(encoding="utf-8-sig") as file:
                used.update(equation_key(row["equation"]) for row in csv.DictReader(file))
        training = dataset_dir / "inhomogeneous" / "inhomogeneous_train.xlsx"
        operators = [row[cols["equation"]].split("=")
                     for _, cols, row in sheet_rows(training, ("equation",))]
    patterns, limits = polynomial_profile(legacy_keys)
    templates = tuple(patterns.values())
    rng = Random(seed)
    split_rows = {}
    with SymbolicVerifier() as verifier:
        for stage, counts in SPLIT_COUNTS.items():
            rows = []
            for label, count in counts.items():
                for i in range(count):
                    for _ in range(100):
                        if label == "polynomial":
                            candidate = generate_solution(rng, rng.choice(templates), limits)
                        elif label == "separable":
                            candidate = matched_separable(rng) if matched else separable(rng)
                        else:
                            candidate = matched_nonhomogeneous(rng, operators) if matched else nonhomogeneous(rng)
                        if candidate is None:
                            continue
                        eq, answer = candidate
                        try:
                            key = equation_key(eq)
                        except (LaTeXParsingError, ValueError):
                            continue
                        if key in used or (label == "separable" and key[1].is_polynomial(_X)):
                            continue
                        if verifier.verify(eq, answer) != "correct":
                            continue
                        used.add(key)
                        rows.append((f"{stage}-{label}-{i + 1:03}", eq, answer, label))
                        break
                    else:
                        raise ValueError(f"Could not validate enough {label} examples for {stage}")
                print(f"{stage}: {label}, {count} verified", flush=True)
            rng.shuffle(rows)
            split_rows[stage] = rows
    return split_rows


def write_splits(output, seed, split_rows, *, matched=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"generator_seed": seed, "splits": {}}
    if matched:
        manifest.update(profile="matched", selection_metric="macro_bleu", sympy_version=sp.__version__)
    with TemporaryDirectory(dir=output.parent, prefix=".evaluation-") as scratch:
        staged = Path(scratch) / "splits"
        staged.mkdir()
        if matched:
            (staged / ".gitattributes").write_text("*.csv text eol=lf\n", encoding="utf-8")
        for stage, rows in split_rows.items():
            path = staged / f"{stage}.csv"
            with path.open("x", encoding="utf-8", newline="") as file:
                data = csv.writer(file, lineterminator="\n")
                data.writerow(_FIELDS)
                data.writerows(rows)
            manifest["splits"][stage] = {
                "sha256": sha256(path),
                "class_counts": dict(Counter(row[3] for row in rows)),
            }
        with (staged / "manifest.json").open("x", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2)
            file.write("\n")
        if output.exists():
            raise FileExistsError(f"An evaluation split already exists in {output}")
        staged.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=ROOT / "data" / "datasets")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--matched", action="store_true", help="Use training-style notation and single forcing terms")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = ROOT / "data" / ("evaluation_matched" if args.matched else "evaluation")
    if args.output_dir.exists():
        parser.error(f"An evaluation split already exists in {args.output_dir}")
    rows = generate_splits(args.datasets_dir, args.seed, matched=args.matched)
    write_splits(args.output_dir, args.seed, rows, matched=args.matched)


if __name__ == "__main__":
    main()
