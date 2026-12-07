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
)
from symbolic_verification import SymbolicVerifier, _X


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


def generate_splits(dataset_dir, seed):
    legacy = dataset_dir / TARGET_NAME
    legacy_rows, _ = read_target(legacy, legacy)
    legacy_keys = [equation_key(row.equation) for row in legacy_rows]
    used = other_equation_keys(dataset_dir, legacy) | set(legacy_keys)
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
                            candidate = separable(rng)
                        else:
                            candidate = nonhomogeneous(rng)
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


def write_splits(output, seed, split_rows):
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = {"generator_seed": seed, "splits": {}}
    with TemporaryDirectory(dir=output.parent, prefix=".evaluation-") as scratch:
        staged = Path(scratch) / "splits"
        staged.mkdir()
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
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "evaluation")
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.output_dir.exists():
        parser.error(f"An evaluation split already exists in {args.output_dir}")
    write_splits(args.output_dir, args.seed, generate_splits(args.datasets_dir, args.seed))


if __name__ == "__main__":
    main()
