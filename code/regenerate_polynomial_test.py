"""Replace overlapping ODEs in the standalone polynomial inference test.

Install openpyxl and the dependencies in requirements-symbolic.txt. Run this
script with --seed 42 to preview the replacement count, or add --apply to
update polynomial/polynomial_test.xlsx under the selected datasets directory.
"""

import argparse
import re
from collections import defaultdict
from contextlib import closing
from dataclasses import dataclass
from functools import cache
from io import BytesIO
from pathlib import Path
from random import Random
from shutil import copymode
from tempfile import NamedTemporaryFile
from xml.sax.saxutils import escape
from zipfile import ZipFile

import sympy as sp
from openpyxl import load_workbook
from openpyxl.utils.cell import get_column_letter
from sympy.simplify.fu import TR2

from symbolic_verification import _DDY, _DY, _X, _parse_equation, verify_solution


DEFAULT_DATASETS = Path(__file__).resolve().parents[1] / "data" / "datasets"
TARGET_NAME = Path("polynomial") / "polynomial_test.xlsx"
_CELL = re.compile(
    rb"<(?P<prefix>(?:[\w.-]+:)?)c(?=[ >])(?P<attrs>[^<>]*?)"
    rb"(?:/>|>(?P<contents>.*?)</(?P=prefix)c>)", re.DOTALL
)
_CELL_REFERENCE = re.compile(rb'\br="([A-Z]+[0-9]+)"')


@dataclass(frozen=True)
class TestRow:
    number: int
    equation: str
    answer: str


@cache
def equation_key(equation: str):
    """Normalize a residual up to a scalar and common trigonometric rewrites."""
    residual, order = _parse_equation(equation)
    derivative = _DY if order == 1 else _DDY
    expanded = sp.expand(residual)
    coefficient = expanded.coeff(derivative)
    if not coefficient or not coefficient.is_number:
        raise ValueError("Expected a constant coefficient for the highest derivative")
    remainder = sp.expand(expanded / coefficient - derivative)
    return order, sp.cancel(sp.together(TR2(remainder)))


def sheet_rows(path, required_columns):
    with closing(load_workbook(path, read_only=True, data_only=True)) as workbook:
        if len(workbook.sheetnames) != 1:
            raise ValueError("Expected a one-sheet dataset workbook")
        source = workbook.active.values
        header = next(source)
        columns = {column: header.index(column) for column in required_columns}
        for number, values in enumerate(source, 2):
            if any(value is not None for value in values):
                yield number, columns, values


def source_key(path: Path, row: int, equation: str):
    if not isinstance(equation, str) or not equation.strip():
        raise ValueError(f"{path}, row {row}: missing equation")
    try:
        return equation_key(equation)
    except ValueError as error:
        raise ValueError(f"{path}, row {row}: {error}") from error


def read_target(source, target: Path):
    rows = []
    columns = None
    for row, columns, values in sheet_rows(source, ("equation", "true_answer")):
        equation = values[columns["equation"]]
        answer = values[columns["true_answer"]]
        if not isinstance(equation, str) or not equation.strip() or not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"{target}, row {row}: missing equation or reference answer")
        rows.append(TestRow(row, equation, answer))
    if not rows:
        raise ValueError(f"{target}: no test rows")
    return rows, columns


def other_equation_keys(dataset_dir: Path, target: Path):
    training = sorted(dataset_dir.glob("*/*_train*.xlsx"))
    if not training:
        raise ValueError(f"No training datasets found in {dataset_dir}")
    tests = sorted([*dataset_dir.glob("*/*_test.xlsx"), *dataset_dir.glob("test_all.xlsx")])
    return {
        source_key(path, number, values[columns["equation"]])
        for path in training + tests
        if path != target and not path.name.startswith("~$")
        for number, columns, values in sheet_rows(path, ("equation",))
    }


def polynomial_profile(keys):
    """Keep the existing powers per row and infer coefficient ranges by power."""
    patterns = {}
    limits = defaultdict(int)
    for key in keys:
        order, remainder = key
        if order != 1 or remainder.free_symbols - {_X}:
            continue
        try:
            derivative = sp.Poly(-remainder, _X)
        except sp.PolynomialError:
            continue
        if derivative.is_zero:
            continue
        degrees = []
        for (power,), coefficient in derivative.terms():
            degree = power + 1
            degrees.append(degree)
            limits[degree] = max(limits[degree], int(sp.ceiling(abs(coefficient / degree))))
        patterns[key] = tuple(sorted(degrees))
    if not patterns:
        raise ValueError("The test has no polynomial equation to use as a template")
    return patterns, limits


def generate_solution(rng: Random, degrees, limits):
    primitive = sum(
        rng.choice((-1, 1)) * rng.randint(1, limits[degree]) * _X**degree
        for degree in degrees
    )
    reference = sp.latex(primitive, order="rev-lex").replace(" ", "")
    rhs = sp.latex(primitive.diff(_X), order="rev-lex").replace(" ", "")
    return r"y^{\prime}=" + rhs, "y=" + reference + "+C"


def plan_replacements(rows, target: Path, excluded, seed: int):
    keys = [source_key(target, row.number, row.equation) for row in rows]
    retained = set(excluded)
    replace = []
    for row, key in zip(rows, keys):
        if key in retained:
            replace.append((row, key))
        retained.add(key)
    if not replace:
        return {}

    patterns, limits = polynomial_profile(keys)
    fallback = sorted(set(patterns.values()))
    rng = Random(seed)
    updates = {}
    for row, key in replace:
        degrees = patterns[key] if key in patterns else rng.choice(fallback)
        for _ in range(1000):
            equation, answer = generate_solution(rng, degrees, limits)
            candidate = equation_key(equation)
            if candidate not in retained:
                if verify_solution(equation, answer) != "correct":
                    raise ValueError(f"Generated an invalid reference for row {row.number}")
                updates[row.number] = TestRow(row.number, equation, answer)
                retained.add(candidate)
                break
        else:
            raise ValueError(f"Could not generate a unique polynomial for row {row.number}")
    return updates


def replace_cell_values(xml: bytes, values):
    """Replace the equation and answer cells and preserve surrounding OOXML."""
    replaced = set()

    def patch_cell(match):
        attrs = match["attrs"]
        address = _CELL_REFERENCE.search(attrs)
        if not address or address[1] not in values:
            return match[0]
        reference = address[1]
        if reference in replaced or not match["contents"]:
            raise ValueError(f"Missing or duplicate source cell: {reference.decode()}")
        replaced.add(reference)
        prefix = match["prefix"]
        attrs = re.sub(rb'\s+t="[^"]*"', b"", attrs).rstrip()
        text = escape(values[reference]).encode("utf-8")
        return (
            b"<" + prefix + b'c' + attrs + b' t="inlineStr"><' + prefix + b'is><'
            + prefix + b't xml:space="preserve">' + text + b"</" + prefix + b"t></"
            + prefix + b"is></" + prefix + b"c>"
        )

    output = _CELL.sub(patch_cell, xml)
    if replaced != values.keys():
        raise ValueError("Not all equation and reference cells were found")
    return output


def write_target(target, original, expected, columns, updates):
    cells = {
        f"{get_column_letter(columns[column] + 1)}{row.number}".encode(): value
        for row in updates.values()
        for column, value in (("equation", row.equation), ("true_answer", row.answer))
    }
    with NamedTemporaryFile(dir=target.parent, suffix=".xlsx", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        with ZipFile(BytesIO(original)) as source, ZipFile(temporary, "w") as output:
            sheets = [name for name in source.namelist() if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)]
            if len(sheets) != 1:
                raise ValueError("Expected one worksheet in the test XLSX")
            for entry in source.infolist():
                contents = source.read(entry)
                if entry.filename == sheets[0]:
                    contents = replace_cell_values(contents, cells)
                output.writestr(entry, contents)
        actual, actual_columns = read_target(temporary, target)
        if actual != expected or actual_columns != columns:
            raise ValueError("Verification of the staged workbook failed")
        if target.read_bytes() != original:
            raise ValueError("The target changed during generation. Run the script again.")
        copymode(target, temporary)
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-dir", type=Path, default=DEFAULT_DATASETS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--apply", action="store_true", help="Write the replacements to polynomial_test.xlsx")
    args = parser.parse_args()

    dataset_dir = args.datasets_dir.resolve()
    target = dataset_dir / TARGET_NAME
    original = target.read_bytes()
    rows, columns = read_target(BytesIO(original), target)
    excluded = other_equation_keys(dataset_dir, target)
    updates = plan_replacements(rows, target, excluded, args.seed)

    result = [updates.get(row.number, row) for row in rows]
    keys = {equation_key(row.equation) for row in result}
    if len(keys) != len(rows) or keys & excluded:
        raise ValueError("The resulting test would contain an equation overlap")

    print(f"{target}: {len(rows)} total, {len(updates)} replacements, seed {args.seed}")
    if args.apply and updates:
        write_target(target, original, result, columns, updates)
        print("Updated and verified the polynomial test workbook.")
    elif updates:
        print("Preview only. Add --apply to write the generated equations and answers.")


if __name__ == "__main__":
    main()
