"""Frozen inference-only validation and final-test settings."""

import argparse
import csv
import hashlib
import json
import os
from math import fsum
from collections import Counter
from pathlib import Path

from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parents[1]
MODEL_TAGS = ("qwen", "Reasoner_Zero", "gemma", "nemotron")
MODEL_FOLDERS = dict(zip(MODEL_TAGS, (
    "Qwen2.5-1.5b-math", "Open-Reasoner-Zero-1.5B_model", "gemma_model", "OpenMath-Nemotron-1.5B",
)))
CLASSES = ("polynomial", "separable", "unhomogenous")
VALIDATION_TOKENS = 2000
FINAL_BUDGETS = (2000, 500)
SEED = 42
PROFILE = os.environ.get("COGNITIVE_ROUTING_PROFILE", "matched")
if PROFILE not in {"matched", "original_io", "continuation"}:
    raise ValueError(f"Unknown evaluation profile: {PROFILE}")
USE_ORIGINAL_IO = PROFILE != "continuation"
DATA_FOLDER = "evaluation_matched" if PROFILE == "matched" else "evaluation"
RESULTS_FOLDER = "evaluation_original_io" if PROFILE == "original_io" else DATA_FOLDER
SELECTION_METRIC = "macro_bleu" if PROFILE == "matched" else "macro_accuracy"
BASELINE = ("baseline", 0.0)
VALIDATION_SETTINGS = (BASELINE,) + tuple(
    (regime, alpha)
    for regime in ("full", "short")
    for alpha in (-1.0, -0.5, 0.5, 1.0, 1.5)
)
SPLIT_COUNTS = {
    "validation": dict.fromkeys(CLASSES, 30),
    "final_test": dict(zip(CLASSES, (61, 64, 119))),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def input_file(root, stage):
    if stage not in SPLIT_COUNTS:
        raise ValueError(f"Unknown evaluation stage: {stage}")
    folder = root / "data" / DATA_FOLDER
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if PROFILE == "matched" and (manifest.get("profile") != PROFILE or
                                 manifest.get("selection_metric") != SELECTION_METRIC):
        raise ValueError("Unexpected evaluation profile or selection metric")
    path = folder / f"{stage}.csv"
    recorded = manifest["splits"][stage]
    if sha256(path) != recorded["sha256"] or recorded["class_counts"] != SPLIT_COUNTS[stage]:
        raise ValueError(f"{path} does not match the frozen evaluation split")
    return path


def result_file(root, stage, tag, budget):
    return root / "outputs" / RESULTS_FOLDER / f"{stage}_{tag}_{budget}.xlsx"


def selection_file(root, tag):
    return root / "outputs" / RESULTS_FOLDER / f"selection_{tag}.json"


def steering_paths(root, model_tag, regime):
    files = {"polynomial": "polynomial", "separable": "separable", "unhomogenous": "inhomogeneous"}
    return {label: root / "steering" / name / f"steering_{name}_{regime}_{model_tag}.pt"
            for label, name in files.items()}


def input_fingerprint(root, model_dir, tag):
    """Identify the model, tokenizer, router and both banks used on validation."""
    model_dir = Path(model_dir)
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"Missing model config.json in {model_dir}")
    inputs = sorted(path for path in model_dir.iterdir() if path.is_file()
                    and path.suffix in {".json", ".safetensors", ".bin", ".model", ".txt", ".tiktoken"})
    if not any(path.suffix in {".safetensors", ".bin"} for path in inputs):
        raise FileNotFoundError(f"No model weights found in {model_dir}")
    digest = hashlib.sha256()
    for path in inputs:
        digest.update(f"model/{path.name} {sha256(path)}\n".encode())
    checkpoints = [root / "classifier" / "pytorch_equation_classifier.pt"]
    for regime in ("full", "short"):
        checkpoints.extend(steering_paths(root, tag, regime).values())
    for path in checkpoints:
        digest.update(f"{path.relative_to(root).as_posix()} {sha256(path)}\n".encode())
    return digest.hexdigest()


def read_validation(path, dataset, tag, dataset_hash):
    with dataset.open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    classes = Counter(row["type_eq"] for row in rows)
    by_id = {row["evaluation_id"]: row for row in rows}
    if len(by_id) != len(rows) or classes != SPLIT_COUNTS["validation"]:
        raise ValueError("Validation IDs or per-class counts do not match the protocol")

    workbook = load_workbook(path, read_only=True, data_only=True)
    seen = set()
    class_scores = {}
    fingerprints = set()
    try:
        rows = workbook.active.values
        fields = next(rows)
        for values in rows:
            row = dict(zip(fields, values))
            setting = (row["regime"], float(row["alpha"]))
            example = by_id.get(row["evaluation_id"])
            if (row["evaluation_stage"] != "validation" or row["model_tag"] != tag
                    or row["token_budget"] != VALIDATION_TOKENS or row["run"] != 0
                    or row["dataset_sha256"] != dataset_hash
                    or setting not in VALIDATION_SETTINGS or example is None
                    or row["equation"] != example["equation"] or row["type_eq"] != example["type_eq"]
                    or row["true_answer"] != example["true_answer"]
                    or not isinstance(row["symbolic_status_on"], str)):
                raise ValueError("Validation result row does not match the protocol")
            key = (setting, row["evaluation_id"])
            if key in seen:
                raise ValueError(f"Duplicate validation result: {key}")
            seen.add(key)
            fingerprints.add(row["input_fingerprint"])
            score = (float(row["bleu_on"]) if SELECTION_METRIC == "macro_bleu"
                     else float(row["symbolic_status_on"] == "correct"))
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid validation score for {key}")
            class_scores.setdefault((setting, example["type_eq"]), []).append(score)
    finally:
        workbook.close()

    if len(seen) != len(VALIDATION_SETTINGS) * len(by_id):
        raise ValueError("Incomplete validation grid")
    if len(fingerprints) != 1 or not all(isinstance(f, str) and len(f) == 64 for f in fingerprints):
        raise ValueError("Inconsistent validation input fingerprint")
    scores = {}
    for setting in VALIDATION_SETTINGS:
        scores[setting] = sum(fsum(class_scores[setting, label]) / classes[label] for label in CLASSES) / len(CLASSES)
    # Equal class sizes let us compare the totals directly, including exact ties.
    selected = min(VALIDATION_SETTINGS, key=lambda pair: (
        -fsum(v for label in CLASSES for v in class_scores[pair, label]), pair != BASELINE,
        abs(pair[1]), pair[0] != "full", pair[1] < 0,
    ))
    return selected, scores, fingerprints.pop()


def select(root, tag):
    data = input_file(root, "validation")
    validation_hash = sha256(data)
    results = result_file(root, "validation", tag, VALIDATION_TOKENS)
    selected, scores, fingerprint = read_validation(results, data, tag, validation_hash)
    document = {
        "model_tag": tag,
        "selected": {"regime": selected[0], "alpha": selected[1]},
        "validation_sha256": validation_hash,
        "validation_results_sha256": sha256(results),
        "final_test_sha256": sha256(input_file(root, "final_test")),
        "input_fingerprint": fingerprint,
        "validation_scores": [{"regime": pair[0], "alpha": pair[1], SELECTION_METRIC: scores[pair]}
                              for pair in VALIDATION_SETTINGS],
    }
    if PROFILE == "matched":
        document["selection_metric"] = SELECTION_METRIC
    path = selection_file(root, tag)
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != document:
            raise ValueError(f"A different validation selection is already recorded in {path}")
    else:
        with path.open("x", encoding="utf-8") as file:
            json.dump(document, file, indent=2)
            file.write("\n")
    return path, document["selected"]


def inference_settings(root, stage, tag, budget, fingerprint):
    if tag not in MODEL_TAGS:
        raise ValueError(f"Unknown model tag: {tag}")
    if stage == "validation" and budget == VALIDATION_TOKENS:
        return VALIDATION_SETTINGS
    if stage != "final_test" or budget not in FINAL_BUDGETS:
        raise ValueError("Invalid stage or generation budget")
    path = selection_file(root, tag)
    if not path.is_file():
        raise FileNotFoundError(f"Run validation selection for {tag} before using the final test")
    document = json.loads(path.read_text(encoding="utf-8"))
    chosen = document["selected"]
    setting = chosen["regime"], float(chosen["alpha"])
    if (document.get("selection_metric", "macro_accuracy") != SELECTION_METRIC
            or setting not in VALIDATION_SETTINGS or document["model_tag"] != tag
            or document["final_test_sha256"] != sha256(input_file(root, stage))
            or document["validation_sha256"] != sha256(input_file(root, "validation"))
            or document["validation_results_sha256"] != sha256(result_file(root, "validation", tag, VALIDATION_TOKENS))
            or document["input_fingerprint"] != fingerprint):
        raise ValueError("The saved validation selection does not match the final evaluation inputs")
    return (BASELINE,) if setting == BASELINE else (BASELINE, setting)


def read_final_results(root, tag, budget):
    """Read the paired results for the locked setting and verify full test coverage."""
    import pandas as pd

    selection = json.loads(selection_file(root, tag).read_text(encoding="utf-8"))
    fingerprint = selection["input_fingerprint"]
    settings = inference_settings(root, "final_test", tag, budget, fingerprint)
    test = input_file(root, "final_test")
    data = pd.read_csv(test).set_index("evaluation_id", verify_integrity=True)
    results = pd.read_excel(result_file(root, "final_test", tag, budget))
    expected = {(regime, alpha, row_id) for regime, alpha in settings for row_id in data.index}
    pairs = list(zip(results["regime"], results["alpha"], results["evaluation_id"]))
    expected_metadata = {
        "evaluation_stage": "final_test", "model_tag": tag, "token_budget": budget, "run": 0,
        "dataset_sha256": sha256(test), "input_fingerprint": fingerprint,
    }
    if (len(pairs) != len(expected) or set(pairs) != expected
            or any(not results[field].eq(value).all() for field, value in expected_metadata.items())):
        raise ValueError(f"{tag}, {budget}: incomplete or inconsistent final test")
    aligned = data.loc[results["evaluation_id"]].reset_index(drop=True)
    for column in ("equation", "type_eq", "true_answer"):
        if not results[column].equals(aligned[column]):
            raise ValueError(f"{tag}, {budget}: {column} differs from the frozen test")

    selected_regime, selected_alpha = settings[-1]
    return results.loc[results["regime"].eq(selected_regime) & results["alpha"].eq(selected_alpha)].copy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("select",))
    parser.add_argument("--model", choices=MODEL_TAGS, required=True)
    args = parser.parse_args()
    path, selected = select(ROOT, args.model)
    print(f"{path}: {selected}")


if __name__ == "__main__":
    main()
