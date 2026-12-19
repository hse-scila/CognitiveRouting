"""Shared routed generation used by the Jupyter inference notebooks."""

import json
import random
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np
import pandas as pd
import torch
from nltk.translate.bleu_score import SmoothingFunction, sentence_bleu
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from evaluation_protocol import SEED, USE_ORIGINAL_IO
from steering_classificator.pytorch_model import encode, load_checkpoint
from steering_io import extract_boxed, original_boxed, read_generation
from symbolic_verification import SymbolicVerifier


def strip_boxed_if_present(text: str) -> str:
    text = "" if text is None else str(text)
    boxed = original_boxed(text) if USE_ORIGINAL_IO else extract_boxed(text)
    return boxed if boxed else text


# ============================================================
# BLEU + NORMALIZATION
# ============================================================

def normalize_answer(s: str, predicted_class: str) -> str:
    if not s:
        return ""

    s = strip_boxed_if_present(str(s))

    if predicted_class == 'polynomial':
        # remove y= part
        s = re.sub(r"^y\s*=\s*", "", s)
        s = s.replace("\\left", "").replace("\\right", "")
        s = re.sub(r"\s+", "", s)

    elif predicted_class == 'separable':
        s = re.sub(r"^y\s*=\s*", "", s)
        s = s.replace("\\left", "").replace("\\right", "")
        s = s.replace(" ", "")

    elif predicted_class == 'unhomogenous':
        if "=" in s:
            s = s.split("=", 1)[-1]

        s = s.replace("\\left", "").replace("\\right", "")
        s = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
        s = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s)
        s = re.sub(r"e\^\{([^{}]+)\}", r"exp(\1)", s)
        s = re.sub(r"\s+", "", s)

    else:
        s = s.replace("\\left", "").replace("\\right", "")
        s = re.sub(r"\s+", "", s)

    return s


def post_tokenize_math(expr: str, predicted_class: str):
    if predicted_class == 'polynomial':
        return re.findall(r"[A-Za-z]+|\d+|\^|\+|\-|\*|\/|\(|\)|C", expr)
    if predicted_class == 'separable':
        return re.findall(r"[A-Za-z]+|\d+|\^|\+|\-|\*|\/|\(|\)|\{|\}|C", expr)
    if predicted_class == 'unhomogenous':
        return re.findall(r"[A-Za-z]+|\d+|\+|\-|\*|\/|\(|\)", expr)
    return re.findall(r"[A-Za-z]+|\d+|\^|\+|\-|\*|\/|\(|\)|\{|\}|C", expr)


def compute_bleu(true: str, pred: str, predicted_class: str) -> float:
    if not true or not pred:
        return 0.0

    true_tokens = post_tokenize_math(true, predicted_class)
    pred_tokens = post_tokenize_math(pred, predicted_class)

    if not true_tokens or not pred_tokens:
        return 0.0

    return sentence_bleu(
        [true_tokens],
        pred_tokens,
        weights=(0.5, 0.5),
        smoothing_function=SmoothingFunction().method1,
    )


BASE_SYS = """
You are a symbolic mathematics model.

Task: compute y(x) from the given derivative y'(x).

Output:
- ONLY final answer
- LaTeX
- \\boxed{y=...+C}
"""


def make_prompt(eq: str, predicted_class: str) -> str:
    if predicted_class == 'polynomial':
        return (
            "You are a symbolic mathematics model.\n\n"
            "Task: compute y(x) from the given derivative y'(x).\n\n"
            "Requirements:\n"
            "- Output ONLY the final explicit polynomial y(x).\n"
            "- Do NOT output integrals.\n"
            "- Do NOT output the symbol \\int.\n"
            "- Use LaTeX.\n"
            "- Return exactly one boxed expression of the form \\boxed{y=...+C}.\n"
            "- Include +C.\n"
            "- No reasoning.\n"
            "- No explanations.\n\n"
            f"PROBLEM:\n{eq}\n\n"
            "ANSWER:\n"
        )

    if predicted_class == 'separable':
        return BASE_SYS + f"\nPROBLEM:\n{eq}\n\nANSWER:\n"

    if predicted_class == 'unhomogenous':
        return (
            "You are a symbolic mathematics model.\n"
            "Solve the differential equation analytically.\n\n"
            "EQUATION TYPE:\n inhomogenous 2nd order.\n\n"
            f"PROBLEM (LaTeX):\n{eq}\n\n"
            "Return ONLY the final answer in LaTeX boxed form.\nFINAL:\n"
        )

    raise ValueError(f"Unknown predicted_class: {predicted_class}")


TYPE_EQ_TO_CANONICAL = {
    "polynomial": "polynomial",
    "polynomial equation": "polynomial",
    "polynomial equations": "polynomial",

    "separable": "separable",
    "separable variable": "separable",
    "separable variables": "separable",

    "unhomogenous": "unhomogenous",
    "unhomogeneous": "unhomogenous",
    "inhomogenous": "unhomogenous",
    "inhomogeneous": "unhomogenous",
    "unhomogenous 2nd order": "unhomogenous",
    "unhomogeneous 2nd order": "unhomogenous",
    "inhomogenous 2nd order": "unhomogenous",
    "inhomogeneous 2nd order": "unhomogenous",
}


def canonicalize_type_eq(type_eq: str) -> str:
    key = "" if type_eq is None else str(type_eq).strip().lower()
    return TYPE_EQ_TO_CANONICAL.get(key, key)



class RoutedInference:
    """Load one frozen model, a router and the expert banks for this run."""

    def __init__(self, model_dir, classifier_path, bank_paths):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required for routed inference.")
        self.device = torch.device("cuda:0")
        self.dtype = torch.float16
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        torch.cuda.manual_seed_all(SEED)

        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.tokenizer.pad_token_id = self.tokenizer.eos_token_id
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=self.dtype, device_map={"": 0}, local_files_only=True,
        ).eval()

        self.router, self.router_checkpoint = load_checkpoint(classifier_path, self.device)
        self.eos_token_id = self.model.generation_config.eos_token_id
        if self.eos_token_id is None:
            self.eos_token_id = self.tokenizer.eos_token_id
        layers = self.model.model.layers
        shape = len(layers), self.model.config.hidden_size
        self.vectors = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.alpha = 0.0
        self.banks = {}
        for regime, paths in bank_paths.items():
            bank = {}
            for label, path in paths.items():
                vectors = torch.load(path, map_location=self.device, weights_only=True)["vectors"]
                if tuple(vectors.shape) != shape:
                    raise ValueError(f"{path}: expected steering vector shape {shape}, got {tuple(vectors.shape)}")
                bank[label] = vectors.to(device=self.device, dtype=self.dtype)
            self.banks[regime] = bank
        self.handles = [
            layer.mlp.down_proj.register_forward_hook(self.layer_hook(i))
            for i, layer in enumerate(layers)
        ]

    def layer_hook(self, index):
        def hook(_module, _inputs, output):
            return output + (self.alpha * self.vectors[index]).to(dtype=output.dtype, device=output.device)
        return hook

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.model = None
        self.router = None
        self.router_checkpoint = None
        self.banks.clear()
        self.vectors = None
        torch.cuda.empty_cache()

    @torch.no_grad()
    def classify(self, equation):
        bundle = self.router_checkpoint
        ids = encode(equation, bundle["vocab"], bundle["max_len"])
        logits = self.router(torch.tensor([ids], dtype=torch.long, device=self.device))
        return bundle["label_names"][int(logits.argmax(dim=1).item())]

    @torch.no_grad()
    def generate(self, equation, predicted_class, regime, alpha, token_budget):
        if alpha != 0.0:
            self.vectors.copy_(self.banks[regime][predicted_class])
        self.alpha = alpha
        encoded = self.tokenizer(make_prompt(equation, predicted_class), return_tensors="pt").to(self.device)
        seq = self.model.generate(
            **encoded, max_new_tokens=token_budget, eos_token_id=self.eos_token_id,
            do_sample=False, use_cache=True, pad_token_id=self.tokenizer.eos_token_id,
        )
        return read_generation(seq[0], encoded["input_ids"].shape[-1], self.tokenizer,
                               token_budget, self.eos_token_id, original_io=USE_ORIGINAL_IO)


def _checkpoint(path, signature, completed, outcomes):
    """Replace the previous snapshot only after the new one is fully written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as tmp:
        json.dump(dict(signature=signature, completed=completed, outcomes=outcomes), tmp, allow_nan=False)
    Path(tmp.name).replace(path)


def evaluate(engine, equations, settings, token_budget, *, runs=1, protocol=None, checkpoint=None):
    """Generate one shared baseline per equation and evaluate each nonzero setting."""
    outcomes = []
    completed = 0
    if checkpoint is not None:
        if not protocol or not protocol.get("input_fingerprint") or not protocol.get("dataset_sha256"):
            raise ValueError("Checkpoints require the input and dataset fingerprints")
        signature = dict(protocol=protocol, ids=equations.evaluation_id.tolist(), budget=token_budget,
                         settings=[list(s) for s in settings], runs=runs, original_io=USE_ORIGINAL_IO)
        if checkpoint.is_file():
            saved = json.loads(checkpoint.read_text(encoding="utf-8"))
            completed, outcomes = saved["completed"], saved["outcomes"]
            if (saved["signature"] != signature or not 0 <= completed <= len(equations)
                    or len(outcomes) != completed * len(settings) * runs):
                raise ValueError(f"Incompatible inference checkpoint: {checkpoint}")
    with SymbolicVerifier() as verifier:
        remaining = equations.iloc[completed:].itertuples(index=False)
        for i, row in enumerate(tqdm(remaining, initial=completed, total=len(equations)), completed):
            equation, answer = str(row.equation), str(row.true_answer)
            raw_type = str(row.type_eq).strip()
            true_type = canonicalize_type_eq(raw_type)
            predicted = engine.classify(equation)
            reference = normalize_answer(answer, predicted)

            for run in range(runs):
                started = perf_counter()
                off = engine.generate(equation, predicted, "baseline", 0.0, token_budget)
                off_seconds = perf_counter() - started
                off_metrics = verifier.evaluate_generation(equation, off)
                off_bleu = compute_bleu(reference, normalize_answer(off.answer, predicted), predicted)

                for regime, alpha in settings:
                    if alpha == 0.0:
                        on, on_metrics, on_bleu, on_seconds = off, off_metrics, off_bleu, off_seconds
                    else:
                        started = perf_counter()
                        on = engine.generate(equation, predicted, regime, alpha, token_budget)
                        on_seconds = perf_counter() - started
                        on_metrics = verifier.evaluate_generation(equation, on)
                        on_bleu = compute_bleu(reference, normalize_answer(on.answer, predicted), predicted)

                    outcome = {
                        "alpha": alpha, "eq_id": i, "run": run, "equation": equation,
                        "type_eq_raw": raw_type, "type_eq": true_type, "predicted_class": predicted,
                        "classifier_correct": predicted == true_type, "true_answer": answer,
                        "pred_off": off.answer, "pred_on": on.answer,
                        **{f"{key}_off": value for key, value in off_metrics.items()},
                        **{f"{key}_on": value for key, value in on_metrics.items()},
                        "bleu_off": off_bleu, "bleu_on": on_bleu, "delta_bleu": on_bleu - off_bleu,
                    }
                    if protocol is not None:
                        outcome.update(
                            **protocol, regime=regime, evaluation_id=row.evaluation_id,
                            token_budget=token_budget, generation_seconds_off=off_seconds,
                            generation_seconds_on=on_seconds,
                        )
                    outcomes.append(outcome)
            if checkpoint is not None:
                _checkpoint(checkpoint, signature, i + 1, outcomes)
                print(f"Completed {i + 1}/{len(equations)} equations", flush=True)
    return pd.DataFrame(outcomes)


_INVALID_XML = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")


def _excel_text(value):
    """Render XML-forbidden characters as visible escapes only in the export."""
    if not isinstance(value, str):
        return value
    return _INVALID_XML.sub(lambda match: ascii(match[0])[1:-1], value)


def save_results(results, path):
    """Save complete runs atomically and keep model text literal in Excel."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as file:
        temporary = Path(file.name)
    try:
        with pd.ExcelWriter(temporary, engine="openpyxl") as writer:
            export = results.copy()
            for column in export.select_dtypes(include=["object", "string"]):
                export[column] = export[column].map(_excel_text)
            export.to_excel(writer, index=False)
            for row in writer.sheets["Sheet1"].iter_rows():
                for cell in row:
                    if cell.data_type == "f":
                        cell.data_type = "s"
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
