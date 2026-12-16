"""Re-score saved continuations with the full-sequence rules from c51c0ee."""

import json
import os
import sys
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

if __name__ == "__main__":
    os.environ["COGNITIVE_ROUTING_PROFILE"] = "original_io"

from evaluation_protocol import (
    BASELINE, CLASSES, FINAL_BUDGETS, MODEL_TAGS, RESULTS_FOLDER, ROOT, USE_ORIGINAL_IO,
    VALIDATION_TOKENS, input_file, read_final_results, read_validation, result_file,
    select, sha256,
)

sys.path.insert(0, str(ROOT / "classifier" / "src"))
from routed_inference import compute_bleu, make_prompt, normalize_answer, save_results
from steering_io import extract_boxed, original_answer
from symbolic_verification import SymbolicVerifier


SOURCE = ROOT / "outputs" / "evaluation"
DESTINATION = ROOT / "outputs" / RESULTS_FOLDER


def rescore(frame, verify):
    """Reconstruct prompt + decoded text. Recheck SymPy only for changed answers."""
    updated = frame.copy()
    for side in ("off", "on"):
        answers, statuses, scores, symbolic = [], [], [], []
        for row in frame.to_dict("records"):
            equation, label = row["equation"], row["predicted_class"]
            text = row[f"generated_text_{side}"]
            previous = row[f"pred_{side}"]
            if len(text) >= 32767 or extract_boxed(text) != previous:
                raise ValueError(f"Check saved continuation for {row['evaluation_id']} ({side})")
            answer, status = original_answer(make_prompt(equation, label) + text, text)
            reference = normalize_answer(row["true_answer"], label)
            scores.append(compute_bleu(reference, normalize_answer(answer, label), label))
            answers.append(answer)
            statuses.append(status)
            symbolic.append(row[f"symbolic_status_{side}"] if previous == answer
                            else verify(equation, answer))
        updated[f"pred_{side}"] = answers
        updated[f"answer_status_{side}"] = statuses
        updated[f"bleu_{side}"] = scores
        updated[f"symbolic_status_{side}"] = symbolic
        updated[f"symbolic_correct_{side}"] = updated[f"symbolic_status_{side}"].eq("correct")
    updated["delta_bleu"] = updated["bleu_on"] - updated["bleu_off"]
    return updated


def comparison(before, after):
    # Each setting already has one row per equation. Don't count repeated 'off' columns.
    metrics = pd.DataFrame({
        "Класс": after.type_eq,
        "BLEU по продолжению": before.bleu_on,
        "BLEU исходный": after.bleu_on,
        "SymPy по продолжению": before.symbolic_status_on.eq("correct"),
        "SymPy исходный": after.symbolic_status_on.eq("correct"),
        "Изменено ответов": before.pred_on.ne(after.pred_on),
        "Из запроса": after.answer_status_on.eq("prompt_box"),
    })
    means = list(metrics.columns[1:5])
    counts = list(metrics.columns[5:])
    for (regime, alpha), group in metrics.groupby([after.regime, after.alpha], sort=False):
        classes = group.groupby("Класс")
        macro = classes[means].mean().loc[list(CLASSES)].mean()
        for label, rows in [("macro", group), *classes]:
            yield {
                "Этап": after.evaluation_stage.iloc[0], "Модель": after.model_tag.iloc[0],
                "Токены": after.token_budget.iloc[0], "Режим": regime, "α": alpha,
                "Класс": label, "N": len(rows),
                **(macro if label == "macro" else rows[means].mean()).to_dict(),
                **rows[counts].sum().to_dict(),
            }


def write_report(records):
    table = pd.DataFrame(records)
    with NamedTemporaryFile(dir=DESTINATION, suffix=".xlsx", delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with pd.ExcelWriter(path, engine="openpyxl") as writer:
            for name, mask in (("Сводка", table["Класс"].eq("macro")),
                               ("По классам", table["Класс"].ne("macro"))):
                table.loc[mask].to_excel(writer, sheet_name=name, index=False)
                ws = writer.sheets[name]
                ws.freeze_panes = "H2"
                ws.auto_filter.ref = ws.dimensions
                for cell in ws[1]:
                    cell.font = Font(bold=True, color="FFFFFF")
                    cell.fill = PatternFill("solid", fgColor="193853")
                for i, width in enumerate([16, 20, 11, 13, 8, 21, 8, 26, 20, 27, 21, 23, 16], 1):
                    ws.column_dimensions[get_column_letter(i)].width = width
                for row in ws.iter_rows(min_row=2):
                    for cell in row[7:9]:
                        cell.number_format = "0.0000"
                    for cell in row[9:11]:
                        cell.number_format = "0.00%"
                    if row[3].value == "baseline":
                        for cell in row:
                            cell.fill = PatternFill("solid", fgColor="E2EFF7")
        path.replace(DESTINATION / "comparison.xlsx")
    finally:
        path.unlink(missing_ok=True)


def main():
    if not USE_ORIGINAL_IO or RESULTS_FOLDER != "evaluation_original_io":
        raise ValueError("Enable USE_ORIGINAL_IO to replay into a separate directory")
    records = []
    with SymbolicVerifier() as verifier:
        verify = lru_cache(maxsize=None)(verifier.verify)
        for tag in MODEL_TAGS:
            choice = json.loads((SOURCE / f"selection_{tag}.json").read_text(encoding="utf-8"))
            for stage, budget in [("validation", VALIDATION_TOKENS),
                                  *(("final_test", b) for b in FINAL_BUDGETS)]:
                target = result_file(ROOT, stage, tag, budget)
                source = SOURCE / target.name
                data = input_file(ROOT, stage)
                if sha256(data) != choice[f"{stage}_sha256"]:
                    raise ValueError(f"Split differs from {source}")
                if stage == "validation":
                    if sha256(source) != choice["validation_results_sha256"]:
                        raise ValueError(f"Validation file differs from selection for {tag}")
                    read_validation(source, data, tag, sha256(data))
                before = pd.read_excel(source, keep_default_na=False)
                if not before.input_fingerprint.eq(choice["input_fingerprint"]).all():
                    raise ValueError(f"Input fingerprint mismatch in {source}")
                if stage == "final_test":
                    expected = {BASELINE, (choice["selected"]["regime"], choice["selected"]["alpha"])}
                    if set(zip(before.regime, before.alpha)) != expected:
                        raise ValueError(f"Unexpected settings in {source}")
                after = rescore(before, verify)
                after["replay_source_sha256"] = sha256(source)
                if target.exists():
                    cached = pd.read_excel(target, keep_default_na=False)
                    pd.testing.assert_frame_equal(cached, after, check_dtype=False)
                else:
                    save_results(after, target)
                if stage == "validation":
                    _, selected = select(ROOT, tag)
                    if selected != choice["selected"]:
                        raise ValueError(f"Selection changed for {tag}. Run notebook 03 for {selected}.")
                else:
                    read_final_results(ROOT, tag, budget)
                records.extend(comparison(before, after))
                print(target.name, len(after), "rows", flush=True)
    write_report(records)
    print(DESTINATION / "comparison.xlsx")


if __name__ == "__main__":
    main()
