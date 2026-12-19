"""Run the evaluation notebooks in order using the project's Jupyter kernel."""

import argparse
import os
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from evaluation_protocol import MODEL_TAGS, RESULTS_FOLDER, ROOT


NOTEBOOKS = (
    "01_Validation.ipynb",
    "02_SelectConfiguration.ipynb",
    "03_FinalTest.ipynb",
)
KERNEL = "cognitive-routing-cuda"


class ProgressClient(NotebookClient):
    def process_message(self, msg, cell, cell_index):
        if msg["msg_type"] == "stream":
            for line in msg["content"]["text"].splitlines():
                if line.startswith("Completed "):
                    log(line)
        return super().process_message(msg, cell, cell_index)


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def run_notebook(name, destination, env):
    notebook = nbformat.read(ROOT / "code" / name, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    notebook.metadata.pop("widgets", None)

    def report_cell(cell, cell_index):
        if cell.cell_type == "code" and cell.source.strip():
            heading = cell.source.splitlines()[0].lstrip("# ")
            log(f"  {cell_index + 1}: {heading}")

    destination.parent.mkdir(parents=True, exist_ok=True)
    log(f"Running {name} [{destination.parent.name}]")
    try:
        # A fresh kernel for each notebook releases its process and CUDA memory on exit.
        ProgressClient(
            notebook, kernel_name=KERNEL, timeout=None,
            on_cell_start=report_cell, resources={"metadata": {"path": str(ROOT)}},
        ).execute(env=env)
    finally:
        nbformat.write(notebook, destination)
        log(f"Saved notebook log: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_mutually_exclusive_group()
    stages.add_argument("--validation-only", action="store_true",
                        help="run validation and CPU selection, without opening the test set for inference")
    stages.add_argument("--final-only", action="store_true",
                        help="run notebook 03 with the saved validation choice, without rerunning selection or summary")
    parser.add_argument("--models", nargs="+", choices=MODEL_TAGS, default=MODEL_TAGS,
                        help="models to evaluate (default: all four)")
    parser.add_argument("--models-dir", type=Path, default=ROOT.parent / "models",
                        help="directory containing the local model folders")
    args = parser.parse_args()
    selected = set(args.models)
    models = tuple(tag for tag in MODEL_TAGS if tag in selected)
    log_dir = ROOT / "outputs" / RESULTS_FOLDER / "notebooks"
    env = dict(os.environ, COGNITIVE_ROUTING_MODELS_DIR=str(args.models_dir.resolve()))

    notebooks = NOTEBOOKS[:2] if args.validation_only else NOTEBOOKS
    if args.final_only:
        notebooks = NOTEBOOKS[2:]
    for tag in models:
        model_env = dict(env, COGNITIVE_ROUTING_MODEL=tag)
        for name in notebooks:
            run_notebook(name, log_dir / tag / name, model_env)

    if args.validation_only:
        log(f"Validation finished: {ROOT / 'outputs' / RESULTS_FOLDER}")
        return
    if args.final_only:
        log(f"Final test finished: {ROOT / 'outputs' / RESULTS_FOLDER}")
        return
    summary_env = dict(env, COGNITIVE_ROUTING_SUMMARY_MODELS=",".join(models))
    run_notebook("04_FinalResults.ipynb", log_dir / "summary" / "04_FinalResults.ipynb", summary_env)
    log(f"Finished: {ROOT / 'outputs' / RESULTS_FOLDER}")


if __name__ == "__main__":
    main()
