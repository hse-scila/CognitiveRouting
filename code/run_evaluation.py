"""Run the evaluation notebooks in order using the project's Jupyter kernel."""

import argparse
import os
from datetime import datetime
from pathlib import Path

import nbformat
from nbclient import NotebookClient

from evaluation_protocol import MODEL_TAGS, ROOT


NOTEBOOKS = (
    "01_Validation.ipynb",
    "02_SelectConfiguration.ipynb",
    "03_FinalTest.ipynb",
)
KERNEL = "cognitive-routing-cuda"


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
        NotebookClient(
            notebook, kernel_name=KERNEL, timeout=None,
            on_cell_start=report_cell, resources={"metadata": {"path": str(ROOT)}},
        ).execute(env=env)
    finally:
        nbformat.write(notebook, destination)
        log(f"Saved notebook log: {destination}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODEL_TAGS, default=MODEL_TAGS,
                        help="models to evaluate (default: all four)")
    parser.add_argument("--models-dir", type=Path, default=ROOT.parent / "models",
                        help="directory containing the local model folders")
    args = parser.parse_args()
    selected = set(args.models)
    models = tuple(tag for tag in MODEL_TAGS if tag in selected)
    log_dir = ROOT / "outputs" / "evaluation" / "notebooks"
    env = dict(os.environ, COGNITIVE_ROUTING_MODELS_DIR=str(args.models_dir.resolve()))

    for tag in models:
        model_env = dict(env, COGNITIVE_ROUTING_MODEL=tag)
        for name in NOTEBOOKS:
            run_notebook(name, log_dir / tag / name, model_env)

    summary_env = dict(env, COGNITIVE_ROUTING_SUMMARY_MODELS=",".join(models))
    run_notebook("04_FinalResults.ipynb", log_dir / "summary" / "04_FinalResults.ipynb", summary_env)
    log(f"Finished: {ROOT / 'outputs' / 'evaluation'}")


if __name__ == "__main__":
    main()
