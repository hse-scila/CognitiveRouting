# Cognitive Routing
This is a repository of a "Cognitive Routing of Steering-Vector Experts for Mathematical Reasoning in Language Models" paper.
## Datasets
Every dataset used or obtained in the work can be found in the [data](data/) folder. Every dataset is a set of differential equations with solution and additional marks.

Datasets, that were used to train steering vectors are in [datasets](data/datasets/) subfolder and are diveded into 3 different equation types (inhomogeneous, polynomial and separable) as steering vectors were trained for different type of differential equation separately. In each of these you can find 3 datasets - train, train_short and test.

In the same [datasets](data/datasets/) folder you can find the [test dataset](data/datasets/test_all.xlsx) used to obtain main results of the work. It currently contains 244 equations: 119 inhomogeneous, 64 separable, and 61 polynomial.

Main results of the work can be found in [results](data/results). They are divided by number of permitted output tokens - 500 or 2000.

## Code
[Here](code/) you can find all code as jupyter notebooks that were used in the work. 
- Main [nootebok](code/CognitiveRouting.ipynb) - it classifies the equation into 1 of 3 classes, then tries to give a solution by using AI model with our trained steering vectors.
- Notebooks used to [tune](code/inhomogeneous_steering_tune.ipynb) and [infer](code/inhomogeneous_steering_tune.ipynb) steering vectors for inhomogeneous equations.
- Notebooks used to [tune](code/polynomial_steering_tune.ipynb) and [infer](code/polynomial_steering_tune.ipynb) steering vectors for polynomial equations.
- Notebooks used to [tune](code/separable_steering_tune.ipynb) and [infer](code/separable_steering_tune.ipynb) steering vectors for separable equations.

In the folder [steering](steering/) you can find trained steering vectors for 3 types of differential equations for 4 models.
## Installation 

```bash
git clone https://github.com/hse-scila/CognitiveRouting
```
No additional dependencies needed. Everything will be automatically installed in jupyter notebook or jupyter notebook will guide you to install any needed libraries via pip.  
## Guide
In the folder [code](code/) you can find the main [jupyter notebook](code/CognitiveRouting.ipynb) of the project. Run to reproduce the main results. Run other notebooks to reproduce training and inferring of steering vectors.

To reproduce steering vectors, use inference and tune notebooks in the [code](code/) folder and [datasets](data/datasets).  

Before running an inference notebook, install symbolic verification dependencies
in the same Python environment as the notebook:

```bash
python -m pip install -r code/requirements-symbolic.txt
python -m unittest discover -s code/tests
```

New inference results include the generated continuation, its token count
(including EOS when produced), the stop reason, the boxed-answer status and the
symbolic verification status. The verifier checks explicit solution families
against the input equation on their common domain and checks that the family
has enough independent arbitrary constants. Parse failures, timeouts and
unsupported forms are recorded separately. Existing BLEU result columns are
also available.

## Inference protocol for the revised evaluation

The default splits in [data/evaluation_matched](data/evaluation_matched/) contain 90 validation
equations (30 per class) and 244 final-test equations (61 polynomial,
64 separable, and 119 inhomogeneous). Both splits use new synthetic equations
with symbolically verified references. Their generator excludes equations from
the existing training and test workbooks and both archived CSV splits.
To reproduce the generator in a new directory, run
`python code/prepare_evaluation_data.py --matched --output-dir data/reproduction`.
The generator keeps the polynomial algorithm, prints two products with explicit
multiplication for the separable class, and independently samples an operator
and a single forcing term from the second-order training sheet before solving
the ODE with SymPy. The same seed, library versions and source files are needed.
The CSV files and their checksums define the experiment. Keep these files frozen
when comparing models. This protocol was designed after examining earlier runs.

To run the entire evaluation unattended, run this from the project directory:

```powershell
.\.venv-inference\Scripts\python.exe .\code\run_evaluation.py
```

The runner uses `nbclient` to execute notebooks 01–03 for each of the four
models, then 04 once. It uses a fresh kernel per notebook and stops on the first
error. It saves executed notebook copies under `notebooks/` in the active results directory.
Use `--models qwen` for a single model or `--models-dir` for a different model
directory. A subset produces a separate summary such as `final_summary_qwen.xlsx`.
For validation and configuration selection only, add `--models qwen --validation-only`.
The first notebook saves a temporary JSON checkpoint after each complete equation
under `outputs/evaluation_matched/`. Restart the same command after an interruption
to resume. Avoid starting two runs for the same model at once.

To run the notebooks manually, start local Jupyter from the project directory with
`.\.venv-inference\Scripts\jupyter-notebook.exe`. Open the notebooks in `code/`
and select **Python (CognitiveRouting CUDA)**.
Use **Run All** in this order for each `MODEL_TAG`. The two inference notebooks
default to the sibling `models` directory and accept another `MODELS_DIR` in
their settings cell.

1. [Validation](code/01_Validation.ipynb) evaluates the unsteered baseline and
   ten steering settings at 2,000 tokens with the existing tensors.
2. [Configuration selection](code/02_SelectConfiguration.ipynb) uses the
   unweighted mean of the three class means of sentence BLEU. SymPy scores are
   reported separately. Ties prefer the baseline,
   smaller absolute steering strength, the full bank, and positive steering,
   in that order. The selected setting is saved as JSON.
3. [Final test](code/03_FinalTest.ipynb) uses the saved setting and baseline at
   2,000 tokens for the primary comparison and 500 for the budget comparison.
   The notebook verifies the input fingerprints and saves each budget separately.
4. [Final results](code/04_FinalResults.ipynb) reads the chosen models and budgets
   and exports symbolic accuracy, BLEU, length, truncation and 95% paired
   bootstrap confidence intervals for the change in accuracy. The intervals
   measure variation across equations with fixed weights.

Each inference uses deterministic greedy
decoding. Validation and final test reuse complete result files after checking
them. The selection and summary notebooks run on CPU.
[CognitiveRouting.ipynb](code/CognitiveRouting.ipynb) remains available for
manual exploratory settings.

### Reproducing the original answer extraction

The default `matched` profile uses full-sequence decoding and literal boxed-answer
extraction from the original routing notebook (c51c0ee). It writes to
`outputs/evaluation_matched/`. To reproduce earlier runs set the environment
variable `COGNITIVE_ROUTING_PROFILE` before starting Python or Jupyter.
Both archived profiles use `data/evaluation/` and symbolic configuration selection.
The `original_io` profile writes full-sequence results to `outputs/evaluation_original_io/`.
The `continuation` profile uses continuation-only extraction and `outputs/evaluation/`.

Run `python code/replay_original_io.py` from the project root to score the saved
continuations from all four models and both test budgets, then run notebook 04
with the `original_io` profile for that summary. The replay uses the original prompt concatenated with
the saved decoded continuation. It recomputes BLEU for every answer and checks
changed answers with SymPy. The comparison workbook reports class means and
their unweighted macro average. A `prompt_box` status flags a box taken from
the instruction, which the original rule can score even when the model omits
an answer. The replay keeps the original scores for these rows.

## Models
Following models were used in the project. To reproduce experiments, download this models from Hugging face website and put them inside [models/](models/) folder:
- [OpenMath-Nemotron-1.5B](https://huggingface.co/nvidia/OpenMath-Nemotron-1.5B)
- [Open-Reasoner-Zero-1.5B](https://huggingface.co/Open-Reasoner-Zero/Open-Reasoner-Zero-1.5B)
- [Qwen2.5-Math-1.5B](https://huggingface.co/Qwen/Qwen2.5-Math-1.5B)
- [Gemma-3-1B](https://huggingface.co/google/gemma-3-1b-it)
