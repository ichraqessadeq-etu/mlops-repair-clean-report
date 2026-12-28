# Does a clean report mean a working pipeline?

Code and data for **"Does a Clean Report Mean a Working Pipeline? Repairing Operational Hallucinations by Defect Class in
LLM-Generated MLOps Code"** (I. Essadeq, S. Nouh, K. Kandali; LTIM, Faculty of Sciences Ben M'Sick, Hassan II University of
Casablanca). The article extends the ICAIS'26 paper on self-healing MLOps.

The study repairs 181 defective pipelines, taken from the 380 artifacts of our
[generation study](https://github.com/ichraqessadeq-etu/icbdaia-structure-first-mlops), and executes each of them before and
after repair.

| Name in the data | Strategy |
|---|---|
| `R2` | deterministic rules of the conference paper, unchanged |
| `R2x` | extended rules: seeds only where flagged, unresolved imports redirected |
| `R0_claude-haiku-5-5` | unguided re-prompt ("Improve the following MLOps Python project."), one call |
| `R1_gpt-4o`, `R1_claude-haiku-5-5` | guided repair: detector report, environment and module list, up to three rounds |

Defect classes: `RVH` (missing seed), `X1` (project module that does not exist), `X2` (package outside the environment).

All model answers, repaired files and execution results are included, so **every number of the article can be recomputed
without any API call**.

## Layout

```
code/repair_study.py       corpus, detectors, rules, model repairs, execution, report
code/icais_rules.py        rules of the conference paper (R2)
code/source_edit.py        seed insertion that keeps the source text
code/original_tests.py     runs the original tests on the repaired code
code/failure_messages.py   runs again the clean artifacts that still fail and keeps their error messages
code/compare_models.py     three success criteria and paired comparisons
code/paper_numbers.py      every number of the article -> paper/numbers.json
code/paper_figures.py      figures and table rows of the article
code/make_review.py        blind sheet of the manual check (seeded draw)
code/review_agreement.py   agreement and Cohen's kappa
code/shared/               modules of the generation study, copied unchanged
code/data/corpus.json      the 380 artifacts as named files, with their defects
code/data/repairs/         one file per strategy and artifact: repaired files, remaining defects, tokens, cost, model answers
code/data/execution/       pytest results before repair (`before`) and after each strategy
code/data/original_tests/  pytest results with the original tests put back
code/data/failure_messages.json   error messages of these artifacts
paper/                     numbers, figures and table rows
manual_check/              sheet key and answers of the manual check (`oui` yes, `non` no, `doute` undecided)
```

## Recomputing the numbers (free, about one minute)

```
pip install matplotlib
cd code
python paper_numbers.py
python paper_figures.py
python review_agreement.py ../manual_check/answers.csv
```

## Executing the artifacts (free)

Results are read from `code/data/`; an artifact is executed only if its result file is missing. The pinned environment is Python
3.7.7 with pandas 1.3.5, numpy 1.21.6, scikit-learn 1.0.2, scipy 1.7.3, mlflow 1.30.1, pytest 7.4.4, joblib 1.3.2, matplotlib
3.5.3 and PyYAML 6.0.1. Set `PINNED_PYTHON` to its interpreter and `FRAUD_CSV` to the absolute path of a sample of the public
credit-card data (not redistributed; `prepare_fraud.py` of the generation study builds it).

```
python repair_study.py --execute
python original_tests.py
python failure_messages.py      # always runs its 224 artifacts again
```

**The artifacts are code written by language models. Run them in an isolated environment.**

## Repairing with a model (paid)

Copy `code/.env.example` to `code/.env` and add your keys. Each run stops before its budget and can be resumed. Existing results
are not repeated.

```
python repair_study.py --estimate
python repair_study.py --llm haiku --strategy R1 --budget-usd 1.8
```

## Notes on the data

- **Test outcomes.** The shared pytest parser can read a log line that starts with `ERROR` as a test. `real_tests()` in
  `repair_study.py` removes these lines, and all published counts use the filtered outcomes.
- **Seeds of R2.** The published rules import NumPy under an alias that the detector does not follow. `paper_numbers.py` rewrites
  the alias before counting; `repair_study.py --report` gives the raw count.
- **Relative imports.** The X1 detector reads absolute imports only. `paper_numbers.py` counts the relative imports of missing modules
  separately (`missing_relative`).
- **Repeated repairs.** The files of five artifacts were first extracted incorrectly. They were corrected and their repairs repeated;
  only the corrected versions are given.
- **Paths.** The user name of the machine was replaced by `user` in the pytest messages. Nothing else was edited.
- **Manual check.** One author gave the answers without seeing the strategy or the verdict of the criterion. Free-text remarks are
  not included.
- Some comments and folder names keep the names used during the study.

## Licence

MIT for the code (see `LICENSE`). Please cite the article and this repository (`CITATION.cff`).
