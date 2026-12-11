# Predicting Five-Year Charge-Offs in SBA Loans Across Disbursement Cohorts

Jinrui Wang · DATASCI 507 · University of Michigan

This project evaluates how well logistic regression and histogram gradient boosting predict five-year loan charge-offs across disbursement cohorts in U.S. SBA 7(a) loan records. On the 2020–2021 evaluation cohort (72,073 loans; 2.65% charge-off rate), adding indicators for common recorded loan terms and amount bands substantially improves logistic regression ranking, capturing 83.5% of recorded charge-offs in the top score decile.

## Running the Analysis

From the project root, set up a Python 3.11+ virtual environment and install dependencies:

```sh
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then open `notebooks/sba_chargeoffs.ipynb` in Jupyter and run all cells in order. The notebook runs the unit tests, builds the cohort, trains and evaluates the models, and regenerates the tables and figures in `results/`.

On the first run, the code downloads the September 30, 2026 SBA 7(a) FOIA files (~445 MB) into `data/raw/` and verifies them against `results/source_manifest.json`. Subsequent runs reuse the local files.

## Project Structure

- `notebooks/sba_chargeoffs.ipynb`: End-to-end reproducible workflow.
- `src/`: Data download and audit (`analysis.py`), encoding sensitivity study (`encoding_study.py`), and report figure generation (`final_figures.py`).
- `tests/`: Unit tests for cohort eligibility and audit accounting.
- `results/`: Generated metrics, audit summaries, and figures.
- `model_card/README.md`: Model card summarizing intended use and limitations.
- `report/Final_Report.pdf`: Final IEEE-format PDF report.