# Consumer Lending Risk Insights
A beginner-friendly EDA and hypothesis testing case study.

## How to run
1. Extract the project. Keep the original CSV files in `data/raw/`.
2. Install libraries: `python -m pip install -r requirements.txt`.
3. Run `python scripts/data_cleaning.py` to rebuild the processed datasets and quality summary.
4. Open `notebooks/credit_risk_eda.ipynb` in Jupyter and run all cells. The notebook reads raw inputs to show every analysis step.
5. Alternatively run `python scripts/credit_risk_analysis.py`.

## Contents
- `data/raw/`: Original applicant, previous loan and metadata files.
- `data/processed/`: Cleaned applicant-level data and aggregated loan history.
- `data/quality/`: Column-level missing value summary.
- `visualizations/`: Seven charts.
- `reports/`: Data cleaning, EDA and executive summary PDFs, plus credit policy.
- `presentation/`: PowerPoint presentation.

## Notes
The default indicator represents recorded payment difficulties. The 8% comparison rate is a classroom assumption, not a verified industry benchmark. No validated predictive model is claimed. Large raw and processed CSVs are tracked with Git LFS; install Git LFS and run `git lfs pull` after cloning to download the full datasets. Follow your institution's disclosure rules and review the analysis before submission.
