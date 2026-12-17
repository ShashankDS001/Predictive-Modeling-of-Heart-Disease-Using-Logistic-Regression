# Coronary heart disease classification

Explores Framingham data with visualizations and logistic regression for the ten-year coronary heart disease outcome.

## Reproduce the analysis

Place `framingham.csv` under `data/`. Use the original 16-column layout with `TenYearCHD` last. The [script](heart_disease.py) selects columns 2, 11 and 15 by position.

```sh
python -m pip install -r requirements.txt
python heart_disease.py
```

Close each plot to continue. The script drops incomplete rows, uses a 70/30 split with seed 21 and prints accuracy, a confusion matrix and a classification report.

The [original project report](Shashank_Shekhar_Report.docx) provides additional context. This educational analysis is unsuitable for clinical decisions.
