# Health Insurance Charge Prediction

A regression model that predicts individual medical insurance charges based on personal attributes like age, BMI, smoking status, and number of children. Built with scikit-learn using a proper preprocessing pipeline, some feature engineering, and a full evaluation workflow (residuals, ROC-AUC, learning curves).

## Files

```
.
├── Insurance_Charge_Prediction_Model_Training.ipynb   # Full training and evaluation notebook
├── Health_insurance_cleaned.csv                       # Dataset used for training
└── README.md
```

## Dataset

`Health_insurance_cleaned.csv` contains 1,337 records with 7 columns:

| Column | Description |
|---|---|
| age | Age of the individual |
| sex | male / female |
| bmi | Body mass index |
| children | Number of dependents covered |
| smoker | yes / no |
| region | northeast, northwest, southeast, southwest |
| charges | Medical insurance charges billed (target variable) |

## What the notebook does

**Feature engineering**
Two extra features are derived before training:
- `obese`, a binary flag for BMI >= 30
- `smoker_obese`, an interaction term (smoker x obese)

The idea behind `smoker_obese` is that insurers don't price smoking and obesity as separate, additive risks. Someone who is both tends to cost a lot more than the sum of the two individual effects, and a plain linear model can't pick that up on its own unless you give it the interaction directly.

**Preprocessing**
Categorical columns (sex, smoker, region) are one-hot encoded and numeric columns are scaled, both handled through a single `ColumnTransformer` inside an sklearn `Pipeline`, so the same transformations get applied consistently to training and test data.

**Model**
Ridge Regression (alpha = 1.0). Ridge was used instead of plain linear regression to keep the coefficients regularized, since the encoded feature set includes a decent number of one-hot columns.

**Evaluation**
The notebook goes past a single R2 number:
- Standard regression metrics (MAE, MSE, RMSE, R2)
- Actual vs predicted scatter plot
- Residuals vs predicted plot, to check for patterns the model is missing
- Residual distribution histogram
- ROC-AUC on a high vs low charges split (median threshold), to see how well the model ranks people by risk
- Learning curves (training vs validation MSE across sample sizes), to check for overfitting/underfitting

**Manual testing**
The last section is a small interactive CLI where you can type in age, sex, BMI, children, smoker status, and region, and get a predicted charge back from the trained model.

## Results (test set)

| Metric | Value |
|---|---|
| MAE | 2,351.78 |
| MSE | 14,893,703.97 |
| RMSE | 3,859.24 |
| R2 | 0.87 |
| ROC-AUC (high vs low charges) | 0.96 |

An R2 of 0.87 means the model explains most of the variance in charges, and the 0.96 AUC shows it's very good at ranking who's likely to have high vs low costs even before getting the exact dollar amount right.

## Getting started

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install pandas numpy scikit-learn matplotlib
```

Open the notebook in Jupyter or Colab and point `file_path` to `Health_insurance_cleaned.csv`.

## Possible next steps

- Try other models (Random Forest, Gradient Boosting) to see if the remaining error can be reduced further
- Cross-validate the Ridge alpha instead of using a fixed value
- Add confidence intervals around predictions
- Look more closely at the cases with the largest residuals to see what the model is consistently missing

## Tools used

Python, pandas, NumPy, scikit-learn, matplotlib
