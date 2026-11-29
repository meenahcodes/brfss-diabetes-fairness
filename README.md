# Fairness-Aware Machine Learning for Diabetes Prediction

## Overview

This project explores machine learning approaches for predicting diabetes-related health outcomes using the Behavioral Risk Factor Surveillance System (BRFSS) 2015 dataset.

The project investigates predictive performance and fairness across demographic groups, particularly age and sex. It compares conventional machine learning models with fairness-aware approaches to examine how predictive performance and fairness trade-offs can be evaluated.

The project originated from my MSc Computing dissertation and has been organised into reusable Python modules.

## Objectives

- Develop and evaluate machine learning models for diabetes prediction.
- Compare model performance across different modelling approaches.
- Investigate fairness across age and sex groups.
- Explore fairness mitigation techniques.
- Evaluate performance and fairness trade-offs.
- Organise analytical code into reusable Python modules.

## Dataset

The analysis uses the BRFSS 2015 diabetes health indicators dataset.

The dataset contains health-related indicators and demographic information used to explore diabetes prediction.

The dataset is not included in this repository. Users should obtain the dataset from its original source and follow the applicable data-use terms.

## Machine Learning Models

The project explores:

- Logistic Regression
- Random Forest
- XGBoost

## Fairness Evaluation and Mitigation

The project investigates fairness across age and sex groups, including intersectional analysis.

Fairness metrics explored include:

- Demographic Parity Difference (DPD)
- Equal Opportunity Difference (EOD)
- Equalized Odds Difference (EOdds)
- Selection Rate (SR)
- True Positive Rate (TPR)
- False Positive Rate (FPR)

Fairness mitigation approaches explored include:

- Reweighing
- Class weighting
- Exponentiated Gradient
- Global threshold tuning
- Threshold Optimizer

## Project Structure

```text
brfss-diabetes-fairness/
├── notebooks/
│   └── brfss_diabetes_fairness_analysis.ipynb
├── src/
│   ├── preprocessing.py
│   ├── models.py
│   ├── evaluation.py
│   └── fairness.py
├── requirements.txt
├── .gitignore
└── README.md

## Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Fairlearn
- Matplotlib
- Seaborn
- Jupyter Notebook

## Repository Development

The reusable code was extracted from the dissertation analysis into modular Python files.

The modules were subjected to functional checks in Google Colab, including model fitting and prediction, evaluation functions, fairness calculations, threshold tuning, reweighing and fairness-aware model helpers.

The modular code is intended to support reuse and further development of the analysis.

## Limitations

- The dataset represents a particular population and period and may not generalise to other populations or settings.
- Predictive performance does not establish clinical usefulness.
- Fairness metrics are sensitive to group sizes, outcome distributions and modelling decisions.
- Fairness metrics do not independently establish that a model is equitable or suitable for real-world use.

## Author

Aminat Ajose
MSc Computing dissertation project.
