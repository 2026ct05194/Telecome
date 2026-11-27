Telco Customer Churn Classification
Problem statement
Build five supervised machine-learning classifiers that predict whether a telecom customer will churn, then compare Accuracy, AUC, Precision, Recall, F1 and MCC.
Dataset description
Source: Kaggle, IBM Telco Customer Churn
Kaggle URL: https://www.kaggle.com/datasets/blastchar/telco-customer-churn
File: `WA\_Fn-UseC\_-Telco-Customer-Churn.csv`
Size: 7,043 customer records and 21 original columns
Target: `Churn` (`Yes` or `No`)
Feature types: numeric (`tenure`, `MonthlyCharges`, `TotalCharges`, `SeniorCitizen`) and categorical service, contract, billing and demographic fields
Missing values: blank strings in `TotalCharges` are converted to NaN and median-imputed using training data only
Class balance: examined before modelling; stratification preserves the target distribution
Repository structure
```
.
|-- README.md
|-- requirements.txt
|-- WA\_Fn-UseC\_-Telco-Customer-Churn.csv   # downloaded from Kaggle
|-- model/
|   |-- 2026ct05194\_ML\_Assisgnment2.ipynb
|  
`-- outputs/
    |-- model\_comparison.csv
    |-- metrics\_comparison.png
    |-- confusion\_matrices.png
    `-- roc\_curves.png
```
Preprocessing
Remove exact duplicates.
Remove `customerID` from predictors.
Convert `TotalCharges` to numeric and mark blank values missing.
Perform an 80:20 stratified split with `random\_state=42`.
Median-impute and standardize numeric features.
Most-frequent-impute and one-hot encode categorical features.
Fit every transformation only on training data through scikit-learn pipelines.
Model configurations
Logistic Regression: `max\_iter=2000`
Decision Tree: `max\_depth=6`, `min\_samples\_leaf=10`
kNN: `n\_neighbors=11`, distance weighting
Naive Bayes: Gaussian Naive Bayes
Random Forest: 300 trees, depth 12, minimum leaf 3, balanced class weights
Execution
Download the CSV from Kaggle and place it in the repository root.
Create an environment: `python -m venv .venv`
Activate it and run: `pip install -r requirements.txt`
Run `https://github.com/2026ct05194/Telecome`
The run creates `test\_data.csv`, saved models, comparison CSV and all required plots.

GitHub repository link
`https://github.com/2026ct05194/Telecome`
Reproducibility
The split and stochastic models use seed 42. The test set includes the target label and is exported to `test\_data.csv`.
