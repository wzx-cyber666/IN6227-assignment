import pandas as pd
import numpy as np
import time
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, average_precision_score
)

columns = [
    "age","workclass","fnlwgt","education","education-num","marital-status",
    "occupation","relationship","race","sex","capital-gain","capital-loss",
    "hours-per-week","native-country","income"
]

train = pd.read_csv(r"C:\Users\76057\Desktop\Census Income Data Set\adult.data", names=columns, na_values=" ?", skipinitialspace=True)
test = pd.read_csv(r"C:\Users\76057\Desktop\Census Income Data Set\adult.test", names=columns, na_values=" ?", skipinitialspace=True, skiprows=1)

test["income"] = test["income"].str.replace(".", "", regex=False).str.strip()

X_train, y_train = train.drop("income", axis=1), train["income"].str.strip()
X_test, y_test = test.drop("income", axis=1), test["income"].str.strip()

num_cols = ["age","fnlwgt","education-num","capital-gain","capital-loss","hours-per-week"]
cat_cols = [c for c in X_train.columns if c not in num_cols]

numeric_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])
categorical_tf = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])
preprocessor = ColumnTransformer([
    ("num", numeric_tf, num_cols),
    ("cat", categorical_tf, cat_cols)
])
logreg = Pipeline([
    ("prep", preprocessor),
    ("clf", LogisticRegression(max_iter=1000, class_weight="balanced"))
])
rf = Pipeline([
    ("prep", preprocessor),
    ("clf", RandomForestClassifier(random_state=42, class_weight="balanced"))
])

logreg_grid = {"clf__C": [0.5, 1.0, 2.0], "clf__solver": ["liblinear", "lbfgs"]}
rf_grid = {"clf__n_estimators": [200, 400], "clf__max_depth": [None, 20], "clf__min_samples_split": [2, 10]}
models = [("Logistic Regression", logreg, logreg_grid), ("Random Forest", rf, rf_grid)]
results = []
for name, model, grid in models:
    print(f"\n=== Training {name} ===")
    start = time.time()
    gridcv = GridSearchCV(model, grid, cv=StratifiedKFold(3), scoring="f1", n_jobs=-1)
    gridcv.fit(X_train, y_train)
    train_time = time.time() - start

    best = gridcv.best_estimator_
    print("Best Params:", gridcv.best_params_)

    start = time.time()
    y_pred = best.predict(X_test)
    pred_time = time.time() - start

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, pos_label=">50K")
    rec = recall_score(y_test, y_pred, pos_label=">50K")
    f1 = f1_score(y_test, y_pred, pos_label=">50K")
    try:
        y_score = best.predict_proba(X_test)[:, list(best.classes_).index(">50K")]
        roc = roc_auc_score(y_test == ">50K", y_score)
        pr = average_precision_score(y_test == ">50K", y_score)
    except:
        roc = pr = np.nan

    results.append({
        "Model": name,
        "Accuracy": acc,
        "Precision": prec,
        "Recall": rec,
        "F1": f1,
        "ROC-AUC": roc,
        "PR-AUC": pr,
        "Train(s)": train_time,
        "Predict(s)": pred_time
    })

df = pd.DataFrame(results)
print(df)
df.to_csv("model_comparison.csv", index=False)
