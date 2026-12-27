"""Predict insurance purchases from age and estimated salary."""
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

SEED = 42
CASES = [(30, 87000), (40, 0), (40, 100000), (50, 0),
         (18, 0), (22, 600000), (35, 2500000), (60, 100000000)]

MODELS = {
    "Logistic Regression": (LogisticRegression(), {"C": [0.1, 1, 10]}),
    "KNN": (KNeighborsClassifier(), {"n_neighbors": [3, 5, 7, 9, 11, 15]}),
    "SVM (RBF)": (SVC(), {"C": [0.1, 1, 10], "gamma": [0.1, 0.5, 1, "scale"]}),
    "Decision Tree": (DecisionTreeClassifier(random_state=SEED),
                      {"max_depth": [2, 3, 4, 5, None], "min_samples_leaf": [1, 5, 10]}),
    "Random Forest": (RandomForestClassifier(random_state=SEED),
                      {"n_estimators": [100, 200], "max_depth": [3, 4, 5, None],
                       "min_samples_leaf": [1, 5]}),
    "Neural Network": (MLPClassifier(max_iter=3000, random_state=SEED),
                       {"hidden_layer_sizes": [(8,), (16,), (16, 8)],
                        "alpha": [0.001, 0.01, 0.1]}),
}


def main():
    data = pd.read_csv("Social_Network_Ads.csv")
    X = data[["Age", "EstimatedSalary"]].values
    y = data["Purchased"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=SEED, stratify=y)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    rows, predictions, fitted = [], {}, {}
    for name, (model, grid) in MODELS.items():
        step = model.__class__.__name__.lower()
        search = GridSearchCV(make_pipeline(StandardScaler(), model),
                              {f"{step}__{k}": v for k, v in grid.items()}, cv=cv)
        search.fit(X_train, y_train)
        best = search.best_estimator_
        start = time.perf_counter()
        best.fit(X_train, y_train)
        fit_ms = (time.perf_counter() - start) * 1000
        pred = best.predict(X_test)
        rows.append({"Model": name, "CV": search.best_score_,
                     "Train": best.score(X_train, y_train),
                     "Test": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred),
                     "Recall": recall_score(y_test, pred),
                     "F1": f1_score(y_test, pred), "Fit ms": fit_ms})
        predictions[name] = ["Yes" if p else "No" for p in best.predict(CASES)]
        fitted[name] = best
        print(name, "best parameters:", search.best_params_)

    print(pd.DataFrame(rows).round(3).to_string(index=False))
    index = [f"{a}, {s:,}" for a, s in CASES]
    print(pd.DataFrame(predictions, index=index).T.to_string())
    plot(X, y, fitted)


def plot(X, y, fitted):
    fig, axes = plt.subplots(2, 3, figsize=(12, 7.5))
    A, S = np.meshgrid(np.linspace(17, 62, 200), np.linspace(0, 155000, 200))
    for ax, (name, model) in zip(axes.flat, fitted.items()):
        Z = model.predict(np.c_[A.ravel(), S.ravel()]).reshape(A.shape)
        ax.contourf(A, S, Z, levels=[-0.5, 0.5, 1.5],
                    colors=["tab:red", "tab:green"], alpha=0.25)
        ax.scatter(*X.T, c=np.where(y, "tab:green", "tab:red"), s=8)
        ax.scatter(*np.array(CASES[:4]).T, marker="*", s=140, c="black")
        ax.set(title=name, xlabel="Age", ylabel="Salary")
    plt.tight_layout()
    plt.savefig("decision_boundaries.png", dpi=110)


if __name__ == "__main__":
    main()
