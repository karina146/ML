from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree


df = pd.read_csv('diabetes.csv')

target_col = 'Outcome' if 'Outcome' in df.columns else df.columns[-1]
X = df.drop(columns=[target_col])
y = df[target_col]
feature_names = list(X.columns)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

log_reg = LogisticRegression(max_iter=1000, random_state=42)
log_reg.fit(X_train_scaled, y_train)
y_pred_lr = log_reg.predict(X_test_scaled)

dt_default = DecisionTreeClassifier(random_state=42)
dt_default.fit(X_train, y_train)
y_pred_dt = dt_default.predict(X_test)


def print_metrics(title, y_true, y_pred):
    print(f'=== {title} ===')
    print(f'Accuracy:  {accuracy_score(y_true, y_pred):.4f}')
    print(f'Precision: {precision_score(y_true, y_pred, zero_division=0):.4f}')
    print(f'Recall:    {recall_score(y_true, y_pred, zero_division=0):.4f}')
    print(f'F1:        {f1_score(y_true, y_pred, zero_division=0):.4f}\n')


print_metrics('LogisticRegression (default)', y_test, y_pred_lr)
print_metrics('DecisionTreeClassifier (default)', y_test, y_pred_dt)


depths = list(range(1, 16))
f1_scores = []

for d in depths:
    clf = DecisionTreeClassifier(max_depth=d, random_state=42)
    clf.fit(X_train, y_train)
    pred = clf.predict(X_test)
    f1_scores.append(f1_score(y_test, pred, zero_division=0))

best_depth = depths[int(np.argmax(f1_scores))]
best_f1 = max(f1_scores)
print(f'Оптимальная глубина (max_depth): {best_depth} (F1 = {best_f1:.4f})\n')

plt.figure(figsize=(8, 5))
plt.plot(depths, f1_scores, marker='o')
plt.axvline(best_depth, color='tab:red', linestyle='--', label=f'Best depth = {best_depth}')
plt.title('F1-score в зависимости от max_depth')
plt.xlabel('max_depth')
plt.ylabel('F1-score')
plt.xticks(depths)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


best_tree = DecisionTreeClassifier(max_depth=best_depth, random_state=42)
best_tree.fit(X_train, y_train)
y_prob_best = best_tree.predict_proba(X_test)[:, 1]


plt.figure(figsize=(18, 8))
plot_tree(
    best_tree,
    feature_names=feature_names,
    class_names=['No Diabetes (0)', 'Diabetes (1)'],
    filled=True,
    rounded=True,
    fontsize=9)
plt.title(f'Decision Tree (max_depth={best_depth})')
plt.tight_layout()
plt.show()


importances = pd.Series(best_tree.feature_importances_, index=feature_names).sort_values(
    ascending=True)
plt.figure(figsize=(8, 5))
importances.plot(kind='barh')
plt.title(f'Feature Importances (max_depth={best_depth})')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()


fig, axes = plt.subplots(1, 2, figsize=(12, 5))
PrecisionRecallDisplay.from_predictions(
    y_test, y_prob_best, ax=axes[0], name=f'Tree (depth={best_depth})')
axes[0].set_title('PR Curve')

RocCurveDisplay.from_predictions(
    y_test, y_prob_best, ax=axes[1], name=f'Tree (depth={best_depth})')
axes[1].set_title('ROC Curve')
plt.tight_layout()
plt.show()


max_features_options = list(range(1, len(feature_names) + 1))
f1_by_mf = []

for mf in max_features_options:
    clf_mf = DecisionTreeClassifier(max_depth=best_depth, max_features=mf, random_state=42)
    clf_mf.fit(X_train, y_train)
    pred_mf = clf_mf.predict(X_test)
    f1_by_mf.append(f1_score(y_test, pred_mf, zero_division=0))

plt.figure(figsize=(8, 5))
plt.plot(max_features_options, f1_by_mf, marker='s', color='tab:green')
plt.title(f'F1-score в зависимости от max_features (max_depth={best_depth})')
plt.xlabel('max_features')
plt.ylabel('F1-score')
plt.xticks(max_features_options)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()
