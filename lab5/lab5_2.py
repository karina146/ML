import time
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier


df = pd.read_csv('diabetes.csv')

target_col = 'Outcome' if 'Outcome' in df.columns else df.columns[-1]
X = df.drop(columns=[target_col])
y = df[target_col]
n_features = X.shape[1]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)


depths = list(range(1, 16))
f1_by_depth = []

for d in depths:
    rf = RandomForestClassifier(n_estimators=100, max_depth=d, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    f1_by_depth.append(f1_score(y_test, pred, zero_division=0))

best_rf_depth = depths[int(np.argmax(f1_by_depth))]
print(f'RF: лучшая глубина max_depth = {best_rf_depth} (F1 = {max(f1_by_depth):.4f})')

plt.figure(figsize=(8, 5))
plt.plot(depths, f1_by_depth, marker='o')
plt.axvline(best_rf_depth, color='tab:red', linestyle='--', label=f'Best max_depth = {best_rf_depth}')
plt.title('Random Forest: F1-score в зависимости от max_depth')
plt.xlabel('max_depth')
plt.ylabel('F1-score')
plt.xticks(depths)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


max_features_list = list(range(1, n_features + 1))
f1_by_mf = []

for mf in max_features_list:
    rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=best_rf_depth,
        max_features=mf,
        random_state=42,
        n_jobs=-1)
    rf.fit(X_train, y_train)
    pred = rf.predict(X_test)
    f1_by_mf.append(f1_score(y_test, pred, zero_division=0))

best_rf_mf = max_features_list[int(np.argmax(f1_by_mf))]
print(f'RF: лучшее число признаков max_features = {best_rf_mf} (F1 = {max(f1_by_mf):.4f})')

plt.figure(figsize=(8, 5))
plt.plot(max_features_list, f1_by_mf, marker='s', color='tab:green')
plt.axvline(best_rf_mf, color='tab:red', linestyle='--', label=f'Best max_features = {best_rf_mf}')
plt.title(f'Random Forest: F1-score в зависимости от max_features (max_depth={best_rf_depth})')
plt.xlabel('max_features')
plt.ylabel('F1-score')
plt.xticks(max_features_list)
plt.grid(True, alpha=0.3)
plt.legend()
plt.tight_layout()
plt.show()


n_estimators_list = [5, 10, 25, 50, 100, 150, 200, 300]
f1_by_est = []
fit_times_rf = []

for n_est in n_estimators_list:
    rf = RandomForestClassifier(
        n_estimators=n_est,
        max_depth=best_rf_depth,
        max_features=best_rf_mf,
        random_state=42,
        n_jobs=-1)
    t0 = time.perf_counter()
    rf.fit(X_train, y_train)
    fit_times_rf.append(time.perf_counter() - t0)
    pred = rf.predict(X_test)
    f1_by_est.append(f1_score(y_test, pred, zero_division=0))

best_rf_est = n_estimators_list[int(np.argmax(f1_by_est))]
print(f'RF: лучшее число деревьев n_estimators = {best_rf_est} (F1 = {max(f1_by_est):.4f})\n')

fig, ax1 = plt.subplots(figsize=(9, 5))
line1 = ax1.plot(n_estimators_list, f1_by_est, marker='o', color='tab:blue', label='F1-score')
ax1.set_xlabel('n_estimators')
ax1.set_ylabel('F1-score', color='tab:blue')
ax1.tick_params(axis='y', labelcolor='tab:blue')
ax1.grid(True, alpha=0.3)

ax2 = ax1.twinx()
line2 = ax2.plot(
    n_estimators_list, fit_times_rf, marker='^', linestyle='--', color='tab:orange', label='Fit time (s)')
ax2.set_ylabel('Время обучения, сек', color='tab:orange')
ax2.tick_params(axis='y', labelcolor='tab:orange')

lines = line1 + line2
labels = [l.get_label() for l in lines]
ax1.legend(lines, labels, loc='best')
plt.title('Random Forest: F1-score и время обучения от n_estimators')
plt.tight_layout()
plt.show()


rf_best = RandomForestClassifier(
    n_estimators=best_rf_est,
    max_depth=best_rf_depth,
    max_features=best_rf_mf,
    random_state=42,
    n_jobs=-1)
t0 = time.perf_counter()
rf_best.fit(X_train, y_train)
rf_best_time = time.perf_counter() - t0
y_pred_rf = rf_best.predict(X_test)


xgb_best = XGBClassifier(
    n_estimators=100,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.1,
    reg_lambda=1.0,
    eval_metric='logloss',
    random_state=42)
t0 = time.perf_counter()
xgb_best.fit(X_train, y_train)
xgb_best_time = time.perf_counter() - t0
y_pred_xgb = xgb_best.predict(X_test)


def summary_row(name, y_true, y_pred, fit_time):
    return {
        'Model': name,
        'Accuracy': accuracy_score(y_true, y_pred),
        'Precision': precision_score(y_true, y_pred, zero_division=0),
        'Recall': recall_score(y_true, y_pred, zero_division=0),
        'F1': f1_score(y_true, y_pred, zero_division=0),
        'Fit_time_s': fit_time}


df_compare = pd.DataFrame([
    summary_row(f'RandomForest (depth={best_rf_depth}, mf={best_rf_mf}, n={best_rf_est})',
        y_test, y_pred_rf, rf_best_time),
    summary_row('XGBoost (n=100, depth=3, lr=0.05, sub=0.8)',
        y_test, y_pred_xgb, xgb_best_time)])

print('Сравнение Random Forest и XGBoost')
print(df_compare.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
