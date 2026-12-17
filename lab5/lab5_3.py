import time
import numpy as np
import pandas as pd
from hyperopt import STATUS_OK, Trials, fmin, hp, tpe
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from xgboost import XGBClassifier


df = pd.read_csv('diabetes.csv')

target_col = 'Outcome' if 'Outcome' in df.columns else df.columns[-1]
X = df.drop(columns=[target_col])
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)


def eval_model(name, model, opt_time):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return {
        'Method': name,
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred, zero_division=0),
        'Recall': recall_score(y_test, y_pred, zero_division=0),
        'F1': f1_score(y_test, y_pred, zero_division=0),
        'Opt_Time_s': opt_time}


param_distributions = {
    'n_estimators': [50, 100, 150, 200, 300],
    'max_depth': [2, 3, 4, 5, 6, 8],
    'learning_rate': [0.01, 0.03, 0.05, 0.1, 0.2],
    'subsample': [0.6, 0.7, 0.8, 0.9, 1.0],
    'colsample_bytree': [0.6, 0.7, 0.8, 0.9, 1.0],
    'reg_alpha': [0.0, 0.01, 0.1, 1.0, 10.0],
    'reg_lambda': [0.1, 1.0, 5.0, 10.0, 50.0]}

base_xgb = XGBClassifier(
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1)

random_search = RandomizedSearchCV(
    estimator=base_xgb,
    param_distributions=param_distributions,
    n_iter=40,
    scoring='f1',
    cv=cv,
    random_state=42,
    n_jobs=-1)

t0 = time.perf_counter()
random_search.fit(X_train, y_train)
rs_time = time.perf_counter() - t0

best_rs_model = random_search.best_estimator_
print('Random Search')
print(f'Время оптимизации: {rs_time:.4f} сек')
print(f'Лучший CV F1:      {random_search.best_score_:.4f}')
print('Лучшие параметры:', random_search.best_params_, '\n')


space = {
    'n_estimators': hp.choice('n_estimators', [50, 100, 150, 200, 300]),
    'max_depth': hp.choice('max_depth', [2, 3, 4, 5, 6, 8]),
    'learning_rate': hp.loguniform('learning_rate', np.log(0.01), np.log(0.3)),
    'subsample': hp.uniform('subsample', 0.6, 1.0),
    'colsample_bytree': hp.uniform('colsample_bytree', 0.6, 1.0),
    'reg_alpha': hp.loguniform('reg_alpha', np.log(1e-3), np.log(10.0)),
    'reg_lambda': hp.loguniform('reg_lambda', np.log(1e-2), np.log(50.0))}

n_estimators_choices = [50, 100, 150, 200, 300]
max_depth_choices = [2, 3, 4, 5, 6, 8]


def objective(params):
    clf = XGBClassifier(
        n_estimators=int(params['n_estimators']),
        max_depth=int(params['max_depth']),
        learning_rate=float(params['learning_rate']),
        subsample=float(params['subsample']),
        colsample_bytree=float(params['colsample_bytree']),
        reg_alpha=float(params['reg_alpha']),
        reg_lambda=float(params['reg_lambda']),
        eval_metric='logloss',
        random_state=42,
        n_jobs=-1)
    scores = []
    for train_idx, val_idx in cv.split(X_train, y_train):
        clf.fit(X_train.iloc[train_idx], y_train.iloc[train_idx])
        preds = clf.predict(X_train.iloc[val_idx])
        scores.append(f1_score(y_train.iloc[val_idx], preds, zero_division=0))
    mean_f1 = float(np.mean(scores))
    return {'loss': -mean_f1, 'status': STATUS_OK}


trials = Trials()
rng = np.random.default_rng(42)

t0 = time.perf_counter()
best_raw = fmin(
    fn=objective,
    space=space,
    algo=tpe.suggest,
    max_evals=40,
    trials=trials,
    rstate=rng)
tpe_time = time.perf_counter() - t0

best_tpe_params = {
    'n_estimators': n_estimators_choices[best_raw['n_estimators']],
    'max_depth': max_depth_choices[best_raw['max_depth']],
    'learning_rate': float(best_raw['learning_rate']),
    'subsample': float(best_raw['subsample']),
    'colsample_bytree': float(best_raw['colsample_bytree']),
    'reg_alpha': float(best_raw['reg_alpha']),
    'reg_lambda': float(best_raw['reg_lambda'])}

best_tpe_model = XGBClassifier(
    **best_tpe_params,
    eval_metric='logloss',
    random_state=42,
    n_jobs=-1)

print('Hyperopt (TPE)')
print(f'Время оптимизации: {tpe_time:.4f} сек')
print(f'Лучший CV F1:      {-min(trials.losses()):.4f}')
print('Лучшие параметры:', best_tpe_params, '\n')


df_results = pd.DataFrame([
    eval_model('Random Search', best_rs_model, rs_time),
    eval_model('Hyperopt (TPE)', best_tpe_model, tpe_time)])

print('Сравнение на тесте')
print(df_results.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
