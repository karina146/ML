from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, learning_curve, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


LOCAL_DATASET_PATH = None

def load_boston_dataset(local_path=None):
    if local_path is not None:
        path = Path(local_path)
        df_local = pd.read_csv(path)
        target_col = 'MEDV' if 'MEDV' in df_local.columns else df_local.columns[-1]
        X = df_local.drop(columns=[target_col])
        y = df_local[target_col]
        return X, y

    try:
        from sklearn.datasets import load_boston

        boston = load_boston()
        X = pd.DataFrame(boston.data, columns=boston.feature_names)
        y = pd.Series(boston.target, name='MEDV')
        return X, y
    except (ImportError, AttributeError):
        candidates = ['boston.csv', 
                      'Boston.csv', 
                      'boston_housing.csv', 
                      'housing.csv', 
                      'HousingData.csv', 
                      'BostonHousing.csv']
        for name in candidates:
            p = Path(name)
            if p.exists():
                df_local = pd.read_csv(p)
                target_col = 'MEDV' if 'MEDV' in df_local.columns else df_local.columns[-1]
                X = df_local.drop(columns=[target_col])
                y = df_local[target_col]
                return X, y

        
        boston = fetch_openml(name='boston', version=1, as_frame=True, parser='auto')
        X = boston.data.astype(float)
        y = boston.target.astype(float)
        return X, y


X, y = load_boston_dataset(LOCAL_DATASET_PATH)
feature_names = list(X.columns)


reg_models = {'LinearRegression': make_pipeline(StandardScaler(), LinearRegression()),
'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=10.0, random_state=42))}

cv = KFold(n_splits=5, shuffle=True, random_state=42)
train_sizes = np.linspace(0.1, 1.0, 10)


target_r2 = 0.80
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

lc_data = {}
for ax, (name, model) in zip(axes, reg_models.items()):
    sizes, train_scores, val_scores = learning_curve(model, X, y, cv=cv, 
                                                     scoring='r2',
                                                     train_sizes=train_sizes, 
                                                     n_jobs=-1)
    lc_data[name] = (sizes, train_scores, val_scores)

    train_mean = train_scores.mean(axis=1)
    train_std = train_scores.std(axis=1)
    val_mean = val_scores.mean(axis=1)
    val_std = val_scores.std(axis=1)

    ax.plot(sizes, train_mean, 'o-', color='tab:blue', label='Train R2')
    ax.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.15, color='tab:blue')

    ax.plot(sizes, val_mean, 's-', color='tab:orange', label='Validation R2')
    ax.fill_between(sizes, val_mean - val_std, val_mean + val_std, alpha=0.15, color='tab:orange')

    ax.axhline(target_r2, color='tab:green', linestyle='--', linewidth=1.5, label=f'Target R2 = {target_r2:.2f}')
    ax.set_title(f'Learning Curve: {name}')
    ax.set_xlabel('Training set size')
    ax.set_ylabel('R2 score')
    ax.set_ylim(-0.2, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='best')

plt.tight_layout()
plt.show()


sizes_err, train_neg_mse, val_neg_mse = learning_curve(reg_models['LinearRegression'], X, y, cv=cv,
                                                       scoring='neg_mean_squared_error',
                                                       train_sizes=train_sizes, n_jobs=-1)
train_rmse = np.sqrt(-train_neg_mse).mean(axis=1)
val_rmse = np.sqrt(-val_neg_mse).mean(axis=1)

plt.figure(figsize=(8, 5))
plt.plot(sizes_err, train_rmse, 'o-', color='tab:blue', label='Train RMSE')
plt.plot(sizes_err, val_rmse, 's-', color='tab:red', label='Validation RMSE')
plt.title('Learning Curve (Error / RMSE): LinearRegression')
plt.xlabel('Training set size')
plt.ylabel('RMSE (тыс. $)')
plt.grid(True, alpha=0.3)
plt.legend(loc='best')
plt.tight_layout()
plt.show()

print('Итоговые значения кривых обучения')
for name, (sizes, tr_s, va_s) in lc_data.items():
    print(f'{name}: Train R2 = {tr_s[-1].mean():.4f}, Val R2 = {va_s[-1].mean():.4f}')
print(f'LinearRegression: Train RMSE = {train_rmse[-1]:.4f}, Val RMSE = {val_rmse[-1]:.4f}\n')


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

models_p2 = {
    'LinearRegression': LinearRegression(),
    'Ridge': Ridge(alpha=1.0, random_state=42),
    'Lasso': Lasso(alpha=0.1, max_iter=10000, random_state=42)}

metrics_rows = []
coef_dict = {}

for name, estimator in models_p2.items():
    estimator.fit(X_train_scaled, y_train)
    y_pred = estimator.predict(X_test_scaled)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    metrics_rows.append({'Model': name, 'RMSE': rmse, 'MAE': mae, 'R2': r2})
    coef_dict[name] = estimator.coef_

df_metrics = pd.DataFrame(metrics_rows)
df_coefs = pd.DataFrame(coef_dict, index=feature_names)

print('Сравнение моделей по метрикам')
print(df_metrics.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

print('\nТаблица весовых коэффициентов')
print(df_coefs.to_string(float_format=lambda x: f'{x:.4f}'))


elastic = ElasticNet(alpha=0.1, l1_ratio=0.5, max_iter=10000, random_state=42)
elastic.fit(X_train_scaled, y_train)
y_pred_en = elastic.predict(X_test_scaled)

rmse_en = np.sqrt(mean_squared_error(y_test, y_pred_en))
mae_en = mean_absolute_error(y_test, y_pred_en)
r2_en = r2_score(y_test, y_pred_en)

df_metrics_all = pd.concat([df_metrics, pd.DataFrame([{'Model': 'ElasticNet',
                                                       'RMSE': rmse_en,
                                                       'MAE': mae_en,
                                                       'R2': r2_en}])], 
                                                       ignore_index=True)
df_coefs['ElasticNet'] = elastic.coef_

print('\nСравнение с ElasticNet')
print(df_metrics_all.to_string(index=False, float_format=lambda x: f'{x:.4f}'))

print('\nКоэффициенты с учётом ElasticNet')
print(df_coefs.to_string(float_format=lambda x: f'{x:.4f}'))
