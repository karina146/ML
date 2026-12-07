import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import PrecisionRecallDisplay, RocCurveDisplay
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC


iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

df_bin = df[df['target'].isin([1, 2])].copy()
X = df_bin[iris.feature_names]
y = (df_bin['target'] == 2).astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0)

models = {
    'LogisticRegression': LogisticRegression(random_state=0),
    'SVC': SVC(probability=True, random_state=0),
    'KNeighborsClassifier': KNeighborsClassifier(),}

summary = []

for name, clf in models.items():
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    y_prob = clf.predict_proba(X_test)[:, 1]

    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    acc = clf.score(X_test, y_test)

    summary.append({'Model': name, 
                    'Accuracy': acc, 
                    'Precision': prec, 
                    'Recall': rec, 
                    'F1': f1,})

    print(f'{name}')
    print(f'Accuracy:  {acc:.4f}')
    print(f'Precision: {prec:.4f}')
    print(f'Recall:    {rec:.4f}')
    print(f'F1:        {f1:.4f}\n')


    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0])
    axes[0].set_title(f'{name}: Confusion Matrix')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    PrecisionRecallDisplay.from_predictions(y_test, y_prob, ax=axes[1], name=name)
    axes[1].set_title(f'{name}: PR Curve')

    RocCurveDisplay.from_predictions(y_test, y_prob, ax=axes[2], name=name)
    axes[2].set_title(f'{name}: ROC Curve')

    plt.tight_layout()
    plt.show()

df_summary = pd.DataFrame(summary)
best_model = df_summary.sort_values(by=['F1', 'Accuracy'], ascending=False).iloc[0]
print('Сводка по моделям')
print(df_summary.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
print(f"\nНаилучшая модель по F1 / Accuracy: {best_model['Model']}")