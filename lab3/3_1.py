import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import make_classification, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split


iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target


fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for target_val, target_name in enumerate(iris.target_names):
    subset = df[df['target'] == target_val]
    axes[0].scatter(
        subset['sepal length (cm)'],
        subset['sepal width (cm)'],
        label=target_name,
    )
    axes[1].scatter(
        subset['petal length (cm)'],
        subset['petal width (cm)'],
        label=target_name,
    )

axes[0].set_xlabel('sepal length (cm)')
axes[0].set_ylabel('sepal width (cm)')
axes[0].set_title('sepal length - sepal width')
axes[0].legend()

axes[1].set_xlabel('petal length (cm)')
axes[1].set_ylabel('petal width (cm)')
axes[1].set_title('petal length - petal width')
axes[1].legend()

plt.tight_layout()
plt.show()


df_plot = df.copy()
df_plot['species'] = df_plot['target'].map(dict(enumerate(iris.target_names)))
sns.pairplot(df_plot.drop(columns=['target']), hue='species')
plt.show()


df_1 = df[df['target'].isin([0, 1])].copy()
df_2 = df[df['target'].isin([1, 2])].copy()

datasets = {
    'Dataset 1 (setosa vs versicolor)': df_1,
    'Dataset 2 (versicolor vs virginica)': df_2,}

for name, data in datasets.items():
    X = data[iris.feature_names]
    y = data['target']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=0)

    clf = LogisticRegression(random_state=0)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    score = clf.score(X_test, y_test)

    print(f'{name}')
    print('Предсказания:', y_pred)
    print('Истинные метки:', y_test.values)
    print(f'Точность (score): {score:.4f}\n')


X_syn, y_syn = make_classification(
    n_samples=1000,
    n_features=2,
    n_redundant=0,
    n_informative=2,
    random_state=1,
    n_clusters_per_class=1,)

plt.figure(figsize=(7, 5))
plt.scatter(X_syn[:, 0], X_syn[:, 1], c=y_syn, cmap='coolwarm', alpha=0.7)
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title('Synthetic dataset')
plt.show()

X_syn_train, X_syn_test, y_syn_train, y_syn_test = train_test_split(
    X_syn, y_syn, test_size=0.2, random_state=0)

clf_syn = LogisticRegression(random_state=0)
clf_syn.fit(X_syn_train, y_syn_train)
y_syn_pred = clf_syn.predict(X_syn_test)
syn_score = clf_syn.score(X_syn_test, y_syn_test)

print('Synthetic dataset')
print('Предсказания:', y_syn_pred[:20])
print('Истинные метки:', y_syn_test[:20])
print(f'Точность: {syn_score:.4f}')
