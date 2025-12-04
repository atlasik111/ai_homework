# В этой работе мы учились использовать простые нейронные сети — перцептрон и многослойный перцептрон.
# Сначала данные разбили на обучающую, валидационную и тестовую части, потом стандартизировали признаки.
# Мы обучили обе модели, а затем через GridSearchCV подобрали оптимальные гиперпараметры.
# MLPClassifier обычно показал лучшую точность


import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import Perceptron
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
import warnings

# 1. Загрузка данных
df = pd.read_csv('spambase.csv')
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# 2. Деление на обучающую (60%), валидационную (20%) и тестовую (20%) выборки
X_train_val, X_test, y_train_val, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_val, y_train_val, test_size=0.25, random_state=42)  # 0.25 * 0.8 = 0.2

# 3. Масштабирование признаков
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# 4. Обучение и подбор гиперпараметров для Perceptron
warnings.filterwarnings("ignore")

print("Обучение Perceptron с параметрами по умолчанию...")
perceptron = Perceptron(random_state=42)
perceptron.fit(X_train_scaled, y_train)
acc_perc_default = accuracy_score(y_test, perceptron.predict(X_test_scaled))
print(f'Точность Perceptron по умолчанию: {acc_perc_default:.4f}')

# GridSearch для Perceptron
perceptron_params = {
    'penalty': ['l2', 'l1', 'elasticnet'],
    'alpha': [0.0001, 0.001, 0.01],
    'max_iter': [300, 500]
}
print("GridSearch для Perceptron...")
perceptron_grid = GridSearchCV(Perceptron(random_state=42), perceptron_params, cv=5, n_jobs=-1)
perceptron_grid.fit(X_train_scaled, y_train)
best_perc = perceptron_grid.best_estimator_
acc_perc_best = accuracy_score(y_test, best_perc.predict(X_test_scaled))
print(f'Лучшая точность Perceptron: {acc_perc_best:.4f}')
print("Лучшие параметры:", perceptron_grid.best_params_)

# 5. Обучение и подбор гиперпараметров для MLPClassifier
print("\nОбучение MLPClassifier с параметрами по умолчанию...")
mlp = MLPClassifier(random_state=42, max_iter=1000)
mlp.fit(X_train_scaled, y_train)
acc_mlp_default = accuracy_score(y_test, mlp.predict(X_test_scaled))
print(f'Точность MLPClassifier по умолчанию: {acc_mlp_default:.4f}')

mlp_params = {
    'activation': ['identity','logistic', 'tanh', 'relu'],
    'solver': ['sgd', 'adam', 'lbfgs'],
    'alpha': [0.0001, 0.001, 0.01],
    'hidden_layer_sizes': [(30,), (20,)],
    'max_iter': [2000, 3000]
}
print("GridSearch для MLPClassifier...")
mlp_grid = GridSearchCV(MLPClassifier(random_state=42), mlp_params, cv=3, n_jobs=-1)
mlp_grid.fit(X_train_scaled, y_train)
best_mlp = mlp_grid.best_estimator_
acc_mlp_best = accuracy_score(y_test, best_mlp.predict(X_test_scaled))
print(f'Лучшая точность MLPClassifier: {acc_mlp_best:.4f}')
print("Лучшие параметры:", mlp_grid.best_params_)
#print("Сходимость: ", best_mlp.n_iter_)

# 6. Построение графиков точности
plt.figure(figsize=(10, 5))
plt.plot(perceptron_grid.cv_results_['mean_test_score'], label='Perceptron')
plt.title('GridSearch: точность Perceptron')
plt.xlabel('Индекс параметров')
plt.ylabel('Точность')
plt.legend()
plt.grid(True)
plt.show()

plt.figure(figsize=(10, 5))
plt.plot(mlp_grid.cv_results_['mean_test_score'], label='MLPClassifier')
plt.title('GridSearch: точность MLPClassifier')
plt.xlabel('Индекс параметров')
plt.ylabel('Точность')
plt.legend()
plt.grid(True)
plt.show()