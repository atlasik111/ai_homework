#Простая линейная регрессия
#Полиномиальная регрессия (для выявления нелинейных зависимостей)
#Регуляризация (Ridge), чтобы избежать переобучения

import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures
from ucimlrepo import fetch_ucirepo
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt


def data_definition():
    bike_sharing = fetch_ucirepo(id=275)
    print(bike_sharing.variables) #Выводит структуру датасета, то есть названия всех переменных (столбцов) в Bike Sharing Dataset (UCI #275).
    return bike_sharing.data.features, bike_sharing.data.targets

# функция splitter случайным образом делит исходные данные в пропорции 4:1,
# обеспечивая сбалансированное распределение между обучающей и тестовой выборками для последующего построения и проверки модели.
def splitter(X, y):
    np.random.seed(42)
    selection = np.random.permutation(len(X))
    size = int(len(X) * 0.2)
    test_selection = selection[:size]
    train_selection = selection[size:]
    x_train, x_test = X.iloc[train_selection], X.iloc[test_selection]
    y_train, y_test = y.iloc[train_selection], y.iloc[test_selection]

    return x_train, x_test, y_train, y_test


if __name__ == '__main__':
    # 1

    x, y = data_definition()
    x['dteday'] = pd.to_datetime(x['dteday'])
    #Преобразуем колонку dteday (дата) из строки в объект даты (datetime64[ns])
    x['days_since_epoch'] = (x['dteday'] - pd.Timestamp('2011-01-01')) // pd.Timedelta('1D')
    # Считаем количество дней с начала эпохи, т.е. с 1 января 2011 года.
    x = x.drop(columns=['dteday'])
    # Удаляем колонку dteday, потому что мы уже извлекли из неё нужную информацию в числовом виде (days_since_epoch)
    x_train, x_test, y_train, y_test = splitter(x, y) # Разделяем данные на обучающую и тестовую выборки
# x — признаки (температура, дата, влажность и т.д.)
# y — целевая переменная (cnt, количество аренд велосипедов

    # 2
    regressor = LinearRegression().fit(x_train, y_train)
    # Обучаем модель линейной регрессии - это алгоритм машинного обучения с учителем.
    # может предсказать тоько одно значение из бесконечно большого диапазона значений.
    # 3
    y_pred = regressor.predict(x_test)
    # Предсказание и оценка
    print(f"Mean squared error: {mean_squared_error(y_test, y_pred):.2f}")
    # Mean squared error (MSE) — средняя квадратичная ошибка (чем меньше, тем лучше)
    print(f"Coefficient of determination: {r2_score(y_test, y_pred):.2f}")
    # R² (коэффициент детерминации) — показывает, как хорошо модель объясняет разброс значений целевой переменной (близко к 1 — хорошо)

    # 4
    train_errors = []
    test_errors = []
    degrees = range(1, 5)
# Идёт перебор степеней полинома degree = 1, 2, 3, 4. нужен чтобы построить график - прямую.
# Полиномиальная регрессия — расширение линейной, где признаки преобразуются в полиномы (например, x², x³ и т.д.)
    for degree in degrees:
        print(f'poly {degree}')
        polynom = PolynomialFeatures(degree=degree)
        x_train_poly = polynom.fit_transform(x_train)
        x_test_poly = polynom.transform(x_test)

        model = LinearRegression()
        model.fit(x_train_poly, y_train)

        y_train_pred = model.predict(x_train_poly)
        y_test_pred = model.predict(x_test_poly)

        train_errors.append(mean_squared_error(y_train, y_train_pred))
        test_errors.append(mean_squared_error(y_test, y_test_pred))
        del polynom

    print('Polynomial Features graphics')
    # Построение графиков зависимости точности от степени полиномиальной функции
    plt.figure()
    # Строю график зависимости ошибки от степени полинома.
    # Ожидаем: на тренировке ошибка падает с ростом степени, но на тесте — может расти (переобучение).
    plt.plot(degrees, train_errors, label='Train error')
    plt.plot(degrees, test_errors, label='Test error')
    plt.xlabel('Degree of polynomial')
    plt.ylabel('Mean Squared Error')
    plt.title('Polynomial Regression')
    plt.legend()
    plt.show()

    del degrees, train_errors, test_errors


    # Построение модели с использованием регуляризации
    alphas = [0.01, 0.1, 1, 10, 100, 1000]

    train_errors = []
    test_errors = []

# Ridge-регрессия — разновидность линейной регрессии, где
# добавляется штраф (регуляризация) на слишком большие веса коэффициентов.
# Это помогает бороться с переобучением. alpha — параметр регуляризации. Чем больше alpha, тем сильнее штраф.
    for alpha in alphas:
        print(f'alpha = {alpha}')
        regular = Ridge(alpha=alpha)
        regular.fit(x_train, y_train)

        y_train_pred = regular.predict(x_train)
        y_test_pred = regular.predict(x_test)

        train_errors.append(mean_squared_error(y_train, y_train_pred))
        test_errors.append(mean_squared_error(y_test, y_test_pred))

    print('Graphics')
    # Построение графиков зависимости точности от параметра регуляризации
    plt.figure()
    plt.plot(np.log10(alphas), train_errors, label='Train error')
    plt.plot(np.log10(alphas), test_errors, label='Test error')
    plt.xlabel('log(alpha)')
    plt.ylabel('Mean Squared Error')
    plt.title('Regression')
    plt.legend()
    plt.show()

