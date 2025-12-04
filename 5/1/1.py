# 🧠 Лабораторная №5 — Кластеризация данных (K-Means, DBSCAN, Agglomerative)
#пятой работе изучали кластеризацию.
#Мы масштабировали данные и применяли три алгоритма: K-Means, DBSCAN и Agglomerative Clustering.
#Подбирали параметры, оценивали по silhouette и Calinski–Harabasz индексам.
#DBSCAN позволял находить кластеры по плотности, а K-Means и Agglomerative — по количеству кластеров.
#Сравнили результаты и визуализировали их.


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 📊 Импортируем нужные модули из sklearn
from sklearn.impute import SimpleImputer                     # чтобы заполнять пропущенные значения
from sklearn.preprocessing import StandardScaler            # чтобы нормализовать данные (масштаб)
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering  # 3 метода кластеризации
from sklearn.decomposition import PCA                        # для уменьшения размерности (визуализация)
from sklearn.metrics import silhouette_score, calinski_harabasz_score  # метрики качества кластеров

# 1️⃣ === ЗАГРУЗКА И ПРЕДОБРАБОТКА ДАННЫХ ===

# Загружаем CSV-файл с данными
# ❗️У тебя должен быть файл wiki4HE.csv в той же папке
X = pd.read_csv("wiki4HE.csv", delimiter=";", header=None)

# Преобразуем ВСЕ значения в числа (если вдруг есть текст)
# errors='coerce' превращает нечисловые значения в NaN (пустоты)
X = X.apply(pd.to_numeric, errors='coerce')

# Удаляем все строки, где были пропуски
X_cleaned = X.dropna()

# Масштабируем данные: приводим каждый признак к среднему 0 и отклонению 1
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cleaned)

# Берём СЛУЧАЙНУЮ половину данных (чтобы не нагружать алгоритмы)
sample_data = X.sample(frac=0.5, random_state=42)

# Если остались пропуски — заполняем их средним значением по столбцу
imputer = SimpleImputer(strategy='mean')
X_sample_imputed = imputer.fit_transform(sample_data)

# Снова масштабируем уже очищенные данные
X_sample_scaled = scaler.transform(X_sample_imputed)

# 2️⃣ === ОБУЧЕНИЕ ТРЁХ АЛГОРИТМОВ КЛАСТЕРИЗАЦИИ ===

# 📌 K-Means — самый классический алгоритм кластеризации
# n_clusters=3 означает "разбить на 3 группы"
kmeans = KMeans(n_clusters=3, random_state=42)
kmeans_labels = kmeans.fit_predict(X_sample_scaled)

# 📌 DBSCAN — кластеризация по плотности
# eps — радиус, min_samples — минимальное количество точек в радиусе
dbscan = DBSCAN(eps=7, min_samples=10)
dbscan_labels = dbscan.fit_predict(X_sample_scaled)

# 📌 Agglomerative Clustering — иерархическая кластеризация (объединяет постепенно)
agglo = AgglomerativeClustering(n_clusters=3, linkage="ward")
agglo_labels = agglo.fit_predict(X_sample_scaled)

# 3️⃣ === ВИЗУАЛИЗАЦИЯ РЕЗУЛЬТАТОВ (PCA до 2 компонент) ===

# PCA — метод, который "сжимает" данные в 2D для красивой картинки
pca_vis = PCA(n_components=2)
X_pca_vis = pca_vis.fit_transform(X_sample_scaled)

plt.figure(figsize=(18, 6))  # три графика рядом

# --- График для K-Means ---
plt.subplot(1, 3, 1)
plt.scatter(X_pca_vis[:, 0], X_pca_vis[:, 1], c=kmeans_labels, cmap="viridis", marker="o")
plt.title("K-means Clustering")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")

# --- График для DBSCAN ---
plt.subplot(1, 3, 2)
plt.scatter(X_pca_vis[:, 0], X_pca_vis[:, 1], c=dbscan_labels, cmap="viridis", marker="o")
plt.title("DBSCAN Clustering")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")

# --- График для Agglomerative ---
plt.subplot(1, 3, 3)
plt.scatter(X_pca_vis[:, 0], X_pca_vis[:, 1], c=agglo_labels, cmap="viridis", marker="o")
plt.title("Agglomerative Clustering")
plt.xlabel("PCA Component 1")
plt.ylabel("PCA Component 2")

plt.tight_layout()
plt.show()

# 4️⃣ === ФУНКЦИЯ ОЦЕНКИ КЛАСТЕРИЗАЦИИ ===

def evaluate_clustering(X, labels):
    """
    Возвращает две метрики качества кластеров:
    - silhouette_score: от -1 до 1, чем ближе к 1 — тем лучше разделены кластеры
    - calinski_harabasz_score: чем больше — тем лучше
    """
    # Если получилось хотя бы 2 кластера — считаем метрики
    if len(np.unique(labels)) > 1:
        silhouette = silhouette_score(X, labels)
        calinski = calinski_harabasz_score(X, labels)
        return silhouette, calinski
    else:
        # Если алгоритм не нашёл кластеры, возвращаем None
        return None, None

# 5️⃣ === ПОДБОР ПАРАМЕТРОВ K-MEANS ===

kmeans_results = []
# Перебираем количество кластеров от 2 до 5
for n_clusters in range(2, 6):
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans_labels = kmeans.fit_predict(X_sample_scaled)
    silhouette, calinski = evaluate_clustering(X_sample_scaled, kmeans_labels)
    kmeans_results.append((n_clusters, silhouette, calinski))

# 6️⃣ === ПОДБОР ПАРАМЕТРОВ DBSCAN ===

dbscan_results = []
# Перебираем eps от 6 до 9, 5 шагов
for eps in np.linspace(6, 9, 5):
    dbscan = DBSCAN(eps=eps, min_samples=10)
    dbscan_labels = dbscan.fit_predict(X_sample_scaled)
    silhouette, calinski = evaluate_clustering(X_sample_scaled, dbscan_labels)
    dbscan_results.append((eps, silhouette, calinski))

# 7️⃣ === ПОДБОР ПАРАМЕТРОВ AGGLOMERATIVE ===

agglo_results = []
# Пробуем количество кластеров от 2 до 5
for n_clusters in range(2, 6):
    agglo = AgglomerativeClustering(n_clusters=n_clusters, linkage='ward')
    agglo_labels = agglo.fit_predict(X_sample_scaled)
    silhouette, calinski = evaluate_clustering(X_sample_scaled, agglo_labels)
    agglo_results.append((n_clusters, silhouette, calinski))

# 8️⃣ === ФУНКЦИЯ ДЛЯ ПОИСКА ЛУЧШЕГО РЕЗУЛЬТАТА ===

def best_result(results, metric_index):
    """
    Возвращает элемент списка results с максимальным значением выбранной метрики.
    metric_index = 1 → silhouette
    metric_index = 2 → calinski
    """
    return max(results, key=lambda x: x[metric_index])

# 9️⃣ === ВЫВОД ЛУЧШИХ РЕЗУЛЬТАТОВ ===

best_kmeans = best_result(kmeans_results, 1)
print("\n🔸 Лучший результат для KMeans:")
print(f"Кластеры: {best_kmeans[0]}, Silhouette: {best_kmeans[1]:.4f}, Calinski-Harabasz: {best_kmeans[2]:.4f}")

best_dbscan = best_result(dbscan_results, 1)
print("\n🔸 Лучший результат для DBSCAN:")
print(f"eps: {best_dbscan[0]:.2f}, Silhouette: {best_dbscan[1]}, Calinski-Harabasz: {best_dbscan[2]}")

best_agglo = best_result(agglo_results, 1)
print("\n🔸 Лучший результат для Agglomerative Clustering:")
print(f"Кластеры: {best_agglo[0]}, Silhouette: {best_agglo[1]:.4f}, Calinski-Harabasz: {best_agglo[2]:.4f}")
