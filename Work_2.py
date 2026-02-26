import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn import datasets
from sklearn.preprocessing import scale, StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, adjusted_mutual_info_score
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
import time

def find_optimal_k(X_digits, y_digits, init_parameter):
    a = 0
    final_value = 0 
    inertia_values = []
    silhouette_scores = []
    K_range = range(2, 21)
    elapsed_times = []
    
    # Словари хранения всех метрик для k
    all_ari = {}
    all_ami = {}
    all_labels = {}
    all_models = {}

    for k in K_range:
        start_time = time.time()
        kmeans = KMeans(init=init_parameter, n_clusters=k, n_init=10, random_state=42)
        kmeans.fit(X_digits)
        end_time = time.time()
        elapsed_time = end_time - start_time
        elapsed_times.append(elapsed_time) 

        # Локоть
        inertia_values.append(kmeans.inertia_)
        
        # Силуэт
        silhouette_avg = silhouette_score(X_digits, kmeans.labels_)
        silhouette_scores.append(silhouette_avg)
        
        ari_plusplus = adjusted_rand_score(y_digits, kmeans.labels_)
        ami_plusplus = adjusted_mutual_info_score(y_digits, kmeans.labels_)
        
        # Сохраняем все метрики
        all_ari[k] = ari_plusplus
        all_ami[k] = ami_plusplus
        all_labels[k] = kmeans.labels_.copy()
        all_models[k] = kmeans
        
        if ari_plusplus > a:
            a = ari_plusplus
            final_value = k 
    
    return final_value, inertia_values, silhouette_scores, K_range, elapsed_times, all_ari, all_ami, all_labels, all_models

# Загрузка и обработка данных glass
header = [
    'Id number', 
    'refractive index', 
    'Sodium', 
    'Magnesium', 
    'Aluminum', 
    'Silicon', 
    'Potassium', 
    'Calcium', 
    'Barium', 
    'Iron', 
    'Type of glass'
]

df = pd.read_csv(r"B:\Учёба\2 курс\4 Семестр\Введение в ИИ\Лабораторная 1\glass_dataset_with_header.csv")

# Задание 1
digits = datasets.load_digits()
X_digits = scale(digits.data)  # Масштабирование данных
y_digits = digits.target  # Истинные метки классов

# Задание 2 
print(f"Размерность данных digits: {digits.data.shape}")
print(f"Количество объектов: {digits.data.shape[0]}")
print(f"Количество признаков: {digits.data.shape[1]}")
print(f"Количество уникальных классов: {len(np.unique(y_digits))}")

# Задание 3, 4, 5
n_clusters = len(np.unique(y_digits))

best_k, inertia, silhouette, k_range, elapsed_times, all_ari, all_ami, all_labels, all_models = find_optimal_k(X_digits, y_digits, 'k-means++')

ari_best = all_ari[best_k]
ami_best = all_ami[best_k]

print(f"Для init='k-means++':")
print(f"Лучшее k по ARI: {best_k}")
print(f"ARI для лучшего k: {ari_best:.4f}")
print(f"AMI для лучшего k: {ami_best:.4f}")
print(f"Среднее время выполнения: {np.mean(elapsed_times):.4f} сек\n")

# Визуализация для 'k-means++'
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# График метода локтя
ax1.plot(k_range, inertia, 'bo-', label='Инерция')
ax1.set_xlabel('Количество кластеров (k)')
ax1.set_ylabel('Инерция (Inertia)')
ax1.set_title('Метод локтя (init="k-means++")')
ax1.axvline(x=best_k, color='r', linestyle='--', label=f'Лучшее k={best_k}')
ax1.legend()
ax1.grid(True)

# График метода силуэта
ax2.plot(k_range, silhouette, 'go-', label='Силуэт')
ax2.set_xlabel('Количество кластеров (k)')
ax2.set_ylabel('Средний коэффициент силуэта')
ax2.set_title('Метод силуэта (init="k-means++")')
ax2.axvline(x=best_k, color='r', linestyle='--', label=f'Лучшее k={best_k}')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

# Задание 6 - для 'random'
best_k_random, inertia_random, silhouette_random, k_range_random, elapsed_times_random, all_ari_random, all_ami_random, all_labels_random, all_models_random = find_optimal_k(X_digits, y_digits, 'random')

# Получаем метрики для лучшего k
ari_random_best = all_ari_random[best_k_random]
ami_random_best = all_ami_random[best_k_random]
    
print(f"Метрики для KMeans с init='random' (лучшее k={best_k_random}):")
print(f"Adjusted Rand Index (ARI): {ari_random_best:.4f}")
print(f"Adjusted Mutual Info (AMI): {ami_random_best:.4f}")
print(f"Среднее время выполнения: {np.mean(elapsed_times_random):.4f} сек\n")

# Визуализация для init='random'
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

ax1.plot(k_range_random, inertia_random, 'bo-', label='Инерция')
ax1.set_xlabel('Количество кластеров (k)')
ax1.set_ylabel('Инерция (Inertia)')
ax1.set_title('Метод локтя (init="random")')
ax1.axvline(x=best_k_random, color='r', linestyle='--', label=f'k={best_k_random}')
ax1.legend()
ax1.grid(True)

ax2.plot(k_range_random, silhouette_random, 'go-', label='Силуэт')
ax2.set_xlabel('Количество кластеров (k)')
ax2.set_ylabel('Средний коэффициент силуэта')
ax2.set_title('Метод силуэта (init="random")')
ax2.axvline(x=best_k_random, color='r', linestyle='--', label=f'k={best_k_random}')
ax2.legend()
ax2.grid(True)

plt.tight_layout()
plt.show()

#Задание 7
pca = PCA(n_components=n_clusters)
X_pca = pca.fit_transform(X_digits) 
print(f"Размерность данных после PCA: {X_pca.shape}")

#Задание 8
start_time = time.time()
model_pca = KMeans(init=pca.components_, n_clusters=n_clusters, n_init=10, random_state=42)
clusters_pca = model_pca.fit_predict(X_digits) 
end_time = time.time()
elapsed_time_pca = end_time - start_time

ari_pca = adjusted_rand_score(y_digits, clusters_pca)
ami_pca = adjusted_mutual_info_score(y_digits, clusters_pca)

print(f"Adjusted Rand Index (ARI): {ari_pca:.4f}")
print(f"Adjusted Mutual Info (AMI): {ami_pca:.4f}")
print(f"Время работы: {elapsed_time_pca:.4f} секунд\n")

#Задание 9
print("_________________Сравнение_________________")
comparison_df = pd.DataFrame({
    'Метод инициализации': ['k-means++', 'random', 'PCA components'],
    'Время (сек)': [np.mean(elapsed_times), np.mean(elapsed_times_random), elapsed_time_pca],
    'ARI': [ari_best, ari_random_best, ari_pca],
    'AMI': [ami_best, ami_random_best, ami_pca]
})

print(comparison_df.to_string(index=False))

#Задание 10
pca_2d = PCA(n_components=2)
X_2d = pca_2d.fit_transform(X_digits)

kmeans_2d = KMeans(init='k-means++', n_clusters=n_clusters, n_init=10, random_state=42)
clusters_2d = kmeans_2d.fit_predict(X_2d)

# Сетку для границ кластеров
x_min, x_max = X_2d[:, 0].min() - 1, X_2d[:, 0].max() + 1
y_min, y_max = X_2d[:, 1].min() - 1, X_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1),
                     np.arange(y_min, y_max, 0.1))

# Кластер для каждой точки сетки
Z = kmeans_2d.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

plt.figure(figsize=(12, 8)) 
plt.contourf(xx, yy, Z, alpha=0.3, cmap='tab20')
scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=clusters_2d, cmap='tab20', edgecolor='k', s=50, alpha=0.7)

centers_2d = kmeans_2d.cluster_centers_
plt.scatter(centers_2d[:, 0], centers_2d[:, 1], c='red', marker='.', s=200, label='Центры кластеров', edgecolor='black')
plt.xlabel('Первая главная компонента (PC1)')
plt.ylabel('Вторая главная компонента (PC2)')
plt.title('Кластеризация данных digits методом K-Means++\nс визуализацией через PCA (2D)')
plt.legend()
plt.colorbar(scatter, label='Номер кластера')
plt.tight_layout()
plt.show()

#Задача 11
df.to_csv('glass_dataset_with_header.csv', index=False)

X_glass = df.drop(['Id number', 'Type of glass'], axis=1)
y_glass = df['Type of glass']

scaler = StandardScaler()
X_glass_scaled = scaler.fit_transform(X_glass)

pca_glass = PCA(n_components=2)
X_glass_pca = pca_glass.fit_transform(X_glass_scaled)

#Информация о компонентах
print(" ")
print(f"Объясненная дисперсия каждой компоненты: {pca_glass.explained_variance_ratio_}")
print(f"Собственные значения компонент: {pca_glass.explained_variance_}")
print(f"Суммарная объясненная дисперсия: {sum(pca_glass.explained_variance_ratio_):.2%}")

# Создание сетки
x_min, x_max = X_glass_pca[:, 0].min() - 1, X_glass_pca[:, 0].max() + 1
y_min, y_max = X_glass_pca[:, 1].min() - 1, X_glass_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))

plt.figure(figsize=(12, 8))

# Обучение KMeans на PCA 
kmeans_viz = KMeans(n_clusters=len(np.unique(y_glass)), init='k-means++', n_init=10, random_state=42)
kmeans_viz.fit(X_glass_pca)

# Предсказание для каждой точки сетки
Z = kmeans_viz.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Отображение областей кластеров
plt.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')

# Отображение точек данных
scatter = plt.scatter(X_glass_pca[:, 0], X_glass_pca[:, 1], c=y_glass, cmap='viridis', edgecolor='k', s=70, alpha=0.8)

# Добавление центров кластеров
centers_viz = kmeans_viz.cluster_centers_
plt.scatter(centers_viz[:, 0], centers_viz[:, 1], c='red', marker='.', s=200, linewidths=2, edgecolor='black', label='Центры кластеров')

plt.xlabel('Первая главная компонента (PC1)')
plt.ylabel('Вторая главная компонента (PC2)')
plt.title('Диаграмма рассеяния датасета glass после PCA', fontsize=14)
plt.colorbar(scatter, label='Тип стекла', fraction=0.046, pad=0.04)
plt.legend(loc='best')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

#Задача 12 
# применяем функцию find_optimal_k для данных glass
best_k_glass, inertia_glass, silhouette_glass, k_range_glass, elapsed_times_glass, all_ari_glass, all_ami_glass, all_labels_glass, all_models_glass = find_optimal_k(X_glass_scaled, y_glass, 'k-means++')

# Используем лучшее k для финальной кластеризации
n_clusters_glass = best_k_glass
kmeans_glass = all_models_glass[best_k_glass]
glass_clusters = all_labels_glass[best_k_glass]

# Получаем метрики для лучшего k
ari_glass = all_ari_glass[best_k_glass]
ami_glass = all_ami_glass[best_k_glass]
silhouette_glass_value = silhouette_glass[k_range_glass.index(best_k_glass)]

print(f"\nМетрики для glass датасета (лучшее k={best_k_glass}):")
print(f"Adjusted Rand Index (ARI): {ari_glass:.4f}")
print(f"Adjusted Mutual Info (AMI): {ami_glass:.4f}")
print(f"Коэффициент силуэта: {silhouette_glass_value:.4f}")
print(f"Среднее время выполнения: {np.mean(elapsed_times_glass):.4f} секунд")

centers_pca = pca_glass.transform(kmeans_glass.cluster_centers_)

# Создание сетки 
x_min, x_max = X_glass_pca[:, 0].min() - 1, X_glass_pca[:, 0].max() + 1
y_min, y_max = X_glass_pca[:, 1].min() - 1, X_glass_pca[:, 1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.1), np.arange(y_min, y_max, 0.1))

# Обучение KMeans на PCA 
kmeans_glass_pca = KMeans(n_clusters=best_k_glass, init='k-means++', n_init=10, random_state=42)
kmeans_glass_pca.fit(X_glass_pca)

Z = kmeans_glass_pca.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))

# Левый график истинные классы с областями
ax1 = axes[0]

kmeans_true_viz = KMeans(n_clusters=len(np.unique(y_glass)), init='k-means++', n_init=10, random_state=42)
kmeans_true_viz.fit(X_glass_pca)
Z_true = kmeans_true_viz.predict(np.c_[xx.ravel(), yy.ravel()])
Z_true = Z_true.reshape(xx.shape)

ax1.contourf(xx, yy, Z_true, alpha=0.3, cmap='viridis')
scatter_true = ax1.scatter(X_glass_pca[:, 0], X_glass_pca[:, 1], c=y_glass, cmap='viridis', edgecolor='k', s=70, alpha=0.8)
ax1.set_xlabel('Первая главная компонента (PC1)')
ax1.set_ylabel('Вторая главная компонента (PC2)')
ax1.set_title('Истинные классы стекла\nс областями кластеров')
cbar1 = plt.colorbar(scatter_true, ax=ax1, label='Тип стекла', fraction=0.046, pad=0.04)
ax1.grid(True, alpha=0.3)

# Правый график предсказанные кластеры с областями
ax2 = axes[1]
ax2.contourf(xx, yy, Z, alpha=0.3, cmap='viridis')
scatter_pred = ax2.scatter(X_glass_pca[:, 0], X_glass_pca[:, 1], c=glass_clusters, cmap='viridis', edgecolor='k', s=70, alpha=0.8)
ax2.scatter(centers_pca[:, 0], centers_pca[:, 1], c='red', marker='.', s=200, linewidths=2, edgecolor='black', label='Центры кластеров', zorder=5)
ax2.set_xlabel('Первая главная компонента (PC1)')
ax2.set_ylabel('Вторая главная компонента (PC2)')
ax2.set_title(f'Предсказанные кластеры K-Means++\nk={best_k_glass}, ARI={ari_glass:.3f}')
cbar2 = plt.colorbar(scatter_pred, ax=ax2, label='Номер кластера', fraction=0.046, pad=0.04)
ax2.legend(loc='best')
ax2.grid(True, alpha=0.3)


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# метода локтя
ax1.plot(k_range_glass, inertia_glass, 'bo-', label='Инерция', linewidth=2, markersize=8)
ax1.set_xlabel('Количество кластеров (k)')
ax1.set_ylabel('Инерция (Inertia)')
ax1.set_title('Метод локтя для glass датасета')
ax1.axvline(x=best_k_glass, color='r', linestyle='--', linewidth=2, label=f'Оптимальное k={best_k_glass}')
ax1.grid(True, alpha=0.3)
ax1.set_xticks(k_range_glass)

# метода силуэта
ax2.plot(k_range_glass, silhouette_glass, 'go-', label='Силуэт', linewidth=2, markersize=8)
ax2.set_xlabel('Количество кластеров (k)')
ax2.set_ylabel('Средний коэффициент силуэта')
ax2.set_title('Метод силуэта для glass датасета')
ax2.axvline(x=best_k_glass, color='r', linestyle='--', linewidth=2, label=f'Оптимальное k={best_k_glass}')
ax2.grid(True, alpha=0.3)
ax2.set_xticks(k_range_glass)

plt.tight_layout()
plt.show()