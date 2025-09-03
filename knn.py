import csv, random
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import MinMaxScaler

# Dicionários para converter os valores categóricos em números
buying_map = {"low": 0, "med": 1, "high": 2, "vhigh": 3}
maint_map = {"low": 0, "med": 1, "high": 2, "vhigh": 3}
doors_map = {"2": 2, "3": 3, "4": 4, "5more": 5}
persons_map = {"2": 2, "4": 4, "more": 5}
lug_boot_map = {"small": 0, "med": 1, "big": 2}
safety_map = {"low": 0, "med": 1, "high": 2}
class_map = {"unacc": 0, "acc": 1, "good": 2, "vgood": 3}

def convert_row(row):
    return [
        buying_map[row[0]],
        maint_map[row[1]],
        doors_map[row[2]],
        persons_map[row[3]],
        lug_boot_map[row[4]],
        safety_map[row[5]],
        class_map[row[6]]
    ]

# Carrega e converte os dados
X, y = [], []
with open("car.data", "r") as f:
    data = csv.reader(f)
    for row in data:
        converted = convert_row(row)
        X.append(converted[:-1])
        y.append(converted[-1])

# Normalização Min-Max usando sklearn
scaler = MinMaxScaler()
X = scaler.fit_transform(X)

# Embaralha os dados
data = list(zip(X, y))
random.shuffle(data)
X, y = zip(*data)
X = np.array(X)
y = np.array(y)

# Divide em treino e teste (70% treino)
train_size = int(0.7 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]

# Testa diferentes valores de k e métricas de distância
ks = [1, 3, 5, 7, 9, 11]
metrics = {
    "Euclidiana": "euclidean",
    "Manhattan": "manhattan",
    "Minkowski (p=3)": "minkowski"
}

for name, metric in metrics.items():
    for k in ks:
        if metric == "minkowski":
            clf = KNeighborsClassifier(n_neighbors=k, metric=metric, p=3)
        else:
            clf = KNeighborsClassifier(n_neighbors=k, metric=metric)
        clf.fit(X_train, y_train)
        acc = clf.score(X_test, y_test)
        print(f"Distância: {name:15s} | k={k:2d} | Acurácia = {acc:.4f}")