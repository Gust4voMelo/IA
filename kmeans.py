import numpy as np
import matplotlib.pyplot as plt

data = np.loadtxt("kmeans.txt", delimiter=";")

X = data[:, 0:2]

def kmeans(X, k, max_iters=100):
    """
    Função que implementa o algoritmo KMeans.
    Recebe os dados X, o número de clusters k e o número máximo de iterações.
    Retorna os centróides finais e os rótulos (clusters) de cada ponto.
    """
    # Inicializa os centróides escolhendo aleatoriamente k pontos dos dados.
    np.random.seed(42)  # Garante que a escolha seja sempre igual.
    indices = np.random.choice(len(X), k, replace=False)
    centroids = X[indices]

    # Loop principal do algoritmo, que será executado até os centróides pararem de mudar ou atingir o limite de iterações.
    for _ in range(max_iters):
        # Calcula a distância de cada ponto para cada centróide.
        # Isso gera uma matriz onde cada linha é um ponto e cada coluna é um centróide.
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)
        
        # Para cada ponto, encontra o índice do centróide mais próximo.
        labels = np.argmin(distances, axis=1)
        
        # Atualiza os centróides calculando a média dos pontos atribuídos a cada cluster.
        new_centroids = np.array([X[labels == i].mean(axis=0) for i in range(k)])
        
        # Verifica se os centróides mudaram. Se não mudaram, o algoritmo convergiu e pode parar.
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids

    # Retorna os centróides finais e os rótulos de cada ponto.
    return centroids, labels

def plot_clusters(X, labels, centroids, k):
    plt.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', marker='o', s=50, alpha=0.6)
    plt.scatter(centroids[:, 0], centroids[:, 1], c='red', marker='X', s=200, label='Centroids')
    plt.title(f"KMeans com k={k}")
    plt.legend()
    plt.show()

centroids2, labels2 = kmeans(X, k=2)
plot_clusters(X, labels2, centroids2, k=2)

centroids3, labels3 = kmeans(X, k=3)
plot_clusters(X, labels3, centroids3, k=3)