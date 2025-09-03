import numpy as np
import matplotlib.pyplot as plt


dados = np.loadtxt('perceptron.txt', delimiter=';')

x = dados[:, 0:2]
y = dados[:, 2]

# Define a porcentagem de dados que será usada para treinamento (70%)
taxa_treinamento = 0.7
num_total = x.shape[0]  # Total de padrões disponíveis
num_treino = int(num_total * taxa_treinamento)  # Quantidade de padrões para treino

# Embaralha os índices para garantir que a divisão entre treino e teste seja aleatória
indices = np.arange(num_total)
np.random.shuffle(indices)

# Separa os dados embaralhados em conjuntos de treino e teste
x_treino = x[indices[:num_treino]]
y_treino = y[indices[:num_treino]]

x_teste = x[indices[num_treino:]]
y_teste = y[indices[num_treino:]]

class Perceptron:
    def __init__(self, taxa_aprendizado=0.01, n_iteracoes=1000):
        # Inicializa o Perceptron com taxa de aprendizado e número de iterações
        self.taxa_aprendizado = taxa_aprendizado
        self.n_iteracoes = n_iteracoes
        self.pesos = None  # Pesos das características
        self.bias = None   # Bias 

    def funcao_ativacao(self, x):
        # Função de ativação: retorna 1 se x >= 0, senão retorna -1
        return np.where(x >= 0, 1, -1)

    def treinar(self, x, y):
        # Durante o treinamento, converte as classes de {1,2} para {-1,1}
        y = np.where(y == 1, -1, 1)

        n_amostras, n_features = x.shape
        self.pesos = np.zeros(n_features)  # Inicializa os pesos com zeros
        self.bias = 0  # Inicializa o bias com zero

        # Executa o treinamento pelo número de iterações definido
        for _ in range(self.n_iteracoes):
            for xi, alvo in zip(x, y):
                # Calcula a saída linear do perceptron
                linear = np.dot(xi, self.pesos) + self.bias
                y_pred = self.funcao_ativacao(linear)

                # Se a previsão estiver errada, ajusta os pesos e o bias
                if alvo != y_pred:
                    self.pesos += self.taxa_aprendizado * (alvo - y_pred) * xi
                    self.bias += self.taxa_aprendizado * (alvo - y_pred)

    def prever(self, x):
        # Realiza a previsão para os dados de entrada usando os pesos e bias treinados
        linear = np.dot(x, self.pesos) + self.bias
        return self.funcao_ativacao(linear)

# Cria uma instância do Perceptron e treina com os dados de treino
perceptron = Perceptron(taxa_aprendizado=0.01, n_iteracoes=100)
perceptron.treinar(x_treino, y_treino)

# Usa o modelo treinado para prever as classes dos dados de teste
y_pred = perceptron.prever(x_teste)

# Converte os rótulos previstos de {-1,1} de volta para {1,2} para facilitar a comparação
y_pred_convertido = np.where(y_pred == -1, 1, 2)

# Calcula a acurácia do modelo, ou seja, a porcentagem de acertos no teste
acuracia = np.mean(y_pred_convertido == y_teste) * 100
print(f'Acurácia: {acuracia:.2f}%')



plt.scatter(x_treino[y_treino==1, 0], x_treino[y_treino==1, 1], color='blue', label='Classe 1')
plt.scatter(x_treino[y_treino==2, 0], x_treino[y_treino==2, 1], color='red', label='Classe 2')

x_vals = np.linspace(min(x[:,0]), max(x[:,0]), 100)
y_vals = -(perceptron.pesos[0] / perceptron.pesos[1]) * x_vals - (perceptron.bias / perceptron.pesos[1])

plt.plot(x_vals, y_vals, color='green', linewidth=2, label='Fronteira de decisão')

plt.xlabel('x1') 
plt.ylabel('x2')  
plt.legend()      
plt.title('Separação encontrada pelo Perceptron') 
plt.show()        