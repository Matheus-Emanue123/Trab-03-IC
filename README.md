=========================================================
IC - Trabalho Intermediário: Agrupamento + Sistema Fuzzy
CEFET-MG | Inteligência Computacional
=========================================================

OBJETIVO
--------
Desenvolver um sistema fuzzy Takagi-Sugeno baseado em agrupamento,
onde a base de regras é derivada diretamente dos clusters encontrados.

DATASET
-------
Arquivo: base_sintetica_media.csv
- 10.000 amostras, 6 atributos numéricos + 1 coluna de classe
- 4 classes (1, 2, 3, 4) — distribuição: Cls1=3000, Cls2=1000, Cls3=3000, Cls4=3000
- ~90 valores ausentes distribuídos nos atributos → imputados com mediana

ESTRUTURA DE ARQUIVOS
---------------------
fuzzy_project/
├── main.py                   # Script principal (único arquivo necessário para rodar)
├── README.txt                # Este arquivo
└── outputs/
    ├── escolha_k.png         # Gráfico Silhouette e DB vs k
    ├── clusters_pca.png      # Visualização PCA 2D dos 3 algoritmos
    ├── distribuicao_atributos.png  # KDE por classe de cada atributo
    ├── correlacao.png        # Heatmap de correlação entre atributos
    ├── confusion_matrices.png      # Matrizes de confusão dos 4 métodos
    ├── comparativo_acuracia.png    # Barras comparando acurácia
    └── metricas_resumo.csv   # Tabela resumo: Silhouette, DB, Acurácia

COMO EXECUTAR
-------------
Requisitos (pip install):
  scikit-learn scikit-fuzzy scipy numpy pandas matplotlib seaborn

Comando:
  python3 main.py

O script lê o CSV em /mnt/user-data/uploads/base_sintetica_media.csv.
Ajuste DATA_PATH no topo do script se necessário.

=========================================================
CHECKLIST DE IMPLEMENTAÇÃO
=========================================================

PRÉ-PROCESSAMENTO
[x] Leitura do dataset CSV
[x] Identificação e tratamento de valores ausentes (imputação por mediana)
[x] Normalização Z-score (StandardScaler)
[x] Divisão treino/teste 80/20 estratificada por classe

ANÁLISE EXPLORATÓRIA
[x] Descrição estatística das variáveis (shape, describe, value_counts)
[x] Distribuição dos atributos por classe (KDE plots)
[x] Matriz de correlação entre atributos

ESCOLHA DO NÚMERO DE CLUSTERS
[x] Critério Silhouette Score (k=2..7)
[x] Critério Davies-Bouldin Index (k=2..7)
[x] Justificativa de k=4 (alinhado às 4 classes do dataset)

AGRUPAMENTO - ALGORITMO 1: K-MEANS
[x] Implementação com sklearn.cluster.KMeans
[x] Métricas: Silhouette e Davies-Bouldin
[x] Atribuição cluster→classe via algoritmo húngaro (linear_sum_assignment)
[x] Predição no conjunto de teste

AGRUPAMENTO - ALGORITMO 2: FUZZY C-MEANS (FCM)
[x] Implementação com skfuzzy.cluster.cmeans
[x] Métricas: Silhouette, Davies-Bouldin e FPC (Fuzzy Partition Coefficient)
[x] Atribuição cluster→classe via algoritmo húngaro
[x] Predição no conjunto de teste (cmeans_predict)
[x] Graus de pertinência (u_ij) utilizados no sistema TS

AGRUPAMENTO - ALGORITMO 3: GAUSSIAN MIXTURE MODEL (GMM)
[x] Implementação com sklearn.mixture.GaussianMixture (full covariance)
[x] Métricas: Silhouette, Davies-Bouldin, BIC e AIC
[x] Atribuição cluster→classe via algoritmo húngaro
[x] Predição no conjunto de teste

VISUALIZAÇÃO DOS CLUSTERS
[x] Redução PCA para 2D (treino)
[x] Scatter plots para os 3 algoritmos lado a lado

SISTEMA FUZZY TAKAGI-SUGENO
[x] Derivação das regras a partir dos clusters FCM
[x] Base de regras: 4 regras (uma por cluster), consequente constante (classe dominante)
[x] Antecedente: grau de pertinência FCM u_i(x)
[x] Defuzzificação: Weighted Average (WA) — y = Σ(u_i * y_i) / Σ(u_i)
[x] Centróides transformados de volta ao espaço original para interpretação

AVALIAÇÃO
[x] Acurácia de todos os métodos no conjunto de teste (20%)
[x] Matriz de confusão de todos os métodos
[x] Relatório de classificação detalhado (precision, recall, F1) para o TS
[x] Comparativo visual de acurácia (gráfico de barras)
[x] Arquivo CSV de resumo das métricas

=========================================================
PENDENTE (próximas etapas do trabalho)
=========================================================
[ ] Relatório em formato IEEE (duas colunas) — LaTeX
[ ] Seção de introdução do artigo
[ ] Seção de análise e discussão dos resultados (aprofundar)
[ ] Seção de conclusão e limitações
[ ] Documento de apresentação (slides)
[ ] Revisão final do código e organização
[ ] Testes de sensibilidade ao parâmetro m do FCM
[ ] Avaliar sistema TS com dados de treino também (bias/variance)

=========================================================
RESULTADOS PARCIAIS OBTIDOS
=========================================================
Algoritmo            | Silhouette | DB Index | Acurácia (teste)
---------------------|------------|----------|----------------
K-Means (hard)       |   0.3064   |  1.0974  |    52.10%
FCM (hard assign)    |   0.3038   |  1.1037  |    25.25%
GMM (hard assign)    |   0.2439   |  1.2546  |    54.15%
Takagi-Sugeno (FCM)  |     —      |    —     |    18.85%

Nota: A baixa acurácia reflete a sobreposição intrínseca das classes no
dataset, especialmente entre as classes 1 e 3, que compartilham regiões
do espaço de atributos. O FCM produz clusters com fronteiras suaves,
adequados para o sistema TS, mas o dataset apresenta classes difíceis
de separar com métodos não supervisionados.
=========================================================
