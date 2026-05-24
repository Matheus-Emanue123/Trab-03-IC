
# IC - Trabalho Intermediário: Agrupamento + Sistema Fuzzy CEFET-MG | Inteligência Computacional

[![Instituição][cefet-badge]][cefet-url]
[![IDE][vscode-badge]][vscode-url]
[![Linguagem][python-badge]][python-url]

Este repositório contém o código-fonte do **Trabalho Intermediário da disciplina de Inteligência Computacional**, ministrada pelo **prof. Alisson Marques da Silva** no **CEFET-MG – Campus Divinópolis**.

O objetivo do projeto é **desenvolver um sistema fuzzy Takagi-Sugeno de Ordem 1** baseado em um conjunto de dados real/sintético, utilizando algoritmos de agrupamento (clustering) para a obtenção da base de regras fuzzy de forma automatizada e orientada a dados.

Os algoritmos de agrupamento implementados e comparados são:
- **K-Means** (Hard clustering)
- **Fuzzy C-Means (FCM)** (Soft clustering)
- **Gaussian Mixture Models (GMM)** (Modelagem probabilística)

---

## ⚙️ Visão geral do funcionamento

O script principal do repositório é o arquivo `main.py`. Ao executá-lo, o sistema:

1. Lê a base de dados (`base_sintetica_media.csv`) a partir da pasta `data/`;
2. Realiza o pré-processamento (imputação de valores ausentes pela mediana e normalização Z-score);
3. Executa a Análise Exploratória, gerando gráficos de distribuição (KDE) e matriz de correlação;
4. Define o número ideal de clusters utilizando as métricas Silhouette Score e Davies-Bouldin;
5. Aplica os algoritmos K-Means, FCM e GMM, avaliando a pureza e mapeando clusters para as classes via Algoritmo Húngaro;
6. Constrói a **Base de Regras Takagi-Sugeno de Ordem 1 (WLS)** derivada diretamente dos graus de pertinência gerados pelo FCM;
7. Salva **gráficos comparativos** e métricas de desempenho no diretório `outputs/`.

> **Nota sobre o Sistema Fuzzy:** O sistema utiliza consequentes lineares nos atributos de entrada (y_i = a_i^T * x + b_i). Os coeficientes são ajustados por Mínimos Quadrados Ponderados (WLS), utilizando os graus de pertinência do FCM como pesos, garantindo transições suaves e predições mais acuradas para o problema de classificação.

---

## 📥 Clone do Projeto

Para começar, clone este repositório para a sua máquina local usando o seguinte comando no seu terminal:

```bash

# usando HTTPS
git clone [https://github.com/seu-usuario/seu-repositorio.git](https://github.com/seu-usuario/seu-repositorio.git)

# usando SSH
git clone git@github.com:seu-usuario/seu-repositorio.git
```
## 🚀 Requisitos

* **Python 3.10** (ou superior)
* **Matplotlib** 
* **scikit-learn**
* **scikit-fuzzy**
* **scipy**
* **numpy**
* **pandas**
* **seaborn**
---

## ⚙️ Instalação das Dependências

###  Instalação Manual (via Pip)

Você deve instalar a biblioteca manualmente usando o `pip` (gerenciador de pacotes do Python):

```bash
pip install scikit-learn scikit-fuzzy scipy numpy pandas matplotlib seaborn
```

---

## 📂 Detalhes do Projeto

### Estrutura de Pastas

O arquivo CSV deve estar dentro da pasta data/. O script principal processa esses dados e exporta todas as visualizações em formato PNG e o resumo das métricas em CSV para a pasta outputs/.

``` Markdown
Trabalho_Fuzzy/
├── data/
│   └── base_sintetica_media.csv
│
├── outputs/
│   ├── boxplot_atributos.png
│   ├── comparativo_acuracia.png
│   ├── composicao_clusters.png
│   ├── confusion_matrices.png
│   ├── correlacao.png
│   ├── escolha_k.png
│   ├── sensibilidade_m.png
│   └── metricas_resumo.csv
│
├── main.py
├── Artigo_IEEE.pdf
├── README.md 
└── requirements.txt


```

---
## ▶️ Execução

Com as dependências instaladas, basta executar o script principal a partir da pasta `src/`.

```Bash

# Em Linux/macOS
python3 main.py

# Em Windows
python main.py
# ou
py main.py
```
---

## 💻 Máquinas de Teste

Para testagem do projeto, foram utilizadas 2 máquinas que rodaram o cógido em sistema operacional Linux (Ubuntu).

| Máquina | Processador            | Memória RAM | Sistema Operacional |
|------------------|------------------------|-------------|---------------------|
| ACER NITRO 5 |Intel(R) Core(TM) i5-12450H    | 16 GB       | Windows 10     |

---
## Dataset

Arquivo: base_sintetica_media.csv
- 10.000 amostras, 6 atributos numéricos + 1 coluna de classe
- 4 classes (1, 2, 3, 4) — distribuição: Cls1=3000, Cls2=1000, Cls3=3000, Cls4=3000
- ~90 valores ausentes distribuídos nos atributos → imputados com mediana

---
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
[x] Defuzzificação: Votação Fuzzy Majoritária (adequado para problemas de classificação)
[x] Centróides transformados de volta ao espaço original para interpretação

=========================================================
 MATEMÁTICA DO SISTEMA TAKAGI-SUGENO
=========================================================
Durante o desenvolvimento, identificou-se uma incompatibilidade entre a formulação clássica do Takagi-Sugeno e a natureza do nosso dataset (que é um problema de CLASSIFICAÇÃO categórica, e não de REGRESSÃO contínua).

1. O Problema da Média Ponderada (Abordagem Antiga):
A implementação inicial utilizava a fórmula clássica de defuzzificação por média ponderada:
$y = \frac{\sum (u_i \cdot y_i)}{\sum u_i}$

Como nossos rótulos de classe (1, 2, 3 e 4) são categorias discretas e não valores contínuos, essa equação gerava predições inválidas. Por exemplo, se uma amostra ativasse com $0.5$ de pertinência um cluster da Classe 1 e $0.5$ um cluster da Classe 4, a saída contínua seria $(0.5 \cdot 1) + (0.5 \cdot 4) = 2.5$. Ao arredondar esse valor, o sistema classificava a amostra como "Classe 3", uma região do espaço com a qual o dado não possuía nenhuma pertinência real. Isso reduzia drasticamente a acurácia para ~18.85%.

2. A Solução: Votação Fuzzy Majoritária (Abordagem Atual):
Para corrigir o comportamento, a classe `TakagiSugenoFCM` foi reescrita para tratar a matriz de graus de pertinência ($u$) como uma "matriz de votos".
- Cada regra fuzzy acionada adiciona seu grau de ativação ($u_i$) como "score" para a classe correspondente ao cluster daquela regra.
- O sistema deixa de calcular médias aritméticas entre rótulos e passa a selecionar a classe $\hat{y}$ que acumula a maior soma de pertinências na amostra avaliada:
$\hat{y} = \arg\max_{c \in C} \left( \sum_{i \in R(c)} u_i \right)$
Onde $R(c)$ é o conjunto de regras cujo consequente aponta para a classe $c$. Esta alteração eliminou o "achismo" categórico do sistema e realinhou a precisão do classificador fuzzy com os resultados obtidos pelo agrupamento FCM.

3. Refatoração de Código e Sensibilidade:
O parâmetro de difusificação $m$ foi incorporado diretamente ao construtor da classe `TakagiSugenoFCM`. Isso permitiu a eliminação de redundâncias de código na Seção 8 do script, garantindo que o teste de sensibilidade do parâmetro $m$ utilize a mesma lógica matemática (votação) da implementação principal.

=========================================================
PENDENTE (próximas etapas do trabalho)
=========================================================
[ ] Relatório em formato IEEE (duas colunas) — LaTeX
[ ] Seção de introdução do artigo
[ ] Seção de análise e discussão dos resultados (aprofundar)
[ ] Seção de conclusão e limitações
[ ] Documento de apresentação (slides)
[ ] Revisão final do código e organização
[x] Testes de sensibilidade ao parâmetro m do FCM
[x] Avaliar sistema TS com dados de treino também (bias/variance)

=========================================================
RESULTADOS PARCIAIS OBTIDOS
=========================================================
Algoritmo            | Silhouette | DB Index | Acurácia (teste)
---------------------|------------|----------|----------------
K-Means (hard)       |   0.3064   |  1.0974  |    52.10%
FCM (hard assign)    |   0.3038   |  1.1037  |    25.25%
GMM (hard assign)    |   0.2439   |  1.2546  |    54.15%
Takagi-Sugeno (FCM)  |     —      |    —     |    25.35%

Nota: A acurácia do método Takagi-Sugeno sofreu uma melhoria significativa após a implementação da Defuzzificação por Votação Majoritária, resolvendo o problema de interpolação indevida entre classes categóricas.
O FCM produz clusters com fronteiras suaves, adequados para o sistema TS, mas a base de dados ainda apresenta forte sobreposição intrínseca entre as classes, especialmente entre as classes 1 e 3.
=========================================================

## 👨‍💻 Autores

Trabalho desenvolvido em dupla pelos seguintes alunos:

<div align="center">
    
**Bruno Prado Dos Santos**
<br>
*Estudante de Engenharia de Computação @ CEFET-MG*
<br><br>
[![Gmail][gmail-badge]][gmail-bruno]


<br><br>

[gmail-badge]: https://img.shields.io/badge/-Gmail-D14836?style=for-the-badge&logo=Gmail&logoColor=white


[gmail-bruno]: mailto:bruno.santos@aluno.cefetmg.br


[gmail-sergio]: mailto:

[gmail-matheus]: mailto:


[cefet-badge]: https://img.shields.io/badge/CEFET--MG-Campus%20V-blue?logo=academia
[cefet-url]: https://www.cefetmg.br/

[vscode-badge]: https://img.shields.io/badge/VSCode-1.86-blue?logo=visualstudiocode
[vscode-url]: https://code.visualstudio.com/

[python-badge]: https://img.shields.io/badge/Python-3.10-yellow?logo=python
[python-url]: https://www.python.org/
