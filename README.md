# IC - Trabalho Intermediário: Agrupamento + Sistema Fuzzy Takagi-Sugeno | CEFET-MG

[![Instituição][cefet-badge]][cefet-url]
[![IDE][vscode-badge]][vscode-url]
[![Linguagem][python-badge]][python-url]

Este repositório contém o código-fonte do **Trabalho Intermediário da disciplina de Inteligência Computacional**, ministrada pelo **prof. Alisson Marques da Silva** no **CEFET-MG – Campus Divinópolis**.

O objetivo do projeto é **desenvolver um sistema fuzzy Takagi-Sugeno de Ordem 1** para um problema de classificação categórica, utilizando algoritmos de agrupamento (*clustering*) para a obtenção automática da base de regras fuzzy de forma inteiramente orientada a dados.

Os algoritmos de agrupamento implementados e comparados para a partição do espaço são:
- **K-Means** (*Hard clustering*)
- **Fuzzy C-Means (FCM)** (*Soft clustering*)
- **Gaussian Mixture Models (GMM)** (Modelagem probabilística por misturas gaussianas)

---

## ⚙️ Visão Geral do Funcionamento

O script principal do repositório é o arquivo `main.py`. Ao ser executado, o sistema realiza o seguinte pipeline:

1. **Carga e Tratamento:** Lê o arquivo `base_sintetica_media.csv` da pasta `data/`, trata valores ausentes usando a mediana de cada atributo e aplica normalização Z-score (`StandardScaler`).
2. **Divisão Estratificada:** Divide o conjunto de dados em 80% para treino e 20% para teste, preservando a proporção original das classes.
3. **Engenharia de Recursos (*Feature Engineering*):** Expande o espaço de atributos original incorporando os termos quadráticos ($X + X^2$) para aumentar o poder de representação dos consequentes lineares.
4. **Análise Exploratória:** Gera e salva boxplots de distribuição de atributos por classe e o mapa de calor da matriz de correlação de Pearson.
5. **Seleção de Número de Clusters:** Avalia o número ideal de grupos no espaço utilizando os critérios de Silhouette Score e Davies-Bouldin para $k \in [2, 7]$.
6. **Agrupamento Clássico:** Executa K-Means, GMM e FCM (com $k=4$), mapeando os índices dos clusters para as classes reais através do Algoritmo Húngaro (`linear_sum_assignment`) para fins de classificação e comparação direta de acurácia.
7. **Sistema Fuzzy Takagi-Sugeno (Ordem 1):** Constrói e treina uma estrutura Takagi-Sugeno mais granular ($k=12$ regras) cujos consequentes polinomiais são otimizados via Mínimos Quadrados Ponderados Regularizados (Ridge-WLS).
8. **Validação de Sensibilidade:** Executa testes de variação sistemática do parâmetro de fuzzificação $m$ para mensurar o impacto no coeficiente de partição fuzzy (FPC) e na acurácia geral de teste.

---

## 🧠 Formulação Matemática do Sistema Takagi-Sugeno (Ordem 1)

A arquitetura do classificador nebuloso foi projetada para superar as limitações de modelos de Ordem 0 em problemas de decisão complexos, mapeando o comportamento intra-cluster por meio de superfícies lineares locais ajustadas dinamicamente.

### 1. Estrutura das Regras Fuzzy
A base de conhecimento gerada de forma automatizada pelo algoritmo Fuzzy C-Means (configurado com $k=12$ e $m=1.5$) segue a seguinte estrutura para cada regra $R_i$:

$$\text{SE } x \text{ pertence ao Cluster } i \text{ (com grau de pertinência dado por } u_i(x)\text{)}$$
$$\text{ENTÃO } y_i = a_i^T \phi(x) + b_i$$

Onde $\phi(x) = [x, x^2]$ representa o vetor de características estendido contendo os atributos originais combinados com as suas respectivas componentes quadráticas.

### 2. Otimização via Mínimos Quadrados Ponderados Regularizados (Ridge-WLS)
Para determinar os coeficientes $(a_i, b_i)$ dos consequentes de cada regra de forma robusta contra multicolinearidade e *overfitting*, minimiza-se uma função de custo quadrática ponderada com penalização de Tikhonov (L2):

$$J_i = \sum_{j=1}^{N} u_{ij} \cdot \| a_i^T \phi(x_j) + b_i - \hat{y}_j \|^2 + \alpha \|a_i\|^2$$

Onde:
- $u_{ij}$ é o grau de importância/pertinência fuzzy da amostra $j$ em relação ao cluster $i$, atuando diretamente como peso na matriz de ponderação.
- $\alpha$ é o hiperparâmetro de regularização Ridge (fixado em $1.0$).
- $\hat{y}_j$ representa o vetor em codificação *one-hot* correspondente à classe real da amostra.

A solução analítica global obtida em forma fechada para cada uma das regras é dada por:

$$W_i = (\Phi_{wi}^T \Phi_{wi} + \alpha I)^{-1} \Phi_{wi}^T Y_{wi}$$

Onde $\Phi_{wi} = \text{diag}(\sqrt{u_{ij}}) \cdot \Phi_{\text{aug}}$ e $Y_{wi} = \text{diag}(\sqrt{u_{ij}}) \cdot Y_{\text{oh}}$.

### 3. Mecanismo de Inferência e Decisão
Para uma nova amostra de entrada, o vetor de pontuação (*score*) para cada classe é calculado agregando linearmente a contribuição ponderada de todas as regras ativas. A atribuição da classe final $\hat{y}(x)$ ocorre por meio do operador *argmax*:

$$\text{score}(x) = \sum_{i=1}^{k} u_i(x) \cdot (W_i^T \Phi_{\text{aug}}(x))$$
$$\hat{y}(x) = \arg\max_{c \in C} \left( \text{score}_c(x) \right)$$

---

## 📂 Estrutura de Pastas

```text
TRAB-03-IC/
├── data/
│   └── base_sintetica_media.csv
├── outputs/
│   ├── boxplot_atributos.png
│   ├── clusters_pca.png
│   ├── comparativo_acuracia.png
│   ├── composicao_clusters.png
│   ├── confusion_matrices.png
│   ├── correlacao.png
│   ├── distribuicao_atributos.png
│   ├── escolha_k.png
│   ├── sensibilidade_m.png
│   └── metricas_resumo.csv
├── src/
│   ├── main.py
├── README.md 

````
---
## Dataset

Arquivo: base_sintetica_media.csv
- 10.000 amostras, 6 atributos numéricos + 1 coluna de classe
- 4 classes (1, 2, 3, 4) — distribuição: Cls1=3000, Cls2=1000, Cls3=3000, Cls4=3000
- ~90 valores ausentes distribuídos nos atributos → imputados com mediana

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
## ▶️ Execução

Com as dependências instaladas, basta executar o script principal a partir da pasta `src/`.

```Bash

# Em Linux/macOS
python3 src/main.py

# Em Windows
python src/main.py
# ou
py src/main.py
```
---

## RESULTADOS OBTIDOS

Algoritmo            | Silhouette | DB Index | FPC | Pureza | Acurácia (%)
---------------------|------------|----------|----------------|----------------|----------------
K-Means        |   0.3064   |  1.0974  |  -  | 0.6118 |52.10% 
FCM (k=4)      |   0.3038   |  1.1037  |  0.5515  | 0.6089 |25.25% 
GMM     |   0.2439   |  1.2546  |  -  | 0.6065 |54.15% 
TS Ordem 1 (WLS) |   -   |  - |  0.5576  | - |63.35% 

Nota: A acurácia do método Takagi-Sugeno de Ordem 1 apresenta ganho expressivo de robustez devido à inclusão da regularização de Ridge e expansão de recursos ($X+X^2$), garantindo estabilidade numérica mesmo em regiões de forte sobreposição de classes.

## 👨‍💻 Autores

<table align="center">
  <tr>
    <td align="center">
      <b>Bruno Prado Dos Santos</b><br>
      <i>Estudante de Engenharia de Computação @ CEFET-MG</i><br><br>
      [![Gmail][gmail-badge]][gmail-bruno]
    </td>
    <td align="center">
      <b>Matheus Emanuel Da Silva</b><br>
      <i>Estudante de Engenharia de Computação @ CEFET-MG</i><br><br>
      [![Gmail][gmail-badge]][gmail-matheus]
    </td>
    <td align="center">
      <b>Sergio Henrique Quedas Ramos</b><br>
      <i>Estudante de Engenharia de Computação @ CEFET-MG</i><br><br>
      [![Gmail][gmail-badge]][gmail-sergio]
    </td>
  </tr>
</table>

---

[gmail-badge]: https://img.shields.io/badge/-Gmail-D14836?style=for-the-badge&logo=Gmail&logoColor=white

[gmail-bruno]: mailto:bruno.pradosantos1910@gmail.com
[gmail-matheus]: mailto:memanuel643@gmail.com
[gmail-sergio]: mailto:sergiohenriquequedasramos@gmail.com

[cefet-badge]: https://img.shields.io/badge/CEFET--MG-Campus%20V-blue?logo=academia
[cefet-url]: https://www.cefetmg.br/

[vscode-badge]: https://img.shields.io/badge/VSCode-1.86-blue?logo=visualstudiocode
[vscode-url]: https://code.visualstudio.com/

[python-badge]: https://img.shields.io/badge/Python-3.10-yellow?logo=python
[python-url]: https://www.python.org/
