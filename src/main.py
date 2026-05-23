"""
============================================================
Inteligência Computacional - CEFET-MG
Trabalho Intermediário: Agrupamento + Sistema Fuzzy Takagi-Sugeno
Sistema Takagi-Sugeno de ORDEM 1 com consequentes ajustados por WLS
============================================================
Uso:
    python3 main.py
    (dataset esperado em: data/base_sintetica_media.csv)

Saídas (pasta outputs/):
    Figuras PNG + metricas_resumo.csv
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.decomposition import PCA
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             accuracy_score, confusion_matrix,
                             classification_report)
from sklearn.model_selection import train_test_split
from scipy.optimize import linear_sum_assignment
from numpy.linalg import lstsq
import skfuzzy as fuzz

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# 0.  CONFIGURAÇÃO
# ─────────────────────────────────────────────────────────────
SEED       = 42
N_CLUSTERS = 4
DATA_PATH  = 'data/base_sintetica_media.csv'
OUT_DIR    = 'outputs'

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)

PALETTE = {1: '#e41a1c', 2: '#377eb8', 3: '#4daf4a', 4: '#984ea3'}
COLORS  = ['#e41a1c', '#377eb8', '#4daf4a', '#984ea3']

# ─────────────────────────────────────────────────────────────
# 1.  CARREGAMENTO E PRÉ-PROCESSAMENTO
# ─────────────────────────────────────────────────────────────
print("=" * 62)
print("1. CARREGAMENTO E PRÉ-PROCESSAMENTO")
print("=" * 62)

df = pd.read_csv(DATA_PATH)
feature_cols = [c for c in df.columns if c != 'classe']

print(f"Shape original      : {df.shape}")
print(f"Valores ausentes    :\n{df.isnull().sum()}")
print(f"Distribuição classes:\n{df['classe'].value_counts().sort_index()}")

for col in feature_cols:
    df[col] = df[col].fillna(df[col].median())

X      = df[feature_cols].values
y      = df['classe'].values
CLASSES = sorted(df['classe'].unique())           # [1, 2, 3, 4]

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=SEED, stratify=y
)
print(f"\nTreino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def optimal_map(cluster_labels, true_labels, n_clusters, classes):
    """Atribuição ótima cluster→classe via algoritmo húngaro."""
    cost = np.zeros((n_clusters, len(classes)), dtype=int)
    for ci in range(n_clusters):
        mask = cluster_labels == ci
        for cj, cls in enumerate(classes):
            cost[ci, cj] = (true_labels[mask] == cls).sum()
    row_ind, col_ind = linear_sum_assignment(-cost)
    return {row_ind[i]: classes[col_ind[i]] for i in range(len(row_ind))}

def labels_from_map(cluster_labels, mapping):
    return np.array([mapping[c] for c in cluster_labels])

def cluster_purity(cluster_labels, true_labels, n_clusters):
    total = sum(np.bincount(true_labels[cluster_labels == c]).max()
                for c in range(n_clusters) if (cluster_labels == c).sum() > 0)
    return total / len(true_labels)

# ─────────────────────────────────────────────────────────────
# 2.  ANÁLISE EXPLORATÓRIA
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("2. ANÁLISE EXPLORATÓRIA")
print("=" * 62)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, col in enumerate(feature_cols):
    data_cls = [df[df['classe'] == cls][col].values for cls in CLASSES]
    bp = axes[i].boxplot(data_cls, patch_artist=True,
                         medianprops=dict(color='black', linewidth=2))
    for patch, cls in zip(bp['boxes'], CLASSES):
        patch.set_facecolor(PALETTE[cls]); patch.set_alpha(0.7)
    axes[i].set_xticklabels([f'Cls {c}' for c in CLASSES])
    axes[i].set_title(col, fontsize=11); axes[i].set_ylabel('Valor')
plt.suptitle('Distribuição dos Atributos por Classe', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/boxplot_atributos.png', dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(7, 5))
corr = df[feature_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            ax=ax, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
ax.set_title('Matriz de Correlação dos Atributos')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/correlacao.png', dpi=150)
plt.close()
print("Figuras exploratórias geradas.")

# ─────────────────────────────────────────────────────────────
# 3.  SELEÇÃO DO NÚMERO DE CLUSTERS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("3. SELEÇÃO DO NÚMERO DE CLUSTERS")
print("=" * 62)

ks = list(range(2, 8))
sils, dbs = [], []
for k in ks:
    lbl = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X_train)
    sils.append(silhouette_score(X_train, lbl))
    dbs.append(davies_bouldin_score(X_train, lbl))
    print(f"  k={k}: Silhouette={sils[-1]:.4f}  DB={dbs[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(ks, sils, 'bo-', lw=2, ms=7)
axes[0].axvline(N_CLUSTERS, color='r', ls='--', lw=1.5, label=f'k={N_CLUSTERS}')
axes[0].set_title('Silhouette Score vs k'); axes[0].set_xlabel('k')
axes[0].set_ylabel('Silhouette'); axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(ks, dbs, 'rs-', lw=2, ms=7)
axes[1].axvline(N_CLUSTERS, color='b', ls='--', lw=1.5, label=f'k={N_CLUSTERS}')
axes[1].set_title('Davies-Bouldin Index vs k'); axes[1].set_xlabel('k')
axes[1].set_ylabel('DB Index'); axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/escolha_k.png', dpi=150)
plt.close()
print(f"\nEscolha k={N_CLUSTERS}: alinhado ao número de classes do dataset.")

# ─────────────────────────────────────────────────────────────
# 4.  ALGORITMO 1 — K-MEANS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("4. ALGORITMO 1 — K-MEANS")
print("=" * 62)

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=20, max_iter=500)
km_tr  = kmeans.fit_predict(X_train)
km_te  = kmeans.predict(X_test)
sil_km = silhouette_score(X_train, km_tr)
db_km  = davies_bouldin_score(X_train, km_tr)
map_km = optimal_map(km_tr, y_train, N_CLUSTERS, CLASSES)
pur_km = cluster_purity(km_tr, y_train, N_CLUSTERS)
print(f"Silhouette={sil_km:.4f}  DB={db_km:.4f}  Pureza={pur_km:.4f}  map={map_km}")

# ─────────────────────────────────────────────────────────────
# 5.  ALGORITMO 2 — FUZZY C-MEANS (FCM)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("5. ALGORITMO 2 — FUZZY C-MEANS")
print("=" * 62)

cntr, u_tr, _, _, _, _, fpc = fuzz.cluster.cmeans(
    X_train.T, c=N_CLUSTERS, m=2.0, error=1e-5, maxiter=1000, seed=SEED
)
fcm_tr  = np.argmax(u_tr, axis=0)
_, u_te, _, _, _, _ = fuzz.cluster.cmeans_predict(
    X_test.T, cntr, m=2.0, error=1e-5, maxiter=1000
)
fcm_te  = np.argmax(u_te, axis=0)
U_train = u_tr.T   # (n_train, n_clusters) — memberships usadas no TS
U_test  = u_te.T   # (n_test,  n_clusters)

sil_fcm = silhouette_score(X_train, fcm_tr)
db_fcm  = davies_bouldin_score(X_train, fcm_tr)
map_fcm = optimal_map(fcm_tr, y_train, N_CLUSTERS, CLASSES)
pur_fcm = cluster_purity(fcm_tr, y_train, N_CLUSTERS)
print(f"Silhouette={sil_fcm:.4f}  DB={db_fcm:.4f}  FPC={fpc:.4f}  Pureza={pur_fcm:.4f}")
print(f"Mapeamento: {map_fcm}")

print("\nComposição dos clusters FCM (treino):")
ctd_orig = scaler.inverse_transform(cntr)
for ci in range(N_CLUSTERS):
    mask = fcm_tr == ci
    dist = {cls: int((y_train[mask] == cls).sum()) for cls in CLASSES}
    pur  = max(dist.values()) / mask.sum()
    print(f"  C{ci}→Cls{map_fcm[ci]}: {dist}  pureza={pur:.3f}  n={mask.sum()}")

print("\nCentróides FCM (espaço original):")
df_ctd = pd.DataFrame(ctd_orig.round(2), columns=feature_cols)
df_ctd.insert(0, 'Cluster', range(N_CLUSTERS))
df_ctd.insert(1, 'Classe', [map_fcm[i] for i in range(N_CLUSTERS)])
print(df_ctd.to_string(index=False))

# ─────────────────────────────────────────────────────────────
# 6.  ALGORITMO 3 — GAUSSIAN MIXTURE MODEL (GMM)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("6. ALGORITMO 3 — GMM")
print("=" * 62)

gmm = GaussianMixture(n_components=N_CLUSTERS, covariance_type='full',
                      random_state=SEED, max_iter=500, n_init=5)
gmm.fit(X_train)
gmm_tr  = gmm.predict(X_train)
gmm_te  = gmm.predict(X_test)
sil_gmm = silhouette_score(X_train, gmm_tr)
db_gmm  = davies_bouldin_score(X_train, gmm_tr)
map_gmm = optimal_map(gmm_tr, y_train, N_CLUSTERS, CLASSES)
pur_gmm = cluster_purity(gmm_tr, y_train, N_CLUSTERS)
print(f"Silhouette={sil_gmm:.4f}  DB={db_gmm:.4f}  BIC={gmm.bic(X_train):.1f}  Pureza={pur_gmm:.4f}")
print(f"Mapeamento: {map_gmm}")

# ─────────────────────────────────────────────────────────────
# 7.  VISUALIZAÇÕES
# ─────────────────────────────────────────────────────────────
pca     = PCA(n_components=2, random_state=SEED)
X2d     = pca.fit_transform(X_train)
var_exp = pca.explained_variance_ratio_ * 100

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, title, lbl in zip(axes,
                           ['K-Means', 'Fuzzy C-Means', 'GMM'],
                           [km_tr, fcm_tr, gmm_tr]):
    for c in range(N_CLUSTERS):
        mask = lbl == c
        ax.scatter(X2d[mask, 0], X2d[mask, 1], c=COLORS[c], s=5, alpha=0.4,
                   label=f'C{c}→Cls{map_fcm[c] if title=="Fuzzy C-Means" else (map_km[c] if title=="K-Means" else map_gmm[c])}')
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(f'PC1 ({var_exp[0]:.1f}%)')
    ax.set_ylabel(f'PC2 ({var_exp[1]:.1f}%)')
    ax.legend(markerscale=3, fontsize=8)
plt.suptitle('Clusters – Projeção PCA 2D (treino)', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/clusters_pca.png', dpi=150)
plt.close()

# Composição dos clusters
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, lbl, title, mapp in [
        (axes[0], fcm_tr, 'FCM – Composição dos Clusters', map_fcm),
        (axes[1], km_tr,  'K-Means – Composição dos Clusters', map_km)]:
    bottoms = np.zeros(N_CLUSTERS)
    for cj, cls in enumerate(CLASSES):
        vals = np.array([(y_train[lbl == ci] == cls).sum() for ci in range(N_CLUSTERS)])
        ax.bar(range(N_CLUSTERS), vals, bottom=bottoms,
               color=PALETTE[cls], label=f'Cls {cls}', alpha=0.85)
        bottoms += vals
    ax.set_xticks(range(N_CLUSTERS))
    ax.set_xticklabels([f'C{i}\n→Cls{mapp[i]}' for i in range(N_CLUSTERS)])
    ax.set_title(title, fontsize=11); ax.set_ylabel('Amostras')
    ax.legend(loc='upper right', fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/composicao_clusters.png', dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────
# 8.  SISTEMA FUZZY TAKAGI-SUGENO DE ORDEM 1 (WLS)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("7. SISTEMA FUZZY TAKAGI-SUGENO — ORDEM 1 (WLS)")
print("=" * 62)


class TakagiSugenoOrdem1:
    """
    Sistema Takagi-Sugeno de Ordem 1 baseado em Fuzzy C-Means.

    Cada regra possui consequente LINEAR nos atributos de entrada:

        Ri: SE x pertence ao Cluster_i (grau u_i(x))
            ENTÃO  y_i = a_i^T * x + b_i

    onde a_i e b_i são ajustados por Mínimos Quadrados Ponderados (WLS),
    usando os graus de pertinência u_i como pesos por amostra.

    Inferência por máximo escore ponderado:
        score_c(x) = Σ_i [ u_i(x) · (a_ic^T x + b_ic) ]
        ŷ(x) = argmax_c score_c(x)

    Comparação com Ordem 0:
        - Ordem 0: y_i = constante (classe dominante do cluster)
          → simples, interpretável, mas limitado por sobreposição
        - Ordem 1: y_i = função linear de x por cluster
          → captura a variação local dentro de cada cluster
          → consequentes otimizados por WLS garantem máxima aproximação

    A estrutura fuzzy é preservada: a ponderação por u_i(x) garante
    que regiões de transição entre clusters produzem predições suaves,
    com cada regra contribuindo proporcionalmente ao grau de pertinência.
    """

    def __init__(self, centers, cluster_class_map, feature_cols, scaler):
        self.centers      = centers
        self.cmap         = cluster_class_map
        self.feature_cols = feature_cols
        self.scaler       = scaler
        self.n_clusters   = centers.shape[0]
        self.W_list       = None    # lista de matrizes de pesos (uma por cluster)
        self._classes     = None

    def fit(self, X_train, y_train, classes):
        """
        Ajusta os consequentes lineares por WLS.
        Para cada cluster i, minimiza:
            Σ_j u_ij * || (a_i^T x_j + b_i) - y_j ||^2
        """
        self._classes = classes
        n_classes = len(classes)

        # Saída one-hot
        Y_oh = np.zeros((len(y_train), n_classes))
        for j, c in enumerate(y_train):
            Y_oh[j, classes.index(c)] = 1.0

        # Memberships no treino
        _, u_tr, _, _, _, _ = fuzz.cluster.cmeans_predict(
            X_train.T, self.centers, m=2.0, error=1e-5, maxiter=1000)
        U = u_tr.T   # (n_train, n_clusters)

        # Adiciona coluna de bias (intercepto)
        X_aug = np.hstack([X_train, np.ones((len(X_train), 1))])

        # WLS por cluster: sqrt(u_i) * X @ W_i ≈ sqrt(u_i) * Y
        self.W_list = []
        for i in range(self.n_clusters):
            sqrt_w = np.sqrt(U[:, i] + 1e-8)
            W_i, _, _, _ = lstsq(
                X_aug * sqrt_w[:, None],
                Y_oh  * sqrt_w[:, None],
                rcond=None
            )
            self.W_list.append(W_i)   # (n_features+1, n_classes)

        return self

    def predict(self, X):
        """
        Predição: score_c(x) = Σ_i u_i(x) · (W_i^T x)_c
        Classe predita = argmax_c score_c(x)
        """
        _, u, _, _, _, _ = fuzz.cluster.cmeans_predict(
            X.T, self.centers, m=2.0, error=1e-5, maxiter=1000)
        U   = u.T   # (n_samples, n_clusters)
        X_aug = np.hstack([X, np.ones((len(X), 1))])

        scores = np.zeros((len(X), len(self._classes)))
        for i in range(self.n_clusters):
            scores += U[:, i:i+1] * (X_aug @ self.W_list[i])

        y_hat = np.array([self._classes[np.argmax(scores[j])]
                          for j in range(len(X))])
        return y_hat, scores

    def print_rules(self):
        """Exibe a base de regras com os consequentes lineares."""
        print("\n=== BASE DE REGRAS — TAKAGI-SUGENO ORDEM 1 (WLS) ===")
        print("  Ri: SE x ∈ Cluster_i (grau u_i(x))")
        print("      ENTÃO  saída_i = a_i^T · x + b_i  (linear em x)\n")
        ctds = self.scaler.inverse_transform(self.centers)
        for i in range(self.n_clusters):
            cls = self.cmap[i]
            print(f"  R{i+1}: Cluster {i}  →  Classe dominante: {cls}")
            ctd_str = "  ".join([f"{f}={v:.2f}" for f, v in
                                 zip(self.feature_cols, ctds[i])])
            print(f"        Centróide: {ctd_str}")
            # Mostrar coeficientes do consequente da classe dominante
            cls_idx = self._classes.index(cls)
            coefs   = self.W_list[i][:-1, cls_idx]   # sem bias
            bias    = self.W_list[i][-1,  cls_idx]
            coef_str = "  ".join([f"{f}:{v:+.3f}" for f, v in
                                  zip(self.feature_cols, coefs)])
            print(f"        Coef (Cls{cls}): [{coef_str}  bias:{bias:+.3f}]")
        print()


# Instanciar e treinar
ts = TakagiSugenoOrdem1(cntr, map_fcm, feature_cols, scaler)
ts.fit(X_train, y_train, CLASSES)
ts.print_rules()

# ─────────────────────────────────────────────────────────────
# 9.  AVALIAÇÃO COMPLETA
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("8. AVALIAÇÃO")
print("=" * 62)

y_km_p  = labels_from_map(km_te,  map_km)
y_fcm_p = labels_from_map(fcm_te, map_fcm)
y_gmm_p = labels_from_map(gmm_te, map_gmm)

y_ts_te, scores_te = ts.predict(X_test)
y_ts_tr, scores_tr = ts.predict(X_train)

print(f"\nBias/Variance – Takagi-Sugeno Ord.1:")
print(f"  Treino: {accuracy_score(y_train, y_ts_tr):.4f}  |  Teste: {accuracy_score(y_test, y_ts_te):.4f}")
print("  (diferença pequena = sem overfitting)")

RESULTS = {
    'K-Means (hard)':     y_km_p,
    'FCM (hard)':         y_fcm_p,
    'GMM (hard)':         y_gmm_p,
    'TS Ordem 1 (WLS)':   y_ts_te,
}
accs, cms = {}, {}
print()
for name, yp in RESULTS.items():
    accs[name] = accuracy_score(y_test, yp)
    cms[name]  = confusion_matrix(y_test, yp, labels=CLASSES)
    print(f"  {name:<25}: {accs[name]:.4f} ({accs[name]:.2%})")

print("\nRelatório detalhado — TS Ordem 1 (WLS):")
print(classification_report(y_test, y_ts_te,
      target_names=[f'Cls {c}' for c in CLASSES], zero_division=0))

# Matrizes de confusão
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, (name, yp) in zip(axes.flatten(), RESULTS.items()):
    cm = confusion_matrix(y_test, yp, labels=CLASSES)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=CLASSES, yticklabels=CLASSES,
                linewidths=0.5, cbar=False)
    ax.set_title(f'{name}\nAcurácia: {accs[name]:.2%}', fontsize=10)
    ax.set_xlabel('Predita'); ax.set_ylabel('Real')
plt.suptitle('Matrizes de Confusão – Conjunto de Teste (20%)', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/confusion_matrices.png', dpi=150)
plt.close()

# Comparativo de acurácia
fig, ax = plt.subplots(figsize=(9, 4.5))
names = list(RESULTS.keys())
vals  = [accs[n] for n in names]
bars  = ax.bar(names, vals,
               color=['#4878d0', '#ee854a', '#6acc65', '#d65f5f'],
               edgecolor='white', width=0.55, zorder=3)
ax.set_ylim(0, 1.1)
ax.set_ylabel('Acurácia', fontsize=11)
ax.set_title('Comparativo de Acurácia – Conjunto de Teste (20%)', fontsize=12)
ax.axhline(0.25, color='gray', ls=':', lw=1.5,
           label='Baseline aleatório (25%)', zorder=2)
ax.grid(axis='y', alpha=0.3, zorder=0)
ax.legend(fontsize=9)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025,
            f'{v:.2%}', ha='center', fontsize=10, fontweight='bold')
plt.xticks(rotation=10, ha='right')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/comparativo_acuracia.png', dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────
# 10. SENSIBILIDADE AO PARÂMETRO m
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("9. SENSIBILIDADE AO PARÂMETRO m")
print("=" * 62)

m_vals      = [1.1, 1.5, 2.0, 2.5, 3.0]
sil_m, fpc_m, acc_m = [], [], []

for mv in m_vals:
    c_, u_, _, _, _, _, fp_ = fuzz.cluster.cmeans(
        X_train.T, c=N_CLUSTERS, m=mv, error=1e-5, maxiter=1000, seed=SEED)
    lbl_ = np.argmax(u_, axis=0)
    sil_m.append(silhouette_score(X_train, lbl_))
    fpc_m.append(fp_)
    # TS ordem 1 com este m
    ts_m = TakagiSugenoOrdem1(c_, optimal_map(lbl_, y_train, N_CLUSTERS, CLASSES),
                               feature_cols, scaler)
    ts_m.fit(X_train, y_train, CLASSES)
    # Sobrescrever predict com m correto
    def predict_m(X, centers=c_, mv=mv, W_list=ts_m.W_list, classes=CLASSES):
        _, u, _, _, _, _ = fuzz.cluster.cmeans_predict(
            X.T, centers, m=mv, error=1e-5, maxiter=1000)
        U = u.T
        X_aug = np.hstack([X, np.ones((len(X), 1))])
        scores = np.zeros((len(X), len(classes)))
        for i in range(len(centers)):
            scores += U[:, i:i+1] * (X_aug @ W_list[i])
        return np.array([classes[np.argmax(scores[j])] for j in range(len(X))])
    yp_ = predict_m(X_test)
    acc_m.append(accuracy_score(y_test, yp_))
    print(f"  m={mv:.1f}: Sil={sil_m[-1]:.4f}  FPC={fpc_m[-1]:.4f}  Acc={acc_m[-1]:.4f}")

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(m_vals, fpc_m, 'bo-', lw=2, ms=7, label='FPC')
ax1.set_xlabel('Parâmetro m'); ax1.set_ylabel('FPC', color='b')
ax1.tick_params(axis='y', labelcolor='b')
ax2 = ax1.twinx()
ax2.plot(m_vals, acc_m, 'rs-', lw=2, ms=7, label='Acurácia TS')
ax2.axvline(2.0, color='gray', ls='--', lw=1.2, label='m=2.0 adotado')
ax2.set_ylabel('Acurácia TS (Teste)', color='r')
ax2.tick_params(axis='y', labelcolor='r')
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, fontsize=9, loc='center right')
plt.title('Sensibilidade do Parâmetro m – TS Ordem 1')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/sensibilidade_m.png', dpi=150)
plt.close()

# ─────────────────────────────────────────────────────────────
# 11. RESUMO FINAL
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 62)
print("RESUMO FINAL")
print("=" * 62)

df_sum = pd.DataFrame({
    'Método':       ['K-Means (hard)', 'FCM (hard)', 'GMM (hard)', 'TS Ordem 1 (WLS)'],
    'Silhouette':   [round(sil_km,4), round(sil_fcm,4), round(sil_gmm,4), '—'],
    'DB Index':     [round(db_km,4),  round(db_fcm,4),  round(db_gmm,4),  '—'],
    'FPC':          ['—', round(fpc,4), '—', '—'],
    'Pureza':       [round(pur_km,4), round(pur_fcm,4), round(pur_gmm,4), '—'],
    'Acurácia (%)': [f"{accs['K-Means (hard)']:.2%}",
                     f"{accs['FCM (hard)']:.2%}",
                     f"{accs['GMM (hard)']:.2%}",
                     f"{accs['TS Ordem 1 (WLS)']:.2%}"],
})
print(df_sum.to_string(index=False))
df_sum.to_csv(f'{OUT_DIR}/metricas_resumo.csv', index=False)
print(f"\n✅ Concluído. Arquivos em ./{OUT_DIR}/")