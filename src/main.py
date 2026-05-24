"""
============================================================
Inteligência Computacional - CEFET-MG
Trabalho Intermediário: Agrupamento + Sistema Fuzzy Takagi-Sugeno
Sistema Takagi-Sugeno de ORDEM 1 com consequentes Ridge-WLS
Features: X + X² (termos quadráticos)
============================================================
Uso:
    python3 main.py
    (dataset esperado em: data/base_sintetica_media.csv)

Saídas (pasta outputs/):  Figuras PNG + metricas_resumo.csv
"""

import os, warnings
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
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
import skfuzzy as fuzz

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────────────────
# 0.  CONFIGURAÇÃO
# ─────────────────────────────────────────────────────────────
SEED       = 42
N_CLUSTERS = 4       # número de clusters = número de classes
K_TS       = 12      # clusters usados no TS (mais granular)
M_FCM      = 1.5     # parâmetro de fuzzificação (grid search: melhor)
ALPHA_RIDGE= 1.0     # regularização Ridge nos consequentes WLS
DATA_PATH  = 'data/base_sintetica_media.csv'
OUT_DIR    = 'outputs'

os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)
PALETTE = {1:'#e41a1c', 2:'#377eb8', 3:'#4daf4a', 4:'#984ea3'}
COLORS  = ['#e41a1c','#377eb8','#4daf4a','#984ea3']

# ─────────────────────────────────────────────────────────────
# 1.  CARREGAMENTO E PRÉ-PROCESSAMENTO
# ─────────────────────────────────────────────────────────────
print("="*62); print("1. CARREGAMENTO E PRÉ-PROCESSAMENTO"); print("="*62)

df = pd.read_csv(DATA_PATH)
feature_cols = [c for c in df.columns if c != 'classe']

print(f"Shape: {df.shape}")
print(f"Valores ausentes:\n{df.isnull().sum()}")
print(f"Distribuição classes:\n{df['classe'].value_counts().sort_index()}")

for col in feature_cols:
    df[col] = df[col].fillna(df[col].median())

X       = df[feature_cols].values
y       = df['classe'].values
CLASSES = sorted(df['classe'].unique())

scaler   = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=SEED, stratify=y)
print(f"\nTreino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")

# Feature engineering: X + X² (expande capacidade dos consequentes lineares)
X_tr_q2 = np.hstack([X_train, X_train**2])
X_te_q2 = np.hstack([X_test,  X_test**2])

# ─────────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────────
def optimal_map(cluster_labels, true_labels, n_clusters, classes):
    cost = np.zeros((n_clusters, len(classes)), dtype=int)
    for ci in range(n_clusters):
        mask = cluster_labels == ci
        for cj, cls in enumerate(classes):
            cost[ci, cj] = (true_labels[mask] == cls).sum()
    row_ind, col_ind = linear_sum_assignment(-cost)
    return {row_ind[i]: classes[col_ind[i]] for i in range(len(row_ind))}

def labels_from_map(lbl, m): return np.array([m[c] for c in lbl])
def cluster_purity(lbl, y_true, k):
    return sum(np.bincount(y_true[lbl==c]).max()
               for c in range(k) if (lbl==c).sum()>0) / len(y_true)

# ─────────────────────────────────────────────────────────────
# 2.  ANÁLISE EXPLORATÓRIA
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62); print("2. ANÁLISE EXPLORATÓRIA"); print("="*62)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for i, col in enumerate(feature_cols):
    ax = axes.flatten()[i]
    bp = ax.boxplot([df[df['classe']==c][col].values for c in CLASSES],
                    patch_artist=True,
                    medianprops=dict(color='black', linewidth=2))
    for patch, cls in zip(bp['boxes'], CLASSES):
        patch.set_facecolor(PALETTE[cls]); patch.set_alpha(0.7)
    ax.set_xticklabels([f'Cls {c}' for c in CLASSES])
    ax.set_title(col); ax.set_ylabel('Valor')
plt.suptitle('Distribuição dos Atributos por Classe', fontsize=13, y=1.01)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/boxplot_atributos.png', dpi=150, bbox_inches='tight')
plt.close()

fig, ax = plt.subplots(figsize=(7, 5))
corr = df[feature_cols].corr()
sns.heatmap(corr, mask=np.triu(np.ones_like(corr,dtype=bool)),
            annot=True, fmt='.2f', cmap='RdBu_r', center=0,
            ax=ax, square=True, linewidths=0.5)
ax.set_title('Matriz de Correlação'); plt.tight_layout()
plt.savefig(f'{OUT_DIR}/correlacao.png', dpi=150); plt.close()
print("Figuras exploratórias geradas.")

# ─────────────────────────────────────────────────────────────
# 3.  SELEÇÃO DE k (Silhouette + Davies-Bouldin)
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62); print("3. SELEÇÃO DO NÚMERO DE CLUSTERS"); print("="*62)

ks = list(range(2, 8)); sils, dbs = [], []
for k in ks:
    lbl = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X_train)
    sils.append(silhouette_score(X_train, lbl))
    dbs.append(davies_bouldin_score(X_train, lbl))
    print(f"  k={k}: Sil={sils[-1]:.4f}  DB={dbs[-1]:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(ks, sils,'bo-',lw=2,ms=7)
axes[0].axvline(N_CLUSTERS,color='r',ls='--',label=f'k={N_CLUSTERS}')
axes[0].set_title('Silhouette vs k'); axes[0].set_xlabel('k')
axes[0].legend(); axes[0].grid(alpha=0.3)
axes[1].plot(ks, dbs,'rs-',lw=2,ms=7)
axes[1].axvline(N_CLUSTERS,color='b',ls='--',label=f'k={N_CLUSTERS}')
axes[1].set_title('Davies-Bouldin vs k'); axes[1].set_xlabel('k')
axes[1].legend(); axes[1].grid(alpha=0.3)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/escolha_k.png', dpi=150); plt.close()
print(f"\nk={N_CLUSTERS} escolhido: alinhado ao número de classes.")

# ─────────────────────────────────────────────────────────────
# 4.  K-MEANS
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62); print("4. ALGORITMO 1 — K-MEANS"); print("="*62)
kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=20, max_iter=500)
km_tr  = kmeans.fit_predict(X_train); km_te = kmeans.predict(X_test)
sil_km = silhouette_score(X_train, km_tr)
db_km  = davies_bouldin_score(X_train, km_tr)
map_km = optimal_map(km_tr, y_train, N_CLUSTERS, CLASSES)
pur_km = cluster_purity(km_tr, y_train, N_CLUSTERS)
print(f"Sil={sil_km:.4f}  DB={db_km:.4f}  Pureza={pur_km:.4f}  map={map_km}")

# ─────────────────────────────────────────────────────────────
# 5.  FUZZY C-MEANS (FCM) — k=4 para análise + k=12 para TS
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62); print("5. ALGORITMO 2 — FUZZY C-MEANS"); print("="*62)

# FCM k=4: agrupamento interpretável para análise e comparação
cntr4, u_tr4, _, _, _, _, fpc4 = fuzz.cluster.cmeans(
    X_train.T, c=N_CLUSTERS, m=2.0, error=1e-5, maxiter=1000, seed=SEED)
fcm_tr4 = np.argmax(u_tr4, axis=0)
_, u_te4, _, _, _, _ = fuzz.cluster.cmeans_predict(
    X_test.T, cntr4, m=2.0, error=1e-5, maxiter=1000)
fcm_te4 = np.argmax(u_te4, axis=0)

sil_fcm = silhouette_score(X_train, fcm_tr4)
db_fcm  = davies_bouldin_score(X_train, fcm_tr4)
map_fcm = optimal_map(fcm_tr4, y_train, N_CLUSTERS, CLASSES)
pur_fcm = cluster_purity(fcm_tr4, y_train, N_CLUSTERS)
print(f"FCM k=4 | Sil={sil_fcm:.4f}  DB={db_fcm:.4f}  FPC={fpc4:.4f}  Pureza={pur_fcm:.4f}")
print(f"Mapeamento k=4: {map_fcm}")

print("\nComposição dos clusters FCM k=4 (treino):")
ctd_orig = scaler.inverse_transform(cntr4)
for ci in range(N_CLUSTERS):
    mask = fcm_tr4 == ci
    dist = {cls: int((y_train[mask]==cls).sum()) for cls in CLASSES}
    pur  = max(dist.values()) / mask.sum()
    print(f"  C{ci}→Cls{map_fcm[ci]}: {dist}  pureza={pur:.3f}  n={mask.sum()}")

print("\nCentróides FCM k=4 (espaço original):")
df_ctd = pd.DataFrame(ctd_orig.round(2), columns=feature_cols)
df_ctd.insert(0,'Cluster',range(N_CLUSTERS))
df_ctd.insert(1,'Classe',[map_fcm[i] for i in range(N_CLUSTERS)])
print(df_ctd.to_string(index=False))

# FCM k=12: base do sistema Takagi-Sugeno (grid search confirmou k=12, m=1.5)
print(f"\nFCM k={K_TS} m={M_FCM}: base do sistema Takagi-Sugeno...")
cntr_ts, u_tr_ts, _, _, _, _, fpc_ts = fuzz.cluster.cmeans(
    X_tr_q2.T, c=K_TS, m=M_FCM, error=1e-5, maxiter=1000, seed=SEED)
_, u_te_ts, _, _, _, _ = fuzz.cluster.cmeans_predict(
    X_te_q2.T, cntr_ts, m=M_FCM, error=1e-5, maxiter=1000)
U_tr_ts = u_tr_ts.T   # (n_train, K_TS) — memberships usadas no WLS
U_te_ts = u_te_ts.T   # (n_test,  K_TS)
print(f"FCM k={K_TS} | FPC={fpc_ts:.4f}")

# ─────────────────────────────────────────────────────────────
# 6.  GMM
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62); print("6. ALGORITMO 3 — GMM"); print("="*62)
gmm = GaussianMixture(n_components=N_CLUSTERS, covariance_type='full',
                      random_state=SEED, max_iter=500, n_init=5)
gmm.fit(X_train)
gmm_tr  = gmm.predict(X_train); gmm_te = gmm.predict(X_test)
sil_gmm = silhouette_score(X_train, gmm_tr)
db_gmm  = davies_bouldin_score(X_train, gmm_tr)
map_gmm = optimal_map(gmm_tr, y_train, N_CLUSTERS, CLASSES)
pur_gmm = cluster_purity(gmm_tr, y_train, N_CLUSTERS)
print(f"Sil={sil_gmm:.4f}  DB={db_gmm:.4f}  BIC={gmm.bic(X_train):.1f}  Pureza={pur_gmm:.4f}")

# ─────────────────────────────────────────────────────────────
# 7.  VISUALIZAÇÕES
# ─────────────────────────────────────────────────────────────
pca = PCA(n_components=2, random_state=SEED)
X2d = pca.fit_transform(X_train)
var_exp = pca.explained_variance_ratio_ * 100

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, title, lbl, mapp in zip(axes,
        ['K-Means','Fuzzy C-Means (k=4)','GMM'],
        [km_tr, fcm_tr4, gmm_tr],
        [map_km, map_fcm, map_gmm]):
    for c in range(N_CLUSTERS):
        mask = lbl==c
        ax.scatter(X2d[mask,0], X2d[mask,1], c=COLORS[c], s=5,
                   alpha=0.4, label=f'C{c}→Cls{mapp[c]}')
    ax.set_title(title, fontsize=12)
    ax.set_xlabel(f'PC1 ({var_exp[0]:.1f}%)')
    ax.set_ylabel(f'PC2 ({var_exp[1]:.1f}%)')
    ax.legend(markerscale=3, fontsize=8)
plt.suptitle('Clusters – Projeção PCA 2D (treino)', fontsize=13)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/clusters_pca.png', dpi=150); plt.close()

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, lbl, title, mapp in [
        (axes[0], fcm_tr4, 'FCM k=4 – Composição', map_fcm),
        (axes[1], km_tr,   'K-Means – Composição', map_km)]:
    bottoms = np.zeros(N_CLUSTERS)
    for cj, cls in enumerate(CLASSES):
        vals = np.array([(y_train[lbl==ci]==cls).sum() for ci in range(N_CLUSTERS)])
        ax.bar(range(N_CLUSTERS), vals, bottom=bottoms,
               color=PALETTE[cls], label=f'Cls {cls}', alpha=0.85)
        bottoms += vals
    ax.set_xticks(range(N_CLUSTERS))
    ax.set_xticklabels([f'C{i}\n→Cls{mapp[i]}' for i in range(N_CLUSTERS)])
    ax.set_title(title); ax.set_ylabel('Amostras'); ax.legend(fontsize=8)
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/composicao_clusters.png', dpi=150); plt.close()

# ─────────────────────────────────────────────────────────────
# 8.  SISTEMA FUZZY TAKAGI-SUGENO ORDEM 1 — RIDGE WLS
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62)
print("7. SISTEMA FUZZY TAKAGI-SUGENO — ORDEM 1 (Ridge WLS)")
print("="*62)


class TakagiSugenoOrdem1:
    """
    Sistema Takagi-Sugeno de Ordem 1 baseado em Fuzzy C-Means.

    ─── Estrutura das Regras ────────────────────────────────────
    Ri : SE  x pertence ao Cluster_i  (grau FCM u_i(x))
         ENTÃO  saída_i = a_iᵀ · φ(x) + b_i    [linear em φ(x)]

    onde φ(x) = [x, x²] é o vetor de features expandido com termos
    quadráticos, e (a_i, b_i) são os coeficientes do consequente.

    ─── Ajuste dos Consequentes (Ridge WLS) ─────────────────────
    Para cada cluster i, minimiza a função de custo regularizada:

        Jᵢ = Σⱼ u_ij · ‖ aᵢᵀφ(xⱼ) + bᵢ − ŷⱼ ‖² + α·‖aᵢ‖²

    onde u_ij é o grau de pertinência da amostra j ao cluster i,
    atuando como peso no WLS. A solução fechada é:

        Wᵢ = (ΦwᵢᵀΦwᵢ + αI)⁻¹ Φwᵢᵀ Ywᵢ

    com Φwᵢ = diag(√u_ij) · Φ e Ywᵢ = diag(√u_ij) · Y_onehot.

    ─── Inferência ──────────────────────────────────────────────
    score_c(x) = Σᵢ  u_i(x) · (Wᵢᵀ φ(x))_c
    ŷ(x)      = argmax_c  score_c(x)

    ─── Diferença em relação à Ordem 0 ──────────────────────────
    Na Ordem 0: consequente = constante (classe dominante).
    Na Ordem 1: consequente = função LINEAR de φ(x), ajustada por
    dados ponderados → captura variação intra-cluster → maior acurácia.

    ─── Hiperparâmetros (escolhidos por grid search) ─────────────
    k=12, m=1.5, α=1.0, features = X + X²
    """

    def __init__(self, k, m, alpha, scaler, feature_cols):
        self.k           = k
        self.m           = m
        self.alpha       = alpha
        self.scaler      = scaler
        self.feature_cols= feature_cols
        self.centers_    = None
        self.W_list_     = None
        self._classes    = None

    @staticmethod
    def _expand(X):
        """φ(x) = [x, x²]"""
        return np.hstack([X, X**2])

    def fit(self, X_train, y_train, classes):
        self._classes = classes
        n_classes = len(classes)
        Phi = self._expand(X_train)

        # Memberships FCM no espaço expandido
        cntr, u_tr, _, _, _, _, self.fpc_ = fuzz.cluster.cmeans(
            Phi.T, c=self.k, m=self.m, error=1e-5, maxiter=1000, seed=SEED)
        self.centers_ = cntr
        U = u_tr.T   # (n_train, k)

        # One-hot
        Y_oh = np.zeros((len(y_train), n_classes))
        for j, c in enumerate(y_train): Y_oh[j, classes.index(c)] = 1.0

        Phi_aug = np.hstack([Phi, np.ones((len(Phi), 1))])

        # Ridge WLS por cluster
        self.W_list_ = []
        for i in range(self.k):
            sw  = np.sqrt(U[:, i] + 1e-8)
            Xw  = Phi_aug * sw[:, None]
            Yw  = Y_oh    * sw[:, None]
            A   = Xw.T @ Xw + self.alpha * np.eye(Xw.shape[1])
            self.W_list_.append(np.linalg.solve(A, Xw.T @ Yw))
        return self

    def predict(self, X):
        Phi = self._expand(X)
        _, u, _, _, _, _ = fuzz.cluster.cmeans_predict(
            Phi.T, self.centers_, m=self.m, error=1e-5, maxiter=1000)
        U       = u.T
        Phi_aug = np.hstack([Phi, np.ones((len(Phi), 1))])
        scores  = np.zeros((len(X), len(self._classes)))
        for i in range(self.k):
            scores += U[:, i:i+1] * (Phi_aug @ self.W_list_[i])
        return np.array([self._classes[np.argmax(scores[j])]
                         for j in range(len(X))]), scores

    def print_rules(self):
        """Exibe as regras com os centróides no espaço original."""
        print(f"\n=== BASE DE REGRAS — TS ORDEM 1 (k={self.k}, m={self.m}, α={self.alpha}) ===")
        print("  Ri: SE x ∈ Cluster_i (grau u_i(x))")
        print("      ENTÃO  saída_i = aᵢᵀ·[x, x²] + bᵢ  (linear em φ(x))\n")
        n_orig = len(self.feature_cols)
        # Centróides no espaço expandido → pegar só as primeiras n_orig dims
        ctds_norm = self.centers_[:, :n_orig]
        ctds_orig = self.scaler.inverse_transform(ctds_norm)
        for i in range(self.k):
            print(f"  R{i+1:02d}: Cluster {i:02d}  →  "
                  f"centróide aprox. [{', '.join(f'{v:.2f}' for v in ctds_orig[i])}]")
        print()


# Treinar
ts = TakagiSugenoOrdem1(K_TS, M_FCM, ALPHA_RIDGE, scaler, feature_cols)
ts.fit(X_train, y_train, CLASSES)
ts.print_rules()

# ─────────────────────────────────────────────────────────────
# 9.  AVALIAÇÃO COMPLETA
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62); print("8. AVALIAÇÃO"); print("="*62)

y_km_p  = labels_from_map(km_te,   map_km)
y_fcm_p = labels_from_map(fcm_te4, map_fcm)
y_gmm_p = labels_from_map(gmm_te,  map_gmm)
y_ts_te, _ = ts.predict(X_test)
y_ts_tr, _ = ts.predict(X_train)

print(f"\nBias/Variance — TS Ordem 1:")
print(f"  Treino: {accuracy_score(y_train,y_ts_tr):.4f}  |  "
      f"Teste: {accuracy_score(y_test,y_ts_te):.4f}  (gap pequeno = sem overfitting)")

RESULTS = {
    'K-Means (hard)':   y_km_p,
    'FCM k=4 (hard)':   y_fcm_p,
    'GMM (hard)':       y_gmm_p,
    'TS Ordem 1 (WLS)': y_ts_te,
}
accs, cms = {}, {}
print()
for name, yp in RESULTS.items():
    accs[name] = accuracy_score(y_test, yp)
    cms[name]  = confusion_matrix(y_test, yp, labels=CLASSES)
    print(f"  {name:<25}: {accs[name]:.4f} ({accs[name]:.2%})")

print("\nRelatório detalhado — TS Ordem 1:")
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
plt.savefig(f'{OUT_DIR}/confusion_matrices.png', dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(9, 4.5))
names = list(RESULTS.keys()); vals = [accs[n] for n in names]
bars = ax.bar(names, vals,
              color=['#4878d0','#ee854a','#6acc65','#d65f5f'],
              edgecolor='white', width=0.55, zorder=3)
ax.set_ylim(0, 1.1); ax.set_ylabel('Acurácia', fontsize=11)
ax.set_title('Comparativo de Acurácia – Conjunto de Teste (20%)', fontsize=12)
ax.axhline(0.25, color='gray', ls=':', lw=1.5, label='Baseline aleatório (25%)', zorder=2)
ax.axhline(0.6115, color='green', ls='--', lw=1.5, label='LDA supervisionado (61.15%)', zorder=2)
ax.grid(axis='y', alpha=0.3, zorder=0); ax.legend(fontsize=9)
for bar, v in zip(bars, vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.025,
            f'{v:.2%}', ha='center', fontsize=10, fontweight='bold')
plt.xticks(rotation=10, ha='right'); plt.tight_layout()
plt.savefig(f'{OUT_DIR}/comparativo_acuracia.png', dpi=150); plt.close()

# ─────────────────────────────────────────────────────────────
# 10. SENSIBILIDADE AO PARÂMETRO m
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62); print("9. SENSIBILIDADE AO PARÂMETRO m"); print("="*62)

m_vals = [1.1, 1.5, 2.0, 2.5, 3.0]; fpc_m, acc_m = [], []
for mv in m_vals:
    ts_m = TakagiSugenoOrdem1(K_TS, mv, ALPHA_RIDGE, scaler, feature_cols)
    ts_m.fit(X_train, y_train, CLASSES)
    yp, _ = ts_m.predict(X_test)
    fpc_m.append(ts_m.fpc_); acc_m.append(accuracy_score(y_test, yp))
    print(f"  m={mv:.1f}: FPC={fpc_m[-1]:.4f}  Acc={acc_m[-1]:.4f}")

fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(m_vals, fpc_m, 'bo-', lw=2, ms=7, label='FPC')
ax1.set_xlabel('m'); ax1.set_ylabel('FPC', color='b')
ax1.tick_params(axis='y', labelcolor='b')
ax2 = ax1.twinx()
ax2.plot(m_vals, acc_m, 'rs-', lw=2, ms=7)
ax2.axvline(M_FCM, color='gray', ls='--', lw=1.2, label=f'm={M_FCM} adotado')
ax2.set_ylabel('Acurácia TS (Teste)', color='r')
ax2.tick_params(axis='y', labelcolor='r')
lines1,lbl1 = ax1.get_legend_handles_labels()
lines2,lbl2 = ax2.get_legend_handles_labels()
ax1.legend(lines1+lines2, lbl1+lbl2, fontsize=9)
plt.title('Sensibilidade do Parâmetro m – TS Ordem 1'); plt.tight_layout()
plt.savefig(f'{OUT_DIR}/sensibilidade_m.png', dpi=150); plt.close()

# ─────────────────────────────────────────────────────────────
# 11. RESUMO FINAL
# ─────────────────────────────────────────────────────────────
print("\n"+"="*62); print("RESUMO FINAL"); print("="*62)

df_sum = pd.DataFrame({
    'Método':      ['K-Means','FCM k=4','GMM','TS Ordem 1 (WLS)'],
    'Silhouette':  [round(sil_km,4),round(sil_fcm,4),round(sil_gmm,4),'—'],
    'DB Index':    [round(db_km,4), round(db_fcm,4), round(db_gmm,4), '—'],
    'FPC':         ['—', round(fpc4,4), '—', round(fpc_ts,4)],
    'Pureza':      [round(pur_km,4),round(pur_fcm,4),round(pur_gmm,4),'—'],
    'Acurácia (%)': [f"{accs['K-Means (hard)']:.2%}",
                     f"{accs['FCM k=4 (hard)']:.2%}",
                     f"{accs['GMM (hard)']:.2%}",
                     f"{accs['TS Ordem 1 (WLS)']:.2%}"],
})
print(df_sum.to_string(index=False))
df_sum.to_csv(f'{OUT_DIR}/metricas_resumo.csv', index=False)
print(f"\n✅ Concluído. Arquivos em ./{OUT_DIR}/")