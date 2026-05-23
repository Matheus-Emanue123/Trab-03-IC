import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (silhouette_score, davies_bouldin_score,
                             accuracy_score, confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from scipy.optimize import linear_sum_assignment
import skfuzzy as fuzz
import os

# ─────────────────────────────────────────────
# 0. CONFIGURAÇÃO
# ─────────────────────────────────────────────
SEED = 42
N_CLUSTERS = 4
DATA_PATH = 'data/base_sintetica_media.csv'
OUT_DIR = 'outputs'
os.makedirs(OUT_DIR, exist_ok=True)
np.random.seed(SEED)

# ─────────────────────────────────────────────
# 1. CARREGAMENTO E PRÉ-PROCESSAMENTO
# ─────────────────────────────────────────────
print("="*60)
print("1. PRÉ-PROCESSAMENTO")
print("="*60)

df = pd.read_csv(DATA_PATH)
feature_cols = [c for c in df.columns if c != 'classe']

for col in feature_cols:
    df[col] = df[col].fillna(df[col].median())

X = df[feature_cols].values
y = df['classe'].values
CLASSES = sorted(df['classe'].unique())

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.20, random_state=SEED, stratify=y
)
print(f"Treino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")

# ─────────────────────────────────────────────
# HELPER: atribuição ótima cluster→classe 
# ─────────────────────────────────────────────
def optimal_map(cluster_labels, true_labels, n_clusters, classes):
    n_cls = len(classes)
    cost = np.zeros((n_clusters, n_cls), dtype=int)
    for ci in range(n_clusters):
        mask = cluster_labels == ci
        for cj, cls in enumerate(classes):
            cost[ci, cj] = (true_labels[mask] == cls).sum()
    row_ind, col_ind = linear_sum_assignment(-cost)
    return {row_ind[i]: classes[col_ind[i]] for i in range(len(row_ind))}

# ─────────────────────────────────────────────
# ESCOLHA DE K
# ─────────────────────────────────────────────
ks = list(range(2, 8))
sils, dbs = [], []
for k in ks:
    lbl = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X_train)
    sils.append(silhouette_score(X_train, lbl))
    dbs.append(davies_bouldin_score(X_train, lbl))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].plot(ks, sils, 'bo-'); axes[0].axvline(N_CLUSTERS, color='r', ls='--', label=f'k={N_CLUSTERS}')
axes[0].set_title('Silhouette vs k'); axes[0].set_xlabel('k'); axes[0].legend()
axes[1].plot(ks, dbs,  'rs-'); axes[1].axvline(N_CLUSTERS, color='b', ls='--', label=f'k={N_CLUSTERS}')
axes[1].set_title('Davies-Bouldin vs k'); axes[1].set_xlabel('k'); axes[1].legend()
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/escolha_k.png', dpi=150); plt.close()

# ─────────────────────────────────────────────
# 2. K-MEANS
# ─────────────────────────────────────────────
print("\n"+"="*60+"\n2. K-MEANS\n"+"="*60)
kmeans   = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=20, max_iter=500)
km_tr    = kmeans.fit_predict(X_train)
km_te    = kmeans.predict(X_test)
sil_km   = silhouette_score(X_train, km_tr)
db_km    = davies_bouldin_score(X_train, km_tr)
map_km   = optimal_map(km_tr, y_train, N_CLUSTERS, CLASSES)
print(f"Silhouette={sil_km:.4f}  DB={db_km:.4f}  map={map_km}")

# ─────────────────────────────────────────────
# 3. FUZZY C-MEANS
# ─────────────────────────────────────────────
print("\n"+"="*60+"\n3. FUZZY C-MEANS\n"+"="*60)
cntr, u_tr, _, _, _, _, fpc = fuzz.cluster.cmeans(
    X_train.T, c=N_CLUSTERS, m=2.0, error=1e-5, maxiter=1000, seed=SEED
)
fcm_tr   = np.argmax(u_tr, axis=0)
_, u_te, _, _, _, _ = fuzz.cluster.cmeans_predict(X_test.T, cntr, m=2.0, error=1e-5, maxiter=1000)
fcm_te   = np.argmax(u_te, axis=0)
sil_fcm  = silhouette_score(X_train, fcm_tr)
db_fcm   = davies_bouldin_score(X_train, fcm_tr)
map_fcm  = optimal_map(fcm_tr, y_train, N_CLUSTERS, CLASSES)
print(f"Silhouette={sil_fcm:.4f}  DB={db_fcm:.4f}  FPC={fpc:.4f}  map={map_fcm}")

# ─────────────────────────────────────────────
# 4. GMM
# ─────────────────────────────────────────────
print("\n"+"="*60+"\n4. GMM\n"+"="*60)
gmm      = GaussianMixture(n_components=N_CLUSTERS, covariance_type='full',
                           random_state=SEED, max_iter=500, n_init=5)
gmm.fit(X_train)
gmm_tr   = gmm.predict(X_train)
gmm_te   = gmm.predict(X_test)
sil_gmm  = silhouette_score(X_train, gmm_tr)
db_gmm   = davies_bouldin_score(X_train, gmm_tr)
map_gmm  = optimal_map(gmm_tr, y_train, N_CLUSTERS, CLASSES)
print(f"Silhouette={sil_gmm:.4f}  DB={db_gmm:.4f}  BIC={gmm.bic(X_train):.1f}  map={map_gmm}")

# ─────────────────────────────────────────────
# VISUALIZAÇÃO PCA
# ─────────────────────────────────────────────
from sklearn.decomposition import PCA
pca = PCA(n_components=2, random_state=SEED)
X2d = pca.fit_transform(X_train)
colors = ['#e41a1c','#377eb8','#4daf4a','#984ea3']

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for ax, title, lbl in zip(axes, ['K-Means','Fuzzy C-Means','GMM'], [km_tr, fcm_tr, gmm_tr]):
    for c in range(N_CLUSTERS):
        mask = lbl == c
        ax.scatter(X2d[mask,0], X2d[mask,1], c=colors[c], s=6, alpha=0.45, label=f'C{c}')
    ax.set_title(title); ax.set_xlabel('PC1'); ax.set_ylabel('PC2')
    ax.legend(markerscale=2, fontsize=8)
plt.suptitle('Clusters – projeção PCA 2D (treino)', fontsize=13)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/clusters_pca.png', dpi=150); plt.close()

# ─────────────────────────────────────────────
# EXPLORATÓRIA
# ─────────────────────────────────────────────
palette = {1:'#e41a1c',2:'#377eb8',3:'#4daf4a',4:'#984ea3'}
fig, axes = plt.subplots(2, 3, figsize=(14, 8))
axes = axes.flatten()
for i, col in enumerate(feature_cols):
    for cls in CLASSES:
        sns.kdeplot(df[df['classe']==cls][col], ax=axes[i], label=f'Cls {cls}', color=palette[cls])
    axes[i].set_title(col); axes[i].legend(fontsize=7)
plt.suptitle('Distribuição dos Atributos por Classe', fontsize=13)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/distribuicao_atributos.png', dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(8,6))
sns.heatmap(df[feature_cols].corr(), annot=True, fmt='.2f', cmap='coolwarm', ax=ax)
ax.set_title('Matriz de Correlação dos Atributos')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/correlacao.png', dpi=150); plt.close()

# ─────────────────────────────────────────────
# 5. TAKAGI-SUGENO (baseado em FCM)
# ─────────────────────────────────────────────
print("\n"+"="*60+"\n5. TAKAGI-SUGENO\n"+"="*60)

class TakagiSugenoFCM:
    """
    Sistema Takagi-Sugeno de ordem zero derivado do FCM.
    Regra Ri: SE x pertence ao Cluster_i (grau FCM u_i)
              ENTÃO y_i = constante (classe dominante do cluster)
    Saída: y = Σ(u_i * y_i) / Σ(u_i)
    """
    def __init__(self, centers, cluster_class_map, m=2.0):
        self.centers = centers
        self.cmap = cluster_class_map
        self.m = m
        self.n = centers.shape[0]
        self.C = np.array([cluster_class_map[i] for i in range(self.n)], dtype=float)

    def _u(self, X):
        _, u, _, _, _, _ = fuzz.cluster.cmeans_predict(
            X.T, self.centers, m=self.m, error=1e-5, maxiter=1000)
        return u   # (n_clusters, n_samples)

    def predict(self, X):
        u = self._u(X)  # Matriz de pertinência (n_clusters, n_samples)
        n_samples = X.shape[0]
        
        # Linhas: classes de 1 a 4 | Colunas: amostras
        class_scores = np.zeros((len(CLASSES), n_samples))
        
        for idx_cluster in range(self.n):
            assigned_class = self.cmap[idx_cluster]
            class_idx = CLASSES.index(assigned_class)
            
            # O grau de ativação da regra acumula diretamente para a classe que o cluster representa
            class_scores[class_idx, :] += u[idx_cluster, :]
            
        # A classe predita final será aquela que obteve a maior soma de pertinência (voto fuzzy majoritário)
        y_hat = np.array([CLASSES[np.argmax(class_scores[:, i])] for i in range(n_samples)])
        
        # Retorna os rótulos finais e os scores (para fins de análise de confiança se necessário)
        return y_hat, class_scores

    def print_rules(self):
        print("\n=== BASE DE REGRAS FUZZY TAKAGI-SUGENO ===")
        print("  Ri: SE x pertence ao Cluster_i (grau u_i(x))")
        print("      ENTÃO saída_i = classe_i (constante)\n")
        for i in range(self.n):
            ctd = scaler.inverse_transform(self.centers[i:i+1])[0]
            print(f"  R{i+1}: Cluster {i} → Classe {self.cmap[i]}")
            ctd_str = "  |  ".join([f"{f}: {v:.2f}" for f, v in zip(feature_cols, ctd)])
            print(f"        Centróide: [{ctd_str}]")

ts = TakagiSugenoFCM(cntr, map_fcm, m=2.0)
ts.print_rules()

# ─────────────────────────────────────────────
# 6. AVALIAÇÃO
# ─────────────────────────────────────────────
print("\n"+"="*60+"\n6. AVALIAÇÃO\n"+"="*60)

def lmap(cl, m): return np.array([m[c] for c in cl])

y_km_p   = lmap(km_te,  map_km)
y_fcm_p  = lmap(fcm_te, map_fcm)
y_gmm_p  = lmap(gmm_te, map_gmm)
y_ts_p, y_ts_c = ts.predict(X_test)

accs = {}
cms  = {}
for name, yp in [('K-Means',y_km_p),('FCM',y_fcm_p),('GMM',y_gmm_p),('Takagi-Sugeno',y_ts_p)]:
    accs[name] = accuracy_score(y_test, yp)
    cms[name]  = confusion_matrix(y_test, yp, labels=CLASSES)
    print(f"{name}: Acurácia = {accs[name]:.4f}")

print("\nRelatório detalhado – Takagi-Sugeno:")
print(classification_report(y_test, y_ts_p, target_names=[f'Cls {c}' for c in CLASSES]))

# Plot confusão 4 subplots
fig, axes = plt.subplots(2, 2, figsize=(12, 10))
for ax, (name, cm) in zip(axes.flatten(), cms.items()):
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=CLASSES, yticklabels=CLASSES)
    ax.set_title(f'{name}\nAcurácia: {accs[name]:.2%}')
    ax.set_xlabel('Predito'); ax.set_ylabel('Real')
plt.suptitle('Matrizes de Confusão – Teste (20%)', fontsize=14)
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/confusion_matrices.png', dpi=150); plt.close()

# Comparativo acurácia
fig, ax = plt.subplots(figsize=(8, 4))
methods_names = ['K-Means\n(hard)', 'FCM\n(hard)', 'GMM\n(hard)', 'Takagi-Sugeno\n(FCM-WA)']
acc_vals = list(accs.values())
bars = ax.bar(methods_names, acc_vals,
              color=['#4878d0','#ee854a','#6acc65','#d65f5f'],
              edgecolor='white', width=0.5)
ax.set_ylim(0, 1.1); ax.set_ylabel('Acurácia')
ax.set_title('Comparativo de Acurácia – Conjunto de Teste')
ax.axhline(0.25, color='gray', ls=':', label='Baseline aleatório')
ax.legend()
for bar, v in zip(bars, acc_vals):
    ax.text(bar.get_x()+bar.get_width()/2, v+0.02,
            f'{v:.2%}', ha='center', fontsize=10, fontweight='bold')
plt.tight_layout(); plt.savefig(f'{OUT_DIR}/comparativo_acuracia.png', dpi=150); plt.close()

# ─────────────────────────────────────────────
# 7. RESUMO FINAL
# ─────────────────────────────────────────────
print("\n"+"="*60)
print("RESUMO FINAL")
print("="*60)
summary = {
    'Método':       ['K-Means', 'FCM', 'GMM', 'Takagi-Sugeno (FCM-WA)'],
    'Silhouette':   [round(sil_km,4), round(sil_fcm,4), round(sil_gmm,4), '—'],
    'DB Index':     [round(db_km,4),  round(db_fcm,4),  round(db_gmm,4),  '—'],
    'Acurácia':     [round(accs['K-Means'],4), round(accs['FCM'],4),
                     round(accs['GMM'],4),      round(accs['Takagi-Sugeno'],4)],
}
df_sum = pd.DataFrame(summary)
print(df_sum.to_string(index=False))
df_sum.to_csv(f'{OUT_DIR}/metricas_resumo.csv', index=False)
print("\n✅ Concluído. Outputs em:", OUT_DIR)

# ─────────────────────────────────────────────
# 8. TESTE DE SENSIBILIDADE (m) E AVALIAÇÃO NO TREINO
# ─────────────────────────────────────────────
print("\n"+"="*60+"\n8. ANÁLISE ADICIONAL: SENSIBILIDADE E TREINO\n"+"="*60)

# Avaliação do TS no Treino (Bias/Variance)
y_ts_tr_p, _ = ts.predict(X_train)
acc_ts_tr = accuracy_score(y_train, y_ts_tr_p)
print(f"Acurácia Takagi-Sugeno (Treino): {acc_ts_tr:.4f}")
print(f"Acurácia Takagi-Sugeno (Teste):  {accs['Takagi-Sugeno']:.4f}")
print("-> Diferenças pequenas indicam que o erro vem da sobreposição dos dados (underfitting), não de overfitting.")

# Sensibilidade do parâmetro m (Fuzzy C-Means)
m_values = [1.2, 1.5, 2.0, 2.5, 3.0]
fpc_values = []
ts_accs = []

for m_val in m_values:
    # Clusterização FCM com novo m
    cntr_m, u_tr_m, _, _, _, _, fpc_m = fuzz.cluster.cmeans(
        X_train.T, c=N_CLUSTERS, m=m_val, error=1e-5, maxiter=1000, seed=SEED
    )
    fpc_values.append(fpc_m)
    fcm_tr_m = np.argmax(u_tr_m, axis=0)
    map_fcm_m = optimal_map(fcm_tr_m, y_train, N_CLUSTERS, CLASSES)

    # Instancia a classe usando o novo m e avalia no teste
    ts_sensibilidade = TakagiSugenoFCM(cntr_m, map_fcm_m, m=m_val)
    y_ts_m_p, _ = ts_sensibilidade.predict(X_test)
    
    ts_accs.append(accuracy_score(y_test, y_ts_m_p))

# Plot Sensibilidade
fig, ax1 = plt.subplots(figsize=(7, 4))
ax1.plot(m_values, fpc_values, 'bo-', label='FPC')
ax1.set_xlabel('Parâmetro m')
ax1.set_ylabel('FPC (Fuzzy Partition Coefficient)', color='b')
ax1.tick_params(axis='y', labelcolor='b')

ax2 = ax1.twinx()
ax2.plot(m_values, ts_accs, 'rs-', label='Acurácia TS')
ax2.set_ylabel('Acurácia TS (Teste)', color='r')
ax2.tick_params(axis='y', labelcolor='r')

plt.title('Sensibilidade do Parâmetro m no FCM')
plt.tight_layout()
plt.savefig(f'{OUT_DIR}/sensibilidade_m.png', dpi=150)
plt.close()
print(f"Gráfico de sensibilidade do parâmetro m salvo em '{OUT_DIR}/sensibilidade_m.png'")