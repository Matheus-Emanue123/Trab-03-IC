import warnings

import numpy as np
import pandas as pd
import skfuzzy as fuzz
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, davies_bouldin_score, silhouette_score
from sklearn.mixture import GaussianMixture

from src.config import ALPHA_RIDGE, COLORS, DATA_PATH, K_TS, M_FCM, N_CLUSTERS, OUT_DIR, PALETTE, SEED
from src.dados import preparar_dados
from src.graficos import (
    plot_comparativo_acuracia,
    plot_composicao_clusters,
    plot_clusters_pca,
    plot_escolha_k,
    plot_exploratorio,
    plot_matrizes_confusao,
    plot_sensibilidade_m,
)
from src.metricas import cluster_purity, labels_from_map, optimal_map
from src.modelo_ts import TakagiSugenoOrdem1


def main():
    warnings.filterwarnings("ignore")
    np.random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 62)
    print("1. CARREGAMENTO E PRÉ-PROCESSAMENTO")
    print("=" * 62)

    dados = preparar_dados(DATA_PATH, SEED)
    df = dados["df"]
    feature_cols = dados["feature_cols"]
    classes = dados["classes"]
    scaler = dados["scaler"]
    X_train = dados["X_train"]
    X_test = dados["X_test"]
    y_train = dados["y_train"]
    y_test = dados["y_test"]
    X_tr_q2 = dados["X_tr_q2"]
    X_te_q2 = dados["X_te_q2"]

    print(f"Shape: {df.shape}")
    print(f"Valores ausentes:\n{df.isnull().sum()}")
    print(f"Distribuição classes:\n{df['classe'].value_counts().sort_index()}")
    print(f"\nTreino: {X_train.shape[0]} | Teste: {X_test.shape[0]}")

    plot_exploratorio(df, feature_cols, classes, PALETTE, OUT_DIR)
    print("Figuras exploratórias geradas.")

    print("\n" + "=" * 62)
    print("3. SELEÇÃO DO NÚMERO DE CLUSTERS")
    print("=" * 62)

    ks = list(range(2, 8))
    sils, dbs = [], []
    for k in ks:
        lbl = KMeans(n_clusters=k, random_state=SEED, n_init=10).fit_predict(X_train)
        sils.append(silhouette_score(X_train, lbl))
        dbs.append(davies_bouldin_score(X_train, lbl))
        print(f"  k={k}: Sil={sils[-1]:.4f}  DB={dbs[-1]:.4f}")

    plot_escolha_k(ks, sils, dbs, N_CLUSTERS, OUT_DIR)
    print(f"\nk={N_CLUSTERS} escolhido: alinhado ao número de classes.")

    print("\n" + "=" * 62)
    print("4. ALGORITMO 1 — K-MEANS")
    print("=" * 62)

    kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=SEED, n_init=20, max_iter=500)
    km_tr = kmeans.fit_predict(X_train)
    km_te = kmeans.predict(X_test)
    sil_km = silhouette_score(X_train, km_tr)
    db_km = davies_bouldin_score(X_train, km_tr)
    map_km = optimal_map(km_tr, y_train, N_CLUSTERS, classes)
    pur_km = cluster_purity(km_tr, y_train, N_CLUSTERS)
    print(f"Sil={sil_km:.4f}  DB={db_km:.4f}  Pureza={pur_km:.4f}  map={map_km}")

    print("\n" + "=" * 62)
    print("5. ALGORITMO 2 — FUZZY C-MEANS")
    print("=" * 62)

    cntr4, u_tr4, _, _, _, _, fpc4 = fuzz.cluster.cmeans(
        X_train.T, c=N_CLUSTERS, m=2.0, error=1e-5, maxiter=1000, seed=SEED
    )
    fcm_tr4 = np.argmax(u_tr4, axis=0)
    _, u_te4, _, _, _, _ = fuzz.cluster.cmeans_predict(
        X_test.T, cntr4, m=2.0, error=1e-5, maxiter=1000
    )
    fcm_te4 = np.argmax(u_te4, axis=0)

    sil_fcm = silhouette_score(X_train, fcm_tr4)
    db_fcm = davies_bouldin_score(X_train, fcm_tr4)
    map_fcm = optimal_map(fcm_tr4, y_train, N_CLUSTERS, classes)
    pur_fcm = cluster_purity(fcm_tr4, y_train, N_CLUSTERS)
    print(f"FCM k=4 | Sil={sil_fcm:.4f}  DB={db_fcm:.4f}  FPC={fpc4:.4f}  Pureza={pur_fcm:.4f}")
    print(f"Mapeamento k=4: {map_fcm}")

    print("\nComposição dos clusters FCM k=4 (treino):")
    ctd_orig = scaler.inverse_transform(cntr4)
    for ci in range(N_CLUSTERS):
        mask = fcm_tr4 == ci
        dist = {cls: int((y_train[mask] == cls).sum()) for cls in classes}
        pur = max(dist.values()) / mask.sum()
        print(f"  C{ci}→Cls{map_fcm[ci]}: {dist}  pureza={pur:.3f}  n={mask.sum()}")

    print("\nCentróides FCM k=4 (espaço original):")
    df_ctd = pd.DataFrame(ctd_orig.round(2), columns=feature_cols)
    df_ctd.insert(0, "Cluster", range(N_CLUSTERS))
    df_ctd.insert(1, "Classe", [map_fcm[i] for i in range(N_CLUSTERS)])
    print(df_ctd.to_string(index=False))

    print(f"\nFCM k={K_TS} m={M_FCM}: base do sistema Takagi-Sugeno...")
    cntr_ts, u_tr_ts, _, _, _, _, fpc_ts = fuzz.cluster.cmeans(
        X_tr_q2.T, c=K_TS, m=M_FCM, error=1e-5, maxiter=1000, seed=SEED
    )
    _, u_te_ts, _, _, _, _ = fuzz.cluster.cmeans_predict(
        X_te_q2.T, cntr_ts, m=M_FCM, error=1e-5, maxiter=1000
    )
    _ = u_tr_ts.T
    _ = u_te_ts.T
    print(f"FCM k={K_TS} | FPC={fpc_ts:.4f}")

    print("\n" + "=" * 62)
    print("6. ALGORITMO 3 — GMM")
    print("=" * 62)

    gmm = GaussianMixture(
        n_components=N_CLUSTERS,
        covariance_type="full",
        random_state=SEED,
        max_iter=500,
        n_init=5,
    )
    gmm.fit(X_train)
    gmm_tr = gmm.predict(X_train)
    gmm_te = gmm.predict(X_test)
    sil_gmm = silhouette_score(X_train, gmm_tr)
    db_gmm = davies_bouldin_score(X_train, gmm_tr)
    map_gmm = optimal_map(gmm_tr, y_train, N_CLUSTERS, classes)
    pur_gmm = cluster_purity(gmm_tr, y_train, N_CLUSTERS)
    print(f"Sil={sil_gmm:.4f}  DB={db_gmm:.4f}  BIC={gmm.bic(X_train):.1f}  Pureza={pur_gmm:.4f}")

    plot_clusters_pca(X_train, km_tr, fcm_tr4, gmm_tr, map_km, map_fcm, map_gmm, COLORS, N_CLUSTERS, OUT_DIR, SEED)
    plot_composicao_clusters(y_train, km_tr, fcm_tr4, map_km, map_fcm, PALETTE, classes, N_CLUSTERS, OUT_DIR)

    print("\n" + "=" * 62)
    print("7. SISTEMA FUZZY TAKAGI-SUGENO — ORDEM 1 (Ridge WLS)")
    print("=" * 62)

    ts = TakagiSugenoOrdem1(K_TS, M_FCM, ALPHA_RIDGE, scaler, feature_cols, SEED)
    ts.fit(X_train, y_train, classes)
    ts.print_rules()

    print("\n" + "=" * 62)
    print("8. AVALIAÇÃO")
    print("=" * 62)

    y_km_p = labels_from_map(km_te, map_km)
    y_fcm_p = labels_from_map(fcm_te4, map_fcm)
    y_gmm_p = labels_from_map(gmm_te, map_gmm)
    y_ts_te, _ = ts.predict(X_test)
    y_ts_tr, _ = ts.predict(X_train)

    print("\nBias/Variance — TS Ordem 1:")
    print(
        f"  Treino: {accuracy_score(y_train, y_ts_tr):.4f}  |  "
        f"Teste: {accuracy_score(y_test, y_ts_te):.4f}  (gap pequeno = sem overfitting)"
    )

    results = {
        "K-Means (hard)": y_km_p,
        "FCM k=4 (hard)": y_fcm_p,
        "GMM (hard)": y_gmm_p,
        "TS Ordem 1 (WLS)": y_ts_te,
    }
    accs, cms = {}, {}
    print()
    for name, yp in results.items():
        accs[name] = accuracy_score(y_test, yp)
        cms[name] = confusion_matrix(y_test, yp, labels=classes)
        print(f"  {name:<25}: {accs[name]:.4f} ({accs[name]:.2%})")

    print("\nRelatório detalhado — TS Ordem 1:")
    print(classification_report(y_test, y_ts_te, target_names=[f"Cls {c}" for c in classes], zero_division=0))

    plot_matrizes_confusao(y_test, results, classes, accs, OUT_DIR)
    plot_comparativo_acuracia(results, accs, OUT_DIR)

    print("\n" + "=" * 62)
    print("9. SENSIBILIDADE AO PARÂMETRO m")
    print("=" * 62)

    m_vals = [1.1, 1.5, 2.0, 2.5, 3.0]
    fpc_m, acc_m = [], []
    for mv in m_vals:
        ts_m = TakagiSugenoOrdem1(K_TS, mv, ALPHA_RIDGE, scaler, feature_cols, SEED)
        ts_m.fit(X_train, y_train, classes)
        yp, _ = ts_m.predict(X_test)
        fpc_m.append(ts_m.fpc_)
        acc_m.append(accuracy_score(y_test, yp))
        print(f"  m={mv:.1f}: FPC={fpc_m[-1]:.4f}  Acc={acc_m[-1]:.4f}")

    plot_sensibilidade_m(m_vals, fpc_m, acc_m, M_FCM, OUT_DIR)

    print("\n" + "=" * 62)
    print("RESUMO FINAL")
    print("=" * 62)

    df_sum = pd.DataFrame(
        {
            "Método": ["K-Means", "FCM k=4", "GMM", "TS Ordem 1 (WLS)"],
            "Silhouette": [round(sil_km, 4), round(sil_fcm, 4), round(sil_gmm, 4), "—"],
            "DB Index": [round(db_km, 4), round(db_fcm, 4), round(db_gmm, 4), "—"],
            "FPC": ["—", round(fpc4, 4), "—", round(fpc_ts, 4)],
            "Pureza": [round(pur_km, 4), round(pur_fcm, 4), round(pur_gmm, 4), "—"],
            "Acurácia (%)": [
                f"{accs['K-Means (hard)']:.2%}",
                f"{accs['FCM k=4 (hard)']:.2%}",
                f"{accs['GMM (hard)']:.2%}",
                f"{accs['TS Ordem 1 (WLS)']:.2%}",
            ],
        }
    )
    print(df_sum.to_string(index=False))
    df_sum.to_csv(OUT_DIR / "metricas_resumo.csv", index=False)
    print(f"\n✅ Concluído. Arquivos em ./{OUT_DIR.name}/")
