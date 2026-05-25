import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import confusion_matrix


def plot_exploratorio(df, feature_cols, classes, palette, out_dir):
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for i, col in enumerate(feature_cols):
        ax = axes.flatten()[i]
        bp = ax.boxplot(
            [df[df["classe"] == c][col].values for c in classes],
            patch_artist=True,
            medianprops=dict(color="black", linewidth=2),
        )
        for patch, cls in zip(bp["boxes"], classes):
            patch.set_facecolor(palette[cls])
            patch.set_alpha(0.7)
        ax.set_xticklabels([f"Cls {c}" for c in classes])
        ax.set_title(col)
        ax.set_ylabel("Valor")
    plt.suptitle("Distribuição dos Atributos por Classe", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(out_dir / "boxplot_atributos.png", dpi=150, bbox_inches="tight")
    plt.close()

    fig, ax = plt.subplots(figsize=(7, 5))
    corr = df[feature_cols].corr()
    sns.heatmap(
        corr,
        mask=np.triu(np.ones_like(corr, dtype=bool)),
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        ax=ax,
        square=True,
        linewidths=0.5,
    )
    ax.set_title("Matriz de Correlação")
    plt.tight_layout()
    plt.savefig(out_dir / "correlacao.png", dpi=150)
    plt.close()


def plot_escolha_k(ks, sils, dbs, n_clusters, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(ks, sils, "bo-", lw=2, ms=7)
    axes[0].axvline(n_clusters, color="r", ls="--", label=f"k={n_clusters}")
    axes[0].set_title("Silhouette vs k")
    axes[0].set_xlabel("k")
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    axes[1].plot(ks, dbs, "rs-", lw=2, ms=7)
    axes[1].axvline(n_clusters, color="b", ls="--", label=f"k={n_clusters}")
    axes[1].set_title("Davies-Bouldin vs k")
    axes[1].set_xlabel("k")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "escolha_k.png", dpi=150)
    plt.close()


def plot_clusters_pca(X_train, km_tr, fcm_tr4, gmm_tr, map_km, map_fcm, map_gmm, colors, n_clusters, out_dir, seed):
    pca = PCA(n_components=2, random_state=seed)
    X2d = pca.fit_transform(X_train)
    var_exp = pca.explained_variance_ratio_ * 100

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, title, labels, mapping in zip(
        axes,
        ["K-Means", "Fuzzy C-Means (k=4)", "GMM"],
        [km_tr, fcm_tr4, gmm_tr],
        [map_km, map_fcm, map_gmm],
    ):
        for c in range(n_clusters):
            mask = labels == c
            ax.scatter(
                X2d[mask, 0],
                X2d[mask, 1],
                c=colors[c],
                s=5,
                alpha=0.4,
                label=f"C{c}→Cls{mapping[c]}",
            )
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(f"PC1 ({var_exp[0]:.1f}%)")
        ax.set_ylabel(f"PC2 ({var_exp[1]:.1f}%)")
        ax.legend(markerscale=3, fontsize=8)
    plt.suptitle("Clusters – Projeção PCA 2D (treino)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "clusters_pca.png", dpi=150)
    plt.close()


def plot_composicao_clusters(y_train, km_tr, fcm_tr4, map_km, map_fcm, palette, classes, n_clusters, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, labels, title, mapping in [
        (axes[0], fcm_tr4, "FCM k=4 – Composição", map_fcm),
        (axes[1], km_tr, "K-Means – Composição", map_km),
    ]:
        bottoms = np.zeros(n_clusters)
        for cls in classes:
            vals = np.array([(y_train[labels == ci] == cls).sum() for ci in range(n_clusters)])
            ax.bar(range(n_clusters), vals, bottom=bottoms, color=palette[cls], label=f"Cls {cls}", alpha=0.85)
            bottoms += vals
        ax.set_xticks(range(n_clusters))
        ax.set_xticklabels([f"C{i}\n→Cls{mapping[i]}" for i in range(n_clusters)])
        ax.set_title(title)
        ax.set_ylabel("Amostras")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "composicao_clusters.png", dpi=150)
    plt.close()


def plot_matrizes_confusao(y_test, results, classes, accs, out_dir):
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    for ax, (name, yp) in zip(axes.flatten(), results.items()):
        cm = confusion_matrix(y_test, yp, labels=classes)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=classes,
            yticklabels=classes,
            linewidths=0.5,
            cbar=False,
        )
        ax.set_title(f"{name}\nAcurácia: {accs[name]:.2%}", fontsize=10)
        ax.set_xlabel("Predita")
        ax.set_ylabel("Real")
    plt.suptitle("Matrizes de Confusão – Conjunto de Teste (20%)", fontsize=13)
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrices.png", dpi=150)
    plt.close()


def plot_comparativo_acuracia(results, accs, out_dir):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    names = list(results.keys())
    vals = [accs[n] for n in names]
    bars = ax.bar(
        names,
        vals,
        color=["#4878d0", "#ee854a", "#6acc65", "#d65f5f"],
        edgecolor="white",
        width=0.55,
        zorder=3,
    )
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Acurácia", fontsize=11)
    ax.set_title("Comparativo de Acurácia – Conjunto de Teste (20%)", fontsize=12)
    ax.axhline(0.25, color="gray", ls=":", lw=1.5, label="Baseline aleatório (25%)", zorder=2)
    ax.axhline(0.6115, color="green", ls="--", lw=1.5, label="LDA supervisionado (61.15%)", zorder=2)
    ax.grid(axis="y", alpha=0.3, zorder=0)
    ax.legend(fontsize=9)
    for bar, val in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.025, f"{val:.2%}", ha="center", fontsize=10, fontweight="bold")
    plt.xticks(rotation=10, ha="right")
    plt.tight_layout()
    plt.savefig(out_dir / "comparativo_acuracia.png", dpi=150)
    plt.close()


def plot_sensibilidade_m(m_vals, fpc_m, acc_m, m_fcm, out_dir):
    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(m_vals, fpc_m, "bo-", lw=2, ms=7, label="FPC")
    ax1.set_xlabel("m")
    ax1.set_ylabel("FPC", color="b")
    ax1.tick_params(axis="y", labelcolor="b")
    ax2 = ax1.twinx()
    ax2.plot(m_vals, acc_m, "rs-", lw=2, ms=7)
    ax2.axvline(m_fcm, color="gray", ls="--", lw=1.2, label=f"m={m_fcm} adotado")
    ax2.set_ylabel("Acurácia TS (Teste)", color="r")
    ax2.tick_params(axis="y", labelcolor="r")
    lines1, lbl1 = ax1.get_legend_handles_labels()
    lines2, lbl2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, lbl1 + lbl2, fontsize=9)
    plt.title("Sensibilidade do Parâmetro m – TS Ordem 1")
    plt.tight_layout()
    plt.savefig(out_dir / "sensibilidade_m.png", dpi=150)
    plt.close()
