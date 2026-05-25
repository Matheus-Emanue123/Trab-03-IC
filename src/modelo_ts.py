import numpy as np
import skfuzzy as fuzz


class TakagiSugenoOrdem1:
    def __init__(self, k, m, alpha, scaler, feature_cols, seed):
        self.k = k
        self.m = m
        self.alpha = alpha
        self.scaler = scaler
        self.feature_cols = feature_cols
        self.seed = seed
        self.centers_ = None
        self.W_list_ = None
        self._classes = None

    @staticmethod
    def _expand(X):
        return np.hstack([X, X ** 2])

    def fit(self, X_train, y_train, classes):
        self._classes = classes
        n_classes = len(classes)
        Phi = self._expand(X_train)

        cntr, u_tr, _, _, _, _, self.fpc_ = fuzz.cluster.cmeans(
            Phi.T,
            c=self.k,
            m=self.m,
            error=1e-5,
            maxiter=1000,
            seed=self.seed,
        )
        self.centers_ = cntr
        U = u_tr.T

        class_to_index = {cls: idx for idx, cls in enumerate(classes)}
        Y_oh = np.zeros((len(y_train), n_classes))
        for row_idx, cls in enumerate(y_train):
            Y_oh[row_idx, class_to_index[cls]] = 1.0

        Phi_aug = np.hstack([Phi, np.ones((len(Phi), 1))])
        self.W_list_ = []
        for i in range(self.k):
            sw = np.sqrt(U[:, i] + 1e-8)
            Xw = Phi_aug * sw[:, None]
            Yw = Y_oh * sw[:, None]
            A = Xw.T @ Xw + self.alpha * np.eye(Xw.shape[1])
            self.W_list_.append(np.linalg.solve(A, Xw.T @ Yw))
        return self

    def predict(self, X):
        Phi = self._expand(X)
        _, u, _, _, _, _ = fuzz.cluster.cmeans_predict(
            Phi.T,
            self.centers_,
            m=self.m,
            error=1e-5,
            maxiter=1000,
        )
        U = u.T
        Phi_aug = np.hstack([Phi, np.ones((len(Phi), 1))])
        scores = np.zeros((len(X), len(self._classes)))
        for i in range(self.k):
            scores += U[:, i : i + 1] * (Phi_aug @ self.W_list_[i])
        return np.array([self._classes[np.argmax(scores[j])] for j in range(len(X))]), scores

    def print_rules(self):
        print(f"\n=== BASE DE REGRAS — TS ORDEM 1 (k={self.k}, m={self.m}, α={self.alpha}) ===")
        print("  Ri: SE x ∈ Cluster_i (grau u_i(x))")
        print("      ENTÃO  saída_i = aᵢᵀ·[x, x²] + bᵢ\n")
        n_orig = len(self.feature_cols)
        ctds_norm = self.centers_[:, :n_orig]
        ctds_orig = self.scaler.inverse_transform(ctds_norm)
        for i in range(self.k):
            valores = ", ".join(f"{v:.2f}" for v in ctds_orig[i])
            print(f"  R{i+1:02d}: Cluster {i:02d}  →  centróide aprox. [{valores}]")
        print()
