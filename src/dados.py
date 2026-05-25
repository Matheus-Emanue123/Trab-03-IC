import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preparar_dados(data_path, seed):
    df = pd.read_csv(data_path)
    feature_cols = [col for col in df.columns if col != "classe"]

    for col in feature_cols:
        df[col] = df[col].fillna(df[col].median())

    X = df[feature_cols].values
    y = df["classe"].values
    classes = sorted(df["classe"].unique())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=y,
    )

    return {
        "df": df,
        "feature_cols": feature_cols,
        "classes": classes,
        "scaler": scaler,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_tr_q2": np.hstack([X_train, X_train ** 2]),
        "X_te_q2": np.hstack([X_test, X_test ** 2]),
    }
