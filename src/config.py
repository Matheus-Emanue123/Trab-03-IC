from pathlib import Path


SEED = 42
N_CLUSTERS = 4
K_TS = 12
M_FCM = 1.5
ALPHA_RIDGE = 1.0

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "base_sintetica_media.csv"
OUT_DIR = BASE_DIR / "outputs"

PALETTE = {
    1: "#e41a1c",
    2: "#377eb8",
    3: "#4daf4a",
    4: "#984ea3",
}
COLORS = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3"]
