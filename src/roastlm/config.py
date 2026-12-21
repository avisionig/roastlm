from pathlib import Path

MODEL_ID = "google/gemma-3-1b-it"
MODEL_REVISION = "dcc83ea841ab6100d6b47a070329e1ba4cf78752"
N_LAYERS = 26
D_MODEL = 1152

SAE_RELEASE = "gemma-scope-2-1b-it-res"
SAE_LAYERS = (7, 13, 17, 22)
D_SAE = 16384


def sae_id(layer: int) -> str:
    return f"layer_{layer}_width_16k_l0_medium"


REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS_CSV = REPO_ROOT / "runs" / "experiments.csv"
