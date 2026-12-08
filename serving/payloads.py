# Fichier : serving/payloads.py
"""Corps de requête V1 construits à partir de dataset.yaml et de vraies lignes de test.

Format de l'API du Lab 4 : {"instances": [{colonne: valeur}, …]}.
Aucune colonne n'est écrite ici : elles viennent de dataset.yaml.
(Le protocole V2 de Triton est retiré : l'étape 8 Triton est sautée pour PromptShield.)
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]  # racine du repo
sys.path.append(str(ROOT))
from src.dataset_config import load_config  # noqa: E402

cfg = load_config(ROOT / "dataset.yaml")


def load_rows(csv: Path = ROOT / "data/processed/test.csv") -> list[dict]:
    """Lignes réelles (features de dataset.yaml seulement) ; NaN -> None (null en JSON)."""
    df = pd.read_csv(csv)[cfg.features]
    return df.astype(object).where(df.notna(), None).to_dict("records")


def v1_body(rows: list[dict]) -> dict:
    return {"instances": rows}
