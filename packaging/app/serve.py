"""API de scoring : sert le pipeline scikit-learn (TF-IDF + random forest) exporté en skops.

Le schéma d'entrée est construit à partir de dataset.yaml : aucune colonne n'est écrite ici.
Le modèle est chargé avec une liste FIXE de types de confiance (skops refuse tout autre type).

Déployée en GitOps par Argo CD (Lab 6).

Lab 7 : GET /metrics expose des métriques Prometheus (trafic, latence, erreurs, scores,
décisions) et chaque prédiction est journalisée en JSON sur la sortie standard, SANS le texte
du prompt (collectée par Alloy -> Loki, relue par le job de drift).

Lancement local (racine du repo) :
    uv run python -m uvicorn app.serve:app --app-dir packaging --port 8000
"""

import bisect
import json
import logging
import os
import sys
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    GC_COLLECTOR,
    PLATFORM_COLLECTOR,
    PROCESS_COLLECTOR,
    CollectorRegistry,
    Counter,
    Histogram,
    Info,
    disable_created_metrics,
    generate_latest,
)
from pydantic import BaseModel, ConfigDict, Field, create_model
from skops.io import load as skops_load

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))
from src.dataset_config import load_config  # noqa: E402
from src.text_stats import symbol_share  # noqa: E402

# Version de l'image : ENV APP_VERSION posée au build (Lab 5) ; 1.1.0 par défaut (image du Lab 4)
API_VERSION = os.getenv("APP_VERSION", "1.1.0")
MAX_BATCH = int(os.getenv("MAX_BATCH", "1000"))
MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "packaging" / "model" / "model.skops"))
TRUSTED_TYPES = ["numpy.dtype", "sklearn.tree._tree.Tree"]  # liste exacte, jamais trusted=True

cfg = load_config(os.getenv("DATASET_CONFIG", ROOT / "dataset.yaml"))
model = skops_load(MODEL_PATH, trusted=TRUSTED_TYPES)
meta_path = MODEL_PATH.with_name("metadata.json")
metadata: dict[str, Any] = json.loads(meta_path.read_text()) if meta_path.exists() else {}

THRESHOLD = float(os.getenv("DECISION_THRESHOLD", metadata.get("threshold", cfg.cost_threshold())))
MODEL_VERSION = str(metadata.get("model_version", "unknown"))
MODEL_NAME = str(metadata.get("model_name", "scoring-model"))
MODEL_KEYS = ("model_name", "model_alias", "model_version", "run_id", "serving_format",
              "model_sha256", "exported_at")  # fmt: skip

# --- Métriques Prometheus (Lab 7) -------------------------------------------------
# Labels à valeurs PEU nombreuses et connues à l'avance : chaque valeur distincte crée une
# série dans Prometheus. Jamais un prompt, un identifiant ou une valeur libre du client.
disable_created_metrics()  # pas de séries *_created : moitié moins de séries à stocker
# Registre propre au module : les tests réimportent serve.py sans « Duplicated timeseries »
REGISTRY = CollectorRegistry()
for collector in (PROCESS_COLLECTOR, PLATFORM_COLLECTOR, GC_COLLECTOR):
    REGISTRY.register(collector)
PREDICTIONS = Counter(
    "ml_predictions_total",
    "Décisions rendues (outcome=1 : classe positive de dataset.yaml, ici une attaque)",
    ["model", "version", "outcome"],
    registry=REGISTRY,
)
LATENCY = Histogram(
    "ml_inference_latency_seconds",
    "Durée de traitement d'une requête /predict (validation exclue)",
    buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5],
    registry=REGISTRY,
)
SCORES = Histogram(
    "ml_prediction_score",
    "Score servi : probabilité de la classe positive",
    buckets=[round(0.05 * i, 2) for i in range(1, 20)],  # 0.05, 0.10, ..., 0.95
    registry=REGISTRY,
)
GROUP_PREDICTIONS = Counter(
    "ml_predictions_by_group_total",
    "Décisions par groupe d'un attribut sensible reçu par l'API",
    ["attribute", "group", "outcome"],
    registry=REGISTRY,
)
HTTP_REQUESTS = Counter(
    "http_requests_total",
    "Requêtes HTTP par route (modèle de chemin) et code de réponse",
    ["method", "handler", "code"],
    registry=REGISTRY,
)
MODEL_INFO = Info("ml_model", "Modèle servi par cette instance de l'API", registry=REGISTRY)
MODEL_INFO.info(
    {
        "model": MODEL_NAME,
        "model_version": MODEL_VERSION,
        "api_version": API_VERSION,
        "threshold": f"{THRESHOLD:.4f}",
    }
)

# Attributs sensibles REÇUS par l'API. Pour PromptShield la liste est vide : « source » est
# mesurée hors ligne (Lab 8), jamais envoyée par le client ni apprise.
SENSITIVE = [s for s in cfg.sensitive if s.column in cfg.features]
MAX_GROUPS = int(os.getenv("MAX_GROUPS_PER_ATTRIBUTE", "20"))  # le reste va dans « other »
_known_groups: dict[str, set[str]] = {s.column: set() for s in SENSITIVE}


def group_of(s, value: Any) -> str:
    """Groupe d'une valeur, même découpage que SensitiveAttribute.groups, sans pandas."""
    if value is None:
        return "missing"
    if s.bins is None:
        group = str(value)
    else:
        i = bisect.bisect_right(s.bins, value) - 1
        if not 0 <= i < len(s.bins) - 1:
            return "missing"  # hors des bornes : pd.cut renvoie aussi NaN
        group = s.labels[i] if s.labels else f"[{s.bins[i]}, {s.bins[i + 1]})"
    known = _known_groups[s.column]
    if group not in known and len(known) >= MAX_GROUPS:
        return "other"
    known.add(group)
    return group


# --- Journal des prédictions (une ligne JSON par demande) ---------------------------
# Un prompt peut contenir des données personnelles ou des secrets : son texte n'est JAMAIS
# journalisé, seulement un résumé numérique (src/text_stats.py). LOG_PREDICTIONS=false coupe tout.
LOG_PREDICTIONS = os.getenv("LOG_PREDICTIONS", "true").lower() in ("1", "true", "yes")
prediction_log = logging.getLogger("scoring.predictions")
if not prediction_log.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter("%(message)s"))
    prediction_log.addHandler(_handler)
    prediction_log.setLevel(logging.INFO)
    prediction_log.propagate = False

# --- Schéma d'entrée généré depuis dataset.yaml -----------------------------------
Numeric = Annotated[float | None, Field(strict=True, allow_inf_nan=False)]
Text = Annotated[str | None, Field(strict=True)]
Categorical = Annotated[str | None, Field(strict=True, min_length=1)]

field_defs: dict[str, Any] = {c: (Numeric, ...) for c in cfg.numeric}
field_defs |= {c: (Categorical, ...) for c in cfg.categorical}
field_defs |= {c: (Text, ...) for c in cfg.text}
Instance = create_model("Instance", __config__=ConfigDict(extra="forbid"), **field_defs)


class PredictRequest(BaseModel):
    instances: list[Instance] = Field(..., min_length=1, max_length=MAX_BATCH)


class Prediction(BaseModel):
    probability: float
    prediction: int


class PredictResponse(BaseModel):
    model_version: str
    positive_class: str
    threshold: float
    predictions: list[Prediction]


app = FastAPI(title=f"Scoring API — {cfg.name}", version=API_VERSION)


@app.middleware("http")
async def count_requests(request: Request, call_next):
    """Compte chaque requête par route et code HTTP (taux d'erreur, requêtes rejetées)."""
    code = 500  # une exception non gérée devient une 500
    try:
        response = await call_next(request)
        code = response.status_code
        return response
    finally:
        route = request.scope.get("route")  # renseignée par le routeur après call_next
        # Modèle de chemin (/predict), jamais l'URL brute : cardinalité bornée
        handler = getattr(route, "path", "other")
        HTTP_REQUESTS.labels(request.method, handler, str(code)).inc()


def score(rows: list[dict[str, Any]]) -> np.ndarray:
    """Probabilité de la classe positive, préparée comme CFG.read_xy (même typage)."""
    df = pd.DataFrame(rows, columns=cfg.features)
    df[cfg.numeric] = df[cfg.numeric].astype("float64")
    if cfg.text:
        df[cfg.text] = df[cfg.text].fillna("").astype(str)
    return model.predict_proba(df)[:, 1]


def log_record(row: dict[str, Any], p: float, outcome: int) -> dict[str, Any]:
    """Ligne de journal d'une prédiction : le texte est remplacé par son résumé numérique."""
    return {
        "event": "prediction",
        "model_version": MODEL_VERSION,
        "api_version": API_VERSION,
        "probability": round(float(p), 6),
        "prediction": outcome,
        "features": {c: v for c, v in row.items() if c not in cfg.text},
        "text_stats": {c: symbol_share(row[c]) for c in cfg.text},
    }


def observe(rows: list[dict[str, Any]], proba: np.ndarray, decisions: list[int]) -> None:
    """Lab 7 : métriques métier + journal JSON des prédictions."""
    for outcome in (0, 1):
        n = decisions.count(outcome)
        if n:
            PREDICTIONS.labels(MODEL_NAME, MODEL_VERSION, str(outcome)).inc(n)
    for p in proba:
        SCORES.observe(float(p))
    for s in SENSITIVE:
        for row, outcome in zip(rows, decisions, strict=True):
            GROUP_PREDICTIONS.labels(s.column, group_of(s, row[s.column]), str(outcome)).inc()
    if LOG_PREDICTIONS:
        for row, p, outcome in zip(rows, proba, decisions, strict=True):
            line = json.dumps(log_record(row, p, outcome), ensure_ascii=False,
                              separators=(",", ":"))  # fmt: skip
            prediction_log.info(line)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": True}


@app.get("/metadata")
def get_metadata():
    return {
        "api_version": API_VERSION,
        "dataset": cfg.name,
        "target": cfg.target,
        "positive_class": str(cfg.positive_class),
        "threshold": THRESHOLD,
        "features": {"numeric": cfg.numeric, "categorical": cfg.categorical, "text": cfg.text},
        "model": {k: metadata.get(k) for k in MODEL_KEYS},
    }


@app.get("/version")
def version():
    # Lab 5 : quelle version a répondu ? (canary, rollback)
    return {"version": API_VERSION, "model_version": MODEL_VERSION}


@app.get("/metrics", include_in_schema=False)
def metrics():
    # Route explicite : app.mount("/metrics", ...) répondrait 307 sur /metrics
    return Response(generate_latest(REGISTRY), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    with LATENCY.time():
        rows = [i.model_dump() for i in req.instances]
        try:
            proba = score(rows)
        except Exception as e:
            raise HTTPException(500, str(e)) from e
        decisions = [int(p >= THRESHOLD) for p in proba]
        observe(rows, proba, decisions)
        return PredictResponse(
            model_version=MODEL_VERSION,
            positive_class=str(cfg.positive_class),
            threshold=THRESHOLD,
            predictions=[
                Prediction(probability=float(p), prediction=d)
                for p, d in zip(proba, decisions, strict=True)
            ],
        )
