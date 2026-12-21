"""Tests de l'API de scoring (packaging/app/serve.py), avec le mini-modèle de conftest.py."""

import hashlib
import json
from pathlib import Path

import pytest
from skops.io import load as skops_load

from pipelines.gitops import payload

ROOT = Path(__file__).resolve().parents[1]


def features(cfg) -> dict:
    return {"numeric": cfg.numeric, "categorical": cfg.categorical, "text": cfg.text}


def test_health(api):
    r = api.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "model_loaded": True}


def test_metadata_et_version(api, contract):
    meta = api.get("/metadata").json()
    assert meta["api_version"] == "9.9.9"  # APP_VERSION, posée au build de l'image
    assert meta["threshold"] == 0.4  # seuil lu dans metadata.json
    assert meta["features"] == features(contract)
    assert api.get("/version").json() == {"version": "9.9.9", "model_version": "test"}


def test_predict_coherent_avec_le_seuil(api, contract):
    r = api.post("/predict", json=payload(n=3))
    assert r.status_code == 200
    body = r.json()
    assert body["positive_class"] == str(contract.positive_class)
    assert len(body["predictions"]) == 3
    for p in body["predictions"]:
        assert 0.0 <= p["probability"] <= 1.0
        assert p["prediction"] == int(p["probability"] >= body["threshold"])


def test_valeur_manquante_acceptee(api, contract):
    row = payload()["instances"][0] | {contract.features[0]: None}
    assert api.post("/predict", json={"instances": [row]}).status_code == 200


def _invalid_bodies():
    """Requêtes invalides : une colonne manquante, un mauvais type, une colonne en trop…"""
    row = payload()["instances"][0]
    first, last = list(row)[0], list(row)[-1]  # une numérique, la colonne texte
    return {
        "colonne manquante": {"instances": [{k: v for k, v in row.items() if k != first}]},
        "texte manquant": {"instances": [{k: v for k, v in row.items() if k != last}]},
        "nombre en texte": {"instances": [row | {first: "12"}]},
        "texte en nombre": {"instances": [row | {last: 12}]},
        "colonne inconnue": {"instances": [row | {"colonne_inconnue": 1}]},
        "liste vide": {"instances": []},
        "objet nu": row,
    }


@pytest.mark.parametrize("case", list(_invalid_bodies()))
def test_requete_invalide_refusee(api, case):
    assert api.post("/predict", json=_invalid_bodies()[case]).status_code == 422


def test_modele_versionne_conforme_au_contrat(contract):
    """Le modèle de packaging/model/ (celui que la CI met dans l'image) suit dataset.yaml."""
    folder = ROOT / "packaging" / "model"
    path = folder / "model.skops"
    if not path.exists():
        pytest.skip("packaging/model/ absent : modèle exporté au Lab 4")
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["features"] == features(contract)
    assert meta["positive_class"] == str(contract.positive_class)
    assert 0.0 < meta["threshold"] < 1.0
    assert meta["serving_format"] == "skops"
    # metadata.json décrit bien CE fichier (pas un ancien export)
    assert meta["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    model = skops_load(path, trusted=["numpy.dtype", "sklearn.tree._tree.Tree"])
    assert sorted(model.feature_names_in_) == sorted(contract.features)
    assert hasattr(model, "predict_proba")
