# Fichier : serving/locustfile.py
"""Test de charge de l'InferenceService (Lab 5) : rejoue de vraies lignes de test.csv.

Variables d'environnement :
  ISVC_HOST   en-tête Host, indispensable derrière Kourier : il désigne le service,
              ex. scoring-model-predictor.scoring.example.com
  BATCH_SIZE  demandes par requête (défaut : 1)

Usage (racine du repo) :
    ISVC_HOST=... uv run locust -f serving/locustfile.py --host http://localhost:8085 \
        --users 100 --spawn-rate 20 --run-time 2m --headless
"""

import os
import random

from locust import HttpUser, between, task
from payloads import load_rows, v1_body

ISVC_HOST = os.getenv("ISVC_HOST", "")
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "1"))

ROWS = load_rows()


class PredictUser(HttpUser):
    wait_time = between(0.1, 0.3)

    def on_start(self):
        if ISVC_HOST:
            self.client.headers["Host"] = ISVC_HOST  # routage Kourier/Knative par nom d'hôte

    @task
    def predict(self):
        rows = random.choices(ROWS, k=BATCH_SIZE)
        self.client.post("/predict", json=v1_body(rows))
