# Rapport Lab 5 : servir PromptShield avec KServe

Travail réalisé seule (sans binôme).

## 1. Résumé

PromptShield est un classifieur qui détecte les prompts d'attaque (prompt injection, jailbreak) devant un LLM. Le modèle (TF-IDF et random forest de 400 arbres, pipeline scikit-learn au format skops) est servi par l'image FastAPI du Lab 4 dans un InferenceService KServe `scoring-model`, en mode Knative avec Kourier. Version 10 du Registry (champion), seuil de décision 0.2736, identique entre MLflow et le service.

Écarts et limites de l'environnement :

- ONNX écarté : la conversion du TF-IDF changeait 5 décisions sur 528.
- Knative Serving 1.23 exige Kubernetes 1.34 ; le cluster est en 1.30. Contournement par la variable `KUBERNETES_MIN_VERSION=1.30.0`, hors du périmètre testé par Knative.
- Le port 30080 n'est pas mappé vers l'hôte : accès par port-forward de Kourier sur localhost:8085.
- Les nœuds kind ne peuvent pas tirer depuis localhost:5001 : images importées avec `ctr images import`.
- L'image taguée 1.0.0 répond `api_version` 1.1.0, car `serve.py` contenait déjà cette valeur au Lab 4.
- WSL limité à 10 Go de RAM.

## 2. Benchmark de latence

Latences en millisecondes, erreurs en pourcentage. Valeurs issues des CSV de Locust.

| Run | Requêtes | RPS | P50 | P95 | P99 | Erreurs (%) |
|---|---|---|---|---|---|---|
| run_100 | 4061 | 34.4 | 2700 | 3600 | 4200 | 0.07 |
| run_500 | 9415 | 52.9 | 7800 | 16000 | 20000 | 0.28 |
| run_1000 | 9437 | 52.8 | 17000 | 34000 | 37000 | 0.39 |

**Saturation.** Entre 500 et 1000 utilisateurs, le débit ne monte plus (52.9 puis 52.8 req/s) alors que le P99 passe de 20 s à 37 s. Le débit maximal observé est d'environ 53 req/s avec 5 pods. Dès 100 utilisateurs, la latence (P50 de 2,7 s) est très supérieure à celle d'une requête isolée, et l'objectif indicatif du lab (P99 < 100 ms) n'est pas atteint.

**Erreurs.** Toutes les erreurs sont des 502 Bad Gateway, dont l'origine n'a pas été identifiée.

**Réserves.** L'état de préchauffage avant run_100 n'a pas été conservé. Au début du préchauffage de run_500, 5 pods étaient demandés et 1 seul était prêt. La console Locust affiche des valeurs légèrement différentes des CSV (cause non vérifiée).

## 3. Autoscaling

Autoscaler KPA sur le débit : `minReplicas` 0, `maxReplicas` 5, fenêtre de 60 s, délai de réduction de 30 s.

### Choix de la cible

La première valeur, `scaleTarget: 20`, reposait sur une hypothèse non mesurée. Mesure ensuite avec un seul pod :

| Utilisateurs | Débit (req/s) | Latence médiane (ms) |
|---|---|---|
| 1 | 3.95 | 48 |
| 2 | 7.69 | 49 |
| 4 | 11.13 | 120 |
| 10 | 9.92 | 830 |

Un pod plafonne vers 10 à 11 req/s. La cible a donc été ramenée à 8 (Knative vise 70 % de la cible). Les runs avec les cibles 20 et 8 partaient d'états différents : ils ne permettent pas de conclure que ce changement améliore les performances.

### Observations sous charge

- Nombre de pods : montée jusqu'à 5 (`maxReplicas`). Le détail run par run n'a pas été relevé.
- Temps de scale-up : non mesuré.
- CPU moyen par run : non mesuré. Des relevés ponctuels montrent des conteneurs proches de leur limite de 1 CPU (jusqu'à 1004m).
- Mémoire par conteneur : environ 206 à 223 Mi (limite 512 Mi).

### Scale-to-zero et démarrage à froid

- Scale-to-zero observé (0 pod lors d'un relevé 13 minutes après l'application du manifest). Le délai exact n'a pas été chronométré.
- Démarrage à froid : 4,04 s et 5,74 s sur deux mesures.
- À chaud : 0,006 s.

## 4. Analyse du canary

La version 2.0.0 ajoute la route `/version`. Elle utilise le même modèle (version 10) et le même seuil (0.2736).

- Répartition demandée : 90 / 10.
- Répartition observée sur 200 requêtes : 181 réponses de l'ancienne image (`api_version` 1.1.0, 90,5 %) et 19 de la nouvelle (2.0.0, 9,5 %). L'ancienne révision, à 0 pod, avait d'abord été réveillée par 20 appels non comptés.
- Les adresses `latest-` et `prev-` répondent avec la version attendue.
- Promotion à 100 % : 50 réponses sur 50 en 2.0.0.

La répartition observée est cohérente avec le 90 / 10 demandé. En revanche, les erreurs et les latences de la v2 n'ont pas été comparées à celles de la v1 : la promotion valide le routage, pas les performances. La promotion a été faite par `kubectl patch`, donc l'état du cluster diffère du manifest versionné.

## 5. Points d'amélioration

- Isoler la cause du plafond par pod. L'hypothèse est un seul worker uvicorn limité à 1 CPU, mais elle n'est pas démontrée.
- Mesurer la part du modèle et celle du code autour (validation Pydantic, construction du DataFrame).
- Tester plusieurs workers par pod avec une limite CPU adaptée, le batching et la métrique `concurrency`.
- Identifier l'origine des 502 et des redémarrages des pods Knative.
- Isoler l'effet du port-forward et de Kourier sur les mesures.
- Refaire les runs avec un préchauffage identique et relever pods, CPU et temps de scale-up.
- Garder `minReplicas: 1` aux heures d'usage pour éviter le démarrage à froid.
- Automatiser la surveillance du canary et versionner la promotion dans Git.

## 6. Étapes optionnelles

Triton n'a pas été testé, car il servirait le modèle ONNX, non fidèle au pipeline d'origine. BentoML et le bonus batch, optionnels, n'ont pas été réalisés.
