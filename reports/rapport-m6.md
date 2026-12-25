# Rapport — Lab 6 : CI/CD/CT de bout en bout

Binôme : Kods Lamouchi (réalisé seule) · Fork : `KodsLamouchi322/mlops-cours-2026` · Dataset : prompt-injection ·
Image en prod à la fin du lab : `2.1.9` · `@champion` : v12

## 1. Architecture

```mermaid
flowchart LR
  EV[Evidently / trigger_ct detect] -->|POST /drift| WH[Webhook CT]
  WH -->|soumet le run| KFP[Pipeline KFP]
  KFP -->|enregistre et promeut| ML[(MLflow)]
  WH -->|lit le champion| ML
  WH -->|push des commits| GIT[(Git main)]
  GIT -->|déclenche| GA[GitHub Actions]
  GA -->|pousse l'image| GHCR[(GHCR)]
  GA -->|commit staging| GIT
  ARGO[Argo CD] -->|tire les overlays| GIT
  ARGO -->|applique| KS[KServe staging et prod]
  KS -->|tire l'image| GHCR
```

| Flux | Qui agit |
|---|---|
| Dérive vers webhook | La détection pousse le rapport (POST /drift) |
| Webhook vers KFP | Le webhook soumet le run, puis lit son état |
| KFP et MLflow | Le pipeline écrit le modèle, la gate lit le champion |
| Webhook vers Git | Le bot pousse le modèle, le canary et la promotion |
| GitHub Actions vers GHCR et Git | La CI pousse l'image et le commit staging |
| Argo CD vers Git | Argo CD tire l'état voulu et l'applique au cluster |
| KServe vers GHCR | Le cluster tire l'image |

## 2. Temps du cycle

Démo du 25/12/2026, dérive simulée (`simulate --factor 2`), heures de Tunis.

| Étape | Début | Fin | Durée |
|---|---|---|---|
| Détection → commit du modèle (KFP, gate, export) | 19:26:22 | 19:30:51 | 4 min 29 s |
| Commit du modèle → commit staging (CI, image) | 19:30:51 | 19:33:28 | 2 min 37 s |
| Commit staging → commit canary (staging vérifié) | 19:33:28 | 19:34:26 | 58 s |
| Canary 10 % → commit de promotion 100 % | 19:34:26 | 19:36:05 | 1 min 39 s |
| **Cycle complet** | 19:26:22 | 19:36:05 | **9 min 43 s** |

La première étape domine (environ 46 % du total). Pistes pour la raccourcir, non testées :
mesurer chaque tâche KFP, puis mettre en cache les tâches inchangées ou réduire
l'entraînement. La CI vient ensuite ; un cache des couches Docker pourrait l'accélérer.

## 3. Gates et décisions

Dérive mesurée : 0,6667 (`prompt_len`, `n_words`). Run KFP : `6350fc16`.

| Modèle | ROC AUC | Coût métier |
|---|---|---|
| Challenger v12 | 0,9870 | 77 |
| Champion v11 | 0,9841 | 101 |

- Gate : ROC AUC ≥ 0,95 et coût ≤ 101 (champion). Les deux règles sont respectées :
  v12 est **promu**. Un faux négatif coûte 5 fois plus qu'un faux positif.
- Canary : 10 % du trafic vers 2.1.9. L'analyse du bot est simple (50 prédictions sur la
  nouvelle révision, aucune erreur tolérée). Décision : **promotion à 100 %**.

## 4. Points d'attention

- **Sécurité du webhook** : il exige un jeton (401 sans jeton), gardé dans `.env`, hors Git.
  Le bot pousse avec mes droits, ce qui est plus large que nécessaire.
- **Gate humaine** : avec `CT_AUTO_RELEASE=1`, aucune personne ne valide avant la prod.
- **Retour arrière** : prévu si l'analyse du canary échoue. Il n'a pas été déclenché
  pendant cette démo.
- **Auto-réparation** : un canary modifié à la main (50) est revenu à 100 grâce à Argo CD.
- **Incidents** : staging bloqué en Progressing, résolu en redémarrant
  `kserve-controller-manager` (cause non prouvée). Au premier cycle CT, le run `a1955535`
  a échoué (run MLflow de dérive introuvable, cause non prouvée) ; le run `bb1d7394` a réussi.
- **SonarCloud** : en échec sur les PR ; ses points de sécurité restent à examiner.

- **Exposition** : le webhook écoute sur `127.0.0.1:8095`, pas sur une adresse publique.
- **Retour arrière détaillé** : pour le trafic, revenir à la révision stable ; dans Git,
  annuler le commit (`git revert`) ; dans MLflow, l'alias `@champion` change avant le canary,
  il faut donc vérifier qu'il revient aussi à l'ancienne version (non testé).
- **Secrets** : le jeton du webhook est dans `.env`, la configuration locale de DVC dans
  `.dvc/config.local`, tous deux hors Git. Ils sont lisibles par qui accède à mon poste.

## 5. Différences avec la prod

- Gérer les secrets avec un gestionnaire dédié.
- Exécuter le bot dans le cluster, avec des droits limités au dépôt.
- Passer par des pull requests avec validation humaine.
- Garder un journal d'audit des décisions et des déploiements.
- Analyser le canary avec des métriques (erreurs, latence, métriques métier).
- Mesurer la dérive sur le trafic réel au lieu de la simuler.

- Séparer staging et prod dans des environnements distincts.
- Prévoir un plan de reprise après sinistre (DR) : sauvegardes et restauration testée.
- Ré-entraîner sur des données réellement récentes et étiquetées.

## 6. Captures d'écran

### Argo CD : applications Synced et Healthy
![Argo CD](captures-m6/argocd.png)

### Run KFP 6350fc16 réussi
![KFP](captures-m6/kfp.png)

### GitHub Actions : commit 229c457
![Actions](captures-m6/actions.png)

### Canary 10 % puis promotion (journal du webhook)
La capture `kubectl get isvc` à 90/10 a été manquée : le journal la remplace.

![Canary](captures-m6/canary.png)
