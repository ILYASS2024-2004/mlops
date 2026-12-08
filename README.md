# 🏠 California Housing Price Prediction — Projet MLOps Complet (Production-Ready)

> **De l’expérimentation en notebook (MLOps Niveau 0) à une architecture MLOps professionnelle, reproductible, testée, conteneurisée et monitorée.**

Ce dépôt transforme le TP d’origine ([`notebooks/Lab_1_Regression_ILIA_V2.ipynb`](notebooks/Lab_1_Regression_ILIA_V2.ipynb)) en un **vrai projet MLOps industriel** qui prédit le prix médian des logements en Californie (`MedHouseVal`) à partir de 8 caractéristiques socio-économiques et géographiques.

Ce `README` est conçu pour être **compréhensible étape par étape, même si tu débutes complètement en MLOps**.

---

## 📑 Table des matières

1. [C’est quoi le MLOps ? (Explication simple pour débutant)](#1-cest-quoi-le-mlops--explication-simple-pour-débutant)
2. [Avant / Après : ce qui a changé par rapport au notebook](#2-avant--après--ce-qui-a-changé-par-rapport-au-notebook)
3. [Les 5 bugs et fuites de données (Data Leakage) corrigés](#3-les-5-bugs-et-fuites-de-données-data-leakage-corrigés)
4. [Architecture globale du projet (Schéma + rôle de chaque fichier)](#4-architecture-globale-du-projet-schéma--rôle-de-chaque-fichier)
5. [Guide pratique Étape par Étape (de zéro jusqu’à la production)](#5-guide-pratique-étape-par-étape-de-zéro-jusquà-la-production)
   - [Étape 0 — Installation](#étape-0--installation)
   - [Étape 1 — Préparation et validation des données (Data Quality Gate)](#étape-1--préparation-et-validation-des-données-data-quality-gate)
   - [Étape 2 — Entraînement du modèle + suivi MLflow](#étape-2--entraînement-du-modèle--suivi-mlflow)
   - [Étape 3 — Évaluation finale & Quality Gates](#étape-3--évaluation-finale--quality-gates)
   - [Étape 4 — Détection du Data Drift (Monitoring ML)](#étape-4--détection-du-data-drift-monitoring-ml)
   - [Étape 5 — Lancer l’API de prédiction FastAPI & tester en direct](#étape-5--lancer-lapi-de-prédiction-fastapi--tester-en-direct)
   - [Étape 6 — Lancer les tests automatisés et la qualité de code](#étape-6--lancer-les-tests-automatisés-et-la-qualité-de-code)
   - [Étape 7 — Tout déployer avec Docker & Docker Compose](#étape-7--tout-déployer-avec-docker--docker-compose)
   - [Étape 8 — Pipelines reproductibles (DVC) et CI/CD (GitHub Actions)](#étape-8--pipelines-reproductibles-dvc-et-cicd-github-actions)
6. [Résultats réels et performances mesurées](#6-résultats-réels-et-performances-mesurées)
7. [Modifier une expérience sans toucher au code Python (`params.yaml`)](#7-modifier-une-expérience-sans-toucher-au-code-python-paramsyaml)
8. [Glossaire MLOps pour débutants](#8-glossaire-mlops-pour-débutants)

---

## 1. C’est quoi le MLOps ? (Explication simple pour débutant)

Imagine la différence entre :
- **Cuisiner une recette une fois chez toi dans un cahier** → c’est un **Notebook Jupyter** (Data Science pure). Ça fonctionne sur ton PC, aujourd’hui, avec tes données d’exemple.
- **Ouvrir un restaurant qui sert 1 000 clients par jour avec contrôle d’hygiène, recette standardisée, fiches de suivi et alertes si un ingrédient change de qualité** → c’est le **MLOps** (*Machine Learning Operations*).

En pratique, un modèle de Machine Learning dans un notebook ne peut pas être utilisé par une application web ou mobile. Le **MLOps** apporte 6 garanties indispensables :

1. **Reproductibilité** : n’importe qui peut relancer l’entraînement et obtenir exactement le même modèle grâce à `params.yaml`, aux seeds fixées et au pipeline automatisé.
2. **Qualité & Fiabilité** : les données invalides sont bloquées automatiquement (*Data Quality Gate*) et un modèle moins performant est bloqué avant la mise en production (*Model Quality Gate*).
3. **Traçabilité** : chaque entraînement (hyperparamètres, erreurs RMSE/MAE/R², artefacts) est enregistré dans **MLflow**.
4. **Mise à disposition (Serving)** : le modèle est exposé via une **API REST FastAPI** rapide et documentée automatiquement (Swagger UI).
5. **Portabilité (Docker)** : l’application tourne exactement de la même manière sur Windows, Mac, Linux ou dans le Cloud.
6. **Surveillance (Monitoring)** : une fois en production, on surveille la santé technique (**Prometheus**) et la dérive des données réelles (**Data Drift** via test de Kolmogorov-Smirnov & PSI).

---

## 2. Avant / Après : ce qui a changé par rapport au notebook

| Critère | ❌ Avant (`Lab_1_Regression_ILIA_V2.ipynb`) | ✅ Maintenant (Architecture MLOps Pro) |
| :--- | :--- | :--- |
| **Structure du code** | 1 seul notebook de 65 cellules mélangées | Package Python modulaire (`src/housing_mlops/`) avec 1 responsabilité par fichier |
| **Configuration** | Hyperparamètres codés en dur partout | 1 seul fichier centralisé [`params.yaml`](params.yaml) |
| **Data Leakage** | 4 fuites de données critiques avant le split | **0 fuite** : split strict d’abord, `fit()` uniquement sur `train` |
| **Prétraitement en prod** | Scaler et Feature Engineering non sauvegardés | `sklearn.pipeline.Pipeline` complet sauvegardé dans `models/preprocessor.joblib` |
| **Suivi d’expériences** | Tableaux `print()` perdus à la fermeture | **MLflow** (base SQLite locale + interface web graphique) |
| **Validation qualité** | Aucune vérification automatique | **Data Quality Gate** + **Model Quality Gate** (échec automatique si sous les seuils) |
| **Serving / Inférence** | Impossible d’appeler le modèle depuis une app | API **FastAPI** (`/predict`, `/predict/batch`, `/health`, `/model-info`, `/metrics`) + validation **Pydantic** |
| **Tests & Qualité** | 0 test, 0 linter | **19 tests `pytest`** + linting **`ruff`** + pipeline **GitHub Actions CI/CD** |
| **Déploiement** | Manuel sur Colab | **`Dockerfile`** + **`docker-compose.yml`** (API + MLflow + Prometheus) + **`dvc.yaml`** |
| **Monitoring** | Aucun | Métriques temps réel **Prometheus** + rapport de **Data Drift** (JSON + tableau de bord HTML) |

---

## 3. Les 5 bugs et fuites de données (Data Leakage) corrigés

> **C’est quoi le *Data Leakage* (fuite de données) ?**  
> C’est comme réviser un examen en ayant déjà vu le sujet de l’examen final : tu as une super note à l’entraînement, mais le jour où un vrai client arrive en production, le modèle se trompe beaucoup plus que prévu !

Voici les **5 défauts précis** trouvés dans le notebook d’origine et leur correction exacte :

| # | Défaut dans le notebook d’origine | Pourquoi c’était dangereux en production | Correction apportée |
| :-: | :--- | :--- | :--- |
| **1** | **Cellule 17 (`GeoAxis`)** : la `LinearRegression` sur `(Latitude, Longitude) -> MedHouseVal_log` était entraînée sur **tout le dataset** avant `train_test_split`. | Les prix du jeu de test ont servi à construire une feature ! Le score test était artificiellement gonflé. | Dans [`src/housing_mlops/features.py`](src/housing_mlops/features.py), `HousingFeatureEngineer.fit(X_train, y_train_log)` apprend `geo_regressor_` **uniquement sur `train`**. |
| **2** | **Cellule 18 (`add_features`)** : le calcul d’asymétrie (`skew > 1`) et les médianes (`fillna`) étaient calculés sur tout le dataset. | **Training-Serving Skew garanti !** En production, quand une API reçoit **1 seule maison**, `df.skew()` vaut `NaN` → les colonnes `_log1p` disparaissent et l’API plante ! | `skewed_cols_` et `medians_` sont figés pendant `fit()` sur `train` puis réappliqués à l’identique dans `transform()` (vérifié par le test `test_single_row_inference_matches_batch_inference_no_skew`). |
| **3** | **Cellule 18 (`Bedrooms_per_room`)** : `df["Bedrooms_per_room"] = df["AveRooms"] / df["AveBedrms"]`. | Formule inversée : cela calculait le nombre de pièces par chambre au lieu du ratio chambres/pièces. | Corrigé en `AveBedrms / AveRooms` (avec protection anti-division par zéro `EPSILON`) et verrouillé par un test unitaire dédié. |
| **4** | **Cellules 25 & 53 (`StandardScaler` & K-Fold CV)** : le scaler n’était jamais sauvegardé, et en K-Fold CV il n’était pas ré-entraîné par fold. | Impossible de normaliser de nouvelles données en production ; fuite entre folds de validation croisée. | Le scaler est encapsulé avec le Feature Engineering dans un `sklearn.pipeline.Pipeline` sérialisé (`models/preprocessor.joblib`), et ré-entraîné dans chaque fold dans `run_leak_free_kfold_cv()`. |
| **5** | **Cellules 44 & 48** : les fonctions de coût et optimiseurs étaient comparés directement sur `X_test_scaled`. | Le jeu de test ne doit **jamais** servir à choisir le modèle, sinon on sur-ajuste le test. | Séparation stricte : `train.py` utilise uniquement `train` + `val` ; `evaluate.py` touche `test.csv` **une seule fois** à la fin. |

---

## 4. Architecture globale du projet (Schéma + rôle de chaque fichier)

### 🔄 Flux MLOps de bout en bout

```mermaid
flowchart LR
    A["1. Données brutes<br/>California Housing<br/>(data.py)"] --> B{"Data Quality Gate<br/>Colonnes, NaN, Inf,<br/>Bornes Californie"}
    B -->|Valide| C["Split strict<br/>Train 64% / Val 16% / Test 20%"]
    C --> D["2. Pipeline Scikit-Learn<br/>HousingFeatureEngineer + StandardScaler<br/>(fit sur Train uniquement)"]
    D --> E["3. Entraînement MLP<br/>Huber + RMSProp + EarlyStopping<br/>(train.py)"]
    E --> F[("MLflow Tracking<br/>Params, Métriques,<br/>Artefacts")]
    E --> G["Artefacts figés<br/>preprocessor.joblib<br/>mlp_model.joblib"]
    G --> H["4. Évaluation Test<br/>RMSE, MAE, R², Résidus<br/>(evaluate.py)"]
    H --> I{"Model Quality Gate<br/>RMSE <= 0.52<br/>MAE <= 0.35<br/>R² >= 0.79"}
    I -->|PASS| J["5. API FastAPI<br/>+ Pydantic + Docker<br/>(/predict, /health)"]
    I -->|FAIL| K["Blocage CI/CD<br/>Modèle rejeté"]
    J --> L["6. Observabilité<br/>Prometheus /metrics<br/>+ Data Drift KS/PSI"]
```

### 📂 Arborescence expliquée fichier par fichier

```text
MLOPS/
├── params.yaml                         # 🎛️ Tous les paramètres (split, features, hyperparamètres, seuils)
├── dvc.yaml                            # 🔗 Définition du pipeline reproductible DVC en 4 étapes
├── pyproject.toml                      # 📦 Configuration du package Python, pytest et ruff
├── requirements.txt                    # 📋 Liste des bibliothèques Python nécessaires
├── Makefile                            # ⚡ Raccourcis en 1 commande (make pipeline, make serve, make test)
├── Dockerfile                          # 🐳 Recette pour empaqueter l'API dans un conteneur léger
├── docker-compose.yml                  # 🏗️ Lance toute la stack (API + MLflow UI + Prometheus)
├── .github/workflows/ci.yml            # 🤖 Pipeline CI/CD GitHub Actions (lint -> tests -> train -> Docker)
│
├── notebooks/
│   └── Lab_1_Regression_ILIA_V2.ipynb  # 📓 Notebook pédagogique d'origine (archivé comme référence)
│
├── monitoring/
│   └── prometheus.yml                  # 📈 Configuration de collecte des métriques de l'API par Prometheus
│
├── src/housing_mlops/                  # 🧠 Code source modulaire de production
│   ├── config.py                       #    Charge params.yaml proprement
│   ├── data.py                         #    Télécharge, valide (Quality Gate) et découpe train/val/test
│   ├── features.py                     #    Transformer Scikit-Learn sans data leakage + StandardScaler
│   ├── model.py                        #    Réseau de neurones MLP (He init, ReLU, Huber, RMSProp/Adam, EarlyStopping)
│   ├── train.py                        #    Entraîne baselines + MLP (+ CV optionnelle) et logge dans MLflow
│   ├── evaluate.py                     #    Évalue sur test, analyse les résidus par quantile et vérifie les Quality Gates
│   ├── predict.py                      #    Moteur d'inférence unitaire & batch (0 Training-Serving Skew)
│   ├── monitoring.py                   #    Détection de Data Drift (test KS + PSI) -> rapport JSON & HTML
│   └── api/
│       ├── schemas.py                  #    Contrats d'entrée/sortie Pydantic (rejette automatiquement les requêtes invalides)
│       └── main.py                     #    Serveur FastAPI (/health, /model-info, /predict, /predict/batch, /metrics)
│
├── tests/                              # ✅ Suite de 19 tests automatisés (pytest)
│   ├── conftest.py                     #    Données synthétiques et mini-modèle partagés entre tests
│   ├── test_data.py                    #    Teste la validation des données et la reproductibilité du split
│   ├── test_features.py                #    Prouve l'absence de data leakage, de skew 1-ligne et le fix Bedrooms_per_room
│   ├── test_model.py                   #    Teste l'entraînement MLP, sauvegarde/chargement et Quality Gates
│   ├── test_monitoring.py              #    Vérifie que l'alerte Drift se déclenche quand les données changent
│   └── test_api.py                     #    Teste tous les endpoints FastAPI, les erreurs 422 et /metrics
│
├── data/                               # 💾 Généré à l'exécution (ignoré par Git) : raw/ et processed/
├── models/                             # 💾 Généré à l'exécution (ignoré par Git) : preprocessor.joblib, mlp_model.joblib
└── reports/                            # 📊 Généré à l'exécution : data_summary.json, evaluation_report.json, drift_report.html
```

---

## 5. Guide pratique Étape par Étape (de zéro jusqu’à la production)

Suis ces étapes dans l’ordre dans ton terminal (à la racine du dossier `MLOPS/`).

### Étape 0 — Installation

**Prérequis** : Python **3.10+** (testé avec Python 3.12), Git, et Docker (optionnel pour l’étape 7).

#### Option A : Windows (PowerShell)
```powershell
# 1. Créer un environnement virtuel isolé (recommandé pour ne rien casser sur ton PC)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Installer le projet et toutes ses dépendances (incluant pytest, ruff, mlflow, fastapi)
pip install --upgrade pip
pip install -e ".[dev]"
```

#### Option B : Linux / macOS
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

> **Pourquoi `pip install -e ".[dev]"` ?**  
> L’option `-e` (*editable*) installe notre dossier `src/housing_mlops` comme un vrai package Python importable partout sans bricoler `sys.path`, et `[dev]` ajoute `pytest`, `httpx` et `ruff`.

---

### Étape 1 — Préparation et validation des données (Data Quality Gate)

```bash
python -m housing_mlops.data --config params.yaml
```

**Ce qui se passe sous le capot :**
1. Télécharge le dataset officiel *California Housing* (20 640 quartiers, 8 variables explicatives + la cible `MedHouseVal`).
2. Exécute le **Data Quality Gate** (`validate_dataframe`) : vérifie qu’aucune colonne ne manque, qu’il n’y a aucun `NaN` ou `±inf`, et que toutes les valeurs respectent les bornes géographiques/métier définies dans `params.yaml`.
3. Découpe proprement les données **avant toute transformation** :
   - `data/processed/train.csv` : **13 209 lignes** (64 %)
   - `data/processed/val.csv` : **3 303 lignes** (16 %)
   - `data/processed/test.csv` : **4 128 lignes** (20 % — mis de côté et jamais vu pendant l’entraînement !)
4. Écrit le résumé dans `reports/data_summary.json`.

---

### Étape 2 — Entraînement du modèle + suivi MLflow

```bash
python -m housing_mlops.train --config params.yaml
```

**Ce qui se passe sous le capot :**
1. **Feature Engineering sans fuite** : apprend `GeoAxis`, les colonnes asymétriques (`skew > 1`), les médianes d’imputation et le `StandardScaler` **strictement sur `train.csv`**, produisant **19 features** propres.
2. **Baselines automatiques** : entraîne `DummyRegressor` (moyenne) et `LinearRegression` pour disposer de points de référence objectifs.
3. **Entraînement du MLP** (`4 couches x 128 neurones`, ReLU, init He, régularisation L2 `1e-4`, loss `Huber`, optimiseur `RMSProp`, `ReduceLROnPlateau` + `EarlyStopping` sur `val.csv`).
4. **Sauvegarde du bundle complet de production** dans `models/` :
   - `models/preprocessor.joblib` (le pipeline Feature Engineering + Scaler)
   - `models/mlp_model.joblib` (les poids et la configuration du MLP)
   - `models/model_metadata.json` (date, version, hyperparamètres, métriques, ID MLflow)
5. **Enregistrement dans MLflow** (`mlflow.db` + `mlruns/`).

#### 🔍 Visualiser tes expériences dans l’interface graphique MLflow
Lance cette commande dans un terminal :
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Puis ouvre **[http://127.0.0.1:5000](http://127.0.0.1:5000)** dans ton navigateur : tu verras tous tes runs, leurs paramètres, leurs métriques comparées et les artefacts téléchargeables !

---

### Étape 3 — Évaluation finale & Quality Gates

```bash
python -m housing_mlops.evaluate --config params.yaml
```

**Ce qui se passe sous le capot :**
1. Charge `models/preprocessor.joblib` + `models/mlp_model.joblib` et les applique sur `data/processed/test.csv` (données jamais vues).
2. Convertit les prédictions de l’échelle `log1p` vers l’échelle réelle (`expm1`, en centaines de milliers de dollars) et calcule **RMSE**, **MAE** et **R²**.
3. Calcule l’**analyse des résidus par quantile de prix** (5 tranches de prix, du moins cher au plus cher) et sauvegarde tout dans `reports/evaluation_report.json`.
4. Applique le **Model Quality Gate** défini dans `params.yaml` :
   - `RMSE <= 0.52`
   - `MAE <= 0.35`
   - `R² >= 0.79`
   - Si un seul seuil échoue, le script s’arrête avec un **code d’erreur 1**, ce qui bloque automatiquement le déploiement en CI/CD !

---

### Étape 4 — Détection du Data Drift (Monitoring ML)

```bash
python -m housing_mlops.monitoring --config params.yaml
```

> **C’est quoi le *Data Drift* ?**  
> Avec le temps (inflation, nouveaux quartiers, crise économique), les nouvelles données en production ne ressemblent plus à celles de l’entraînement. Même sans connaître les vrais prix futurs, le monitoring compare la distribution des entrées d’entraînement (`reference`) à celle des nouvelles données (`current`).

**Comment ça fonctionne :**
- Pour chacune des 8 features brutes, le module calcule :
  - le **test de Kolmogorov-Smirnov (KS-test)** (`ks_statistic` & `ks_pvalue`),
  - le **PSI (*Population Stability Index*)** :
    - `PSI < 0.10` → 🟢 **OK** (distribution stable)
    - `0.10 <= PSI < 0.20` → 🟠 **WARNING** (dérive modérée à surveiller)
    - `PSI >= 0.20` → 🔴 **ALERT** (dérive importante → ré-entraînement recommandé !)
- Génère **2 rapports** :
  - `reports/drift_report.json` (exploitable par un script/alerte automatique)
  - **`reports/drift_report.html`** (double-clique dessus pour l’ouvrir dans ton navigateur comme un tableau de bord visuel !)

> Tu peux aussi comparer n’importe quel nouveau fichier CSV de production :
> ```bash
> python -m housing_mlops.monitoring --reference data/processed/train.csv --current mon_nouveau_batch.csv
> ```

---

### Étape 5 — Lancer l’API de prédiction FastAPI & tester en direct

Lance le serveur API :
```bash
uvicorn housing_mlops.api.main:app --host 0.0.0.0 --port 8000 --reload
```

#### 🖥️ Utiliser l’interface Web ou Swagger UI
- **Interface utilisateur (Application de prédiction)** : ouvre **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)** dans ton navigateur (formulaire interactif en français, exemples San Francisco / Los Angeles / Vallée Centrale, affichage du prix estimé en `$` et métriques du modèle).
- **Documentation API interactive (Swagger UI)** : ouvre **[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)** pour tester directement les appels JSON (`POST /predict` → `Try it out` → `Execute`).

#### 💻 Tester en ligne de commande

**1. Vérifier que le serveur et le modèle sont prêts (`/health`) :**
```bash
curl http://127.0.0.1:8000/health
```

**2. Prédire le prix d’un quartier (`/predict`) — PowerShell :**
```powershell
$body = @{
    MedInc = 8.3252
    HouseAge = 41.0
    AveRooms = 6.9841
    AveBedrms = 1.0238
    Population = 322.0
    AveOccup = 2.5556
    Latitude = 37.88
    Longitude = -122.23
} | ConvertTo-Json

Invoke-RestMethod -Uri "http://127.0.0.1:8000/predict" -Method Post -ContentType "application/json" -Body $body
```

**Ou avec `curl` (Linux / macOS / Git Bash) :**
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "MedInc": 8.3252,
    "HouseAge": 41.0,
    "AveRooms": 6.9841,
    "AveBedrms": 1.0238,
    "Population": 322.0,
    "AveOccup": 2.5556,
    "Latitude": 37.88,
    "Longitude": -122.23
  }'
```

**Exemple de réponse JSON :**
```json
{
  "predicted_med_house_val": 4.2153,
  "predicted_price_usd": 421530.0,
  "model_version": "a1b2c3d4e5f6..."
}
```

**3. Tester la protection Pydantic (donnée absurde → erreur `422` automatique) :**
Si tu envoies `"Latitude": 10.0` (hors de la Californie), l’API rejette proprement la requête avec le code HTTP `422 Unprocessable Entity` **avant même d’appeler le modèle**.

**4. Tous les endpoints disponibles :**
| Endpoint | Méthode | Rôle |
| :--- | :---: | :--- |
| `/health` | `GET` | Vérifie si l’API tourne et si le modèle est chargé en mémoire |
| `/model-info` | `GET` | Retourne les métadonnées, hyperparamètres et scores du modèle actif |
| `/predict` | `POST` | Prédiction temps réel pour **1 quartier** |
| `/predict/batch` | `POST` | Prédiction en lot (jusqu’à **1 000 quartiers** par appel) |
| `/metrics` | `GET` | Métriques **Prometheus** (nombre de requêtes, latence, histogramme des prix prédits) |
| `/docs` | `GET` | Documentation interactive Swagger UI |

---

### Étape 6 — Lancer les tests automatisés et la qualité de code

En MLOps, on ne fait jamais confiance à « ça a marché une fois ». On exécute des tests automatiques à chaque modification :

```bash
# 1. Vérifier la propreté du code (style, imports, erreurs statiques)
ruff check src tests

# 2. Exécuter les 19 tests unitaires et d'intégration
pytest -v
```

**Ce que couvrent nos 19 tests :**
- `tests/test_data.py` : rejet des colonnes manquantes, `NaN`, `±inf`, valeurs hors bornes, et reproductibilité du split.
- `tests/test_features.py` : preuve mathématique qu’il n’y a **aucun data leakage**, qu’une prédiction sur **1 seule ligne** donne le même résultat que sur un batch (**0 Training-Serving Skew**), et que le bug `Bedrooms_per_room` est corrigé.
- `tests/test_model.py` : entraînement MLP avec poids (`sample_weight`), sauvegarde/rechargement identique au millième près, Quality Gates (pass/fail), et analyse des résidus.
- `tests/test_monitoring.py` : absence de fausse alerte sur données identiques + déclenchement de `RETRAIN_MODEL` sur données dérivées.
- `tests/test_api.py` : tests complets de `/health`, `/model-info`, `/predict`, `/predict/batch`, rejet `422` et présence des compteurs Prometheus sur `/metrics`.

---

### Étape 7 — Tout déployer avec Docker & Docker Compose

Une fois que les artefacts existent dans `models/` (après l’étape 2), tu peux démarrer **toute l’infrastructure MLOps** en une seule commande :

```bash
docker compose up --build
```

Cela démarre 3 conteneurs interconnectés :
- 🚀 **API FastAPI** → [http://localhost:8000/docs](http://localhost:8000/docs)
- 📊 **MLflow UI** → [http://localhost:5000](http://localhost:5000)
- 📈 **Prometheus** (collecte `/metrics` toutes les 15s) → [http://localhost:9090](http://localhost:9090)

Pour tout arrêter proprement :
```bash
docker compose down
```

---

### Étape 8 — Pipelines reproductibles (DVC) et CI/CD (GitHub Actions)

- **DVC (`dvc.yaml`)** : si tu installes DVC (`pip install dvc`), une seule commande **`dvc repro`** ré-exécute uniquement les étapes dont le code, les données ou `params.yaml` ont changé (`prepare` → `train` → `evaluate` → `drift`).
- **GitHub Actions (`.github/workflows/ci.yml`)** : à chaque `git push` ou Pull Request sur GitHub, deux jobs s’exécutent automatiquement :
  1. `code-quality-and-tests` : vérifie `ruff` + exécute les 19 tests `pytest`.
  2. `ml-pipeline-and-quality-gate` : exécute `data` → `train` → `evaluate` (Quality Gate bloquant) → `monitoring`, publie les rapports en artefacts GitHub, et vérifie la construction de l’image Docker !

---

## 6. Résultats réels et performances mesurées

Résultats mesurés en exécutant le pipeline complet **sans aucune fuite de données** (`train=13 209`, `val=3 303`, `test=4 128`, EarlyStopping à l’epoch 71) :

| Modèle | Jeu évalué | RMSE ($100k) | MAE ($100k) | Erreur moyenne en $ | R² | Statut |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DummyRegressor` (moyenne) | Validation | 1.1750 | 0.9258 | ~92 580 $ | -0.0005 | Baseline naïve |
| `LinearRegression` (baseline) | Validation | 0.6517 | 0.4669 | ~46 690 $ | 0.6923 | Baseline linéaire |
| **`HousingMLP` (4×128, Huber, RMSProp)** | **Test (jamais vu)** | **0.5051** | **0.3258** | **~32 580 $** | **0.8053** | ✅ **Quality Gate PASSED** |

### 📊 Analyse des résidus par tranche de prix (Test set)

| Tranche de prix réel ($100k) | Nb quartiers | MAE | RMSE | Erreur moyenne (`vrai - prédit`) | Interprétation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `(0.149, 1.069]` (bas) | 826 | 0.1735 | 0.2678 | -0.1219 | Très précis (~17 350 $ d’erreur) |
| `(1.069, 1.577]` | 827 | 0.2389 | 0.3560 | -0.1016 | Précis (~23 890 $) |
| `(1.577, 2.071]` (médian) | 824 | 0.2650 | 0.3903 | -0.0861 | Précis (~26 500 $) |
| `(2.071, 2.874]` | 825 | 0.3381 | 0.4605 | +0.0328 | Très bien centré |
| `(2.874, 5.000]` (haut de gamme) | 826 | 0.6136 | 0.8442 | +0.4291 | Légère sous-estimation des biens très chers (d’où l’option `weighted_training` !) |

**Monitoring Data Drift (Train vs Test)** : `0 / 8` features en dérive → statut **`NO_ACTION_NEEDED`**.

**Interprétation simple pour un débutant :**
- **MAE** (*Mean Absolute Error*) : en moyenne, notre modèle se trompe d’environ **32 580 $** sur le prix d’une maison californienne (contre ~92 580 $ pour une prédiction naïve).
- **RMSE** : pénalise davantage les grosses erreurs (notamment sur les biens luxueux plafonnés à 500 000 $ dans le dataset).
- **R²** : un score de **0.8053** signifie que le modèle explique **80,5 % de la variance** des prix immobiliers sur des données jamais vues.

---

## 7. Modifier une expérience sans toucher au code Python (`params.yaml`)

L’un des grands principes MLOps est de **séparer le code de la configuration**. Tu peux tester de nouvelles expériences en éditant uniquement [`params.yaml`](params.yaml) :

- **Activer la régression pondérée sur les maisons chères (Section 19 du notebook)** :
  ```yaml
  model:
    weighted_training:
      enabled: true
      rich_weight_alpha: 3.0
  ```
- **Activer la validation croisée 5-Fold sans data leakage (Section 16 du notebook)** :
  ```yaml
  model:
    cross_validation:
      enabled: true
      n_splits: 5
  ```
- **Changer d’optimiseur ou de fonction de coût** :
  ```yaml
  model:
    training:
      optimizer: "Adam"    # ou "RMSProp"
      loss: "mae"          # "huber", "mse" ou "mae"
  ```

Relance ensuite `python -m housing_mlops.train && python -m housing_mlops.evaluate` et compare tes deux runs côte à côte dans **MLflow UI** !

---

## 8. Glossaire MLOps pour débutants

| Terme | Définition ultra-simple |
| :--- | :--- |
| **Artefact** | Fichier produit par le pipeline (modèle entraîné `.joblib`, scaler, rapport JSON/HTML). |
| **CI/CD** | *Continuous Integration / Continuous Delivery* : robots (ex. GitHub Actions) qui testent, entraînent et construisent automatiquement ton projet à chaque `git push`. |
| **Data Drift** | Changement statistique des données réelles en production par rapport aux données d’entraînement. |
| **Data Leakage** | Fuite d’informations du jeu de test vers l’entraînement (fausse les résultats et fait chuter la perf en prod). |
| **Docker** | Boîte hermétique (*conteneur*) qui embarque Python, les bibliothèques, le code et le modèle pour tourner partout à l’identique. |
| **DVC** | *Data Version Control* : le « Git pour les données et les pipelines ML ». |
| **Experiment Tracking** | Carnet de bord automatique (MLflow) qui garde l’historique de tous tes essais et leurs scores. |
| **FastAPI** | Framework Python moderne permettant d’exposer un modèle ML sur internet via des requêtes HTTP JSON. |
| **PSI** | *Population Stability Index* : indicateur chiffré mesurant l’ampleur du Data Drift (`> 0.20` = alerte). |
| **Pydantic** | Garde-fou qui vérifie automatiquement le type et les bornes des données reçues par l’API. |
| **Quality Gate** | Barrière automatique qui bloque des données corrompues ou un modèle pas assez précis. |
| **Training-Serving Skew** | Différence entre la manière dont les données sont préparées à l’entraînement et en production (évitée ici en sauvegardant le `Pipeline` Scikit-Learn complet). |
