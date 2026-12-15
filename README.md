# AI4CS : Détection des courriels de phishing et de spam à l'aide de l'intelligence artificielle

## 1. Introduction

Le phishing (hameçonnage) est une technique d'ingénierie sociale qui consiste à usurper l'identité d'une personne ou d'un organisme de confiance afin d'inciter une victime à divulguer des informations sensibles ou à effectuer une action dangereuse.

Le développement de l'intelligence artificielle générative introduit de nouveaux défis : elle peut faciliter la production de messages frauduleux convaincants et personnalisés.

Ce projet étudie l'utilisation de l'intelligence artificielle et du Machine Learning pour analyser et classifier les courriels.

**Précision sur les données :** la classe 0 représente les courriels légitimes (*ham*), tandis que la classe 1 regroupe les courriels de phishing et de spam. Le modèle ne distingue donc pas nécessairement le phishing du spam commercial.

## 2. Objectifs

- Comprendre les fondamentaux de l'intelligence artificielle et du Machine Learning.
- Étudier le phishing et le spear-phishing.
- Analyser l'impact de l'IA générative sur les attaques par courriel.
- Explorer les méthodes de détection fondées sur le Machine Learning.
- Entraîner et évaluer un modèle de classification.
- Analyser les faux positifs et les faux négatifs.
- Étudier la capacité de généralisation du modèle à de nouvelles sources de données.

## 3. Travaux pratiques

La partie pratique comprend :

- Téléchargement et exploration du jeu de données.
- Validation et prétraitement des données.
- Extraction des caractéristiques textuelles avec TF-IDF.
- Entraînement d'un modèle Logistic Regression.
- Évaluation avec Accuracy, Precision, Recall, F1-score et ROC-AUC.
- Étude et sélection du seuil de décision à partir des données de validation.
- Évaluation sur une source absente de l'entraînement.

## 4. Jeu de données

Le projet utilise le jeu de données Hugging Face :

`puyang2025/seven-phishing-email-datasets`

- Configuration utilisée : `train`
- Nombre initial d'enregistrements : **162 413**
- Nombre de sources : **7**
- Étiquettes : 0 (légitime), 1 (phishing/spam)

Sources : Assassin, CEAS-08, Enron, Ling, TREC-05, TREC-06 et TREC-07.

Après le prétraitement, quatre courriels dont le corps était vide sont supprimés. Le jeu de données préparé contient donc **162 409 courriels**.

Les données sont conservées localement et exclues du dépôt Git.

## 5. Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Git et GitHub

## 6. Méthodologie et résultats expérimentaux

Deux expériences complémentaires sont réalisées afin d'évaluer les performances du modèle.

### 6.1. Évaluation avec découpage aléatoire stratifié

Le jeu de données préparé est divisé en trois ensembles :

| Ensemble | Proportion |
|---|---:|
| Entraînement | 60 % |
| Validation | 20 % |
| Test | 20 % |

La vectorisation TF-IDF utilise un vocabulaire limité à 20 000 caractéristiques (`max_features=20000`). Le vocabulaire est appris uniquement sur les données d'entraînement afin d'éviter les fuites de données (*data leakage*).

Le modèle Logistic Regression est entraîné sur l'ensemble d'entraînement. Le seuil de décision est ensuite sélectionné à partir des performances obtenues sur l'ensemble de validation.

**Résultats sur l'ensemble de test :**

- Accuracy : **97,58 %**
- ROC-AUC : **0,9966**
- Precision (classe 1) : **0,97**
- Recall (classe 1) : **0,98**
- F1-score (classe 1) : **0,97**

Le seuil sélectionné sur l'ensemble de validation est **0,5**.

### 6.2. Évaluation sur une source non vue — TREC-07

Cette deuxième expérience vise à mesurer la capacité de généralisation du modèle (*generalization*) sur une source de données absente de l'entraînement.

La source **TREC-07** est entièrement réservée au test.

- Sources utilisées pour le développement et l'entraînement : Assassin, CEAS-08, Enron, Ling, TREC-05 et TREC-06.
- Données d'entraînement final : **119 445 courriels**.
- Données de test TREC-07 : **42 964 courriels**.

Une partie des six sources est d'abord réservée à la validation. Le seuil de décision est sélectionné à partir de cette validation, puis le modèle final est réentraîné sur l'ensemble des six sources.

TREC-07 n'est utilisé ni pour l'entraînement ni pour la sélection du seuil.

**Résultats sur TREC-07 :**

- Accuracy : **90,63 %**
- ROC-AUC : **0,9704**
- Precision (classe 1) : **0,93**
- Recall (classe 1) : **0,90**
- F1-score (classe 1) : **0,91**

Le seuil sélectionné sur les données de validation est **0,5**.

### 6.3. Analyse des résultats

Les résultats montrent une différence entre l'évaluation avec découpage aléatoire et l'évaluation sur une source entièrement absente de l'entraînement.

L'Accuracy passe de 97,58 % à 90,63 % lors de l'évaluation sur TREC-07.

Cette diminution souligne l'importance de tester un modèle sur des données provenant de sources différentes de celles utilisées pendant son apprentissage.

Elle met également en évidence les limites d'une évaluation reposant uniquement sur un découpage aléatoire.

## 7. Structure du dépôt

Le dépôt est organisé de la manière suivante :

```text
AI4CS-Phishing-Detection/
│
├── datasets/
│   ├── raw/
│   └── processed/
│
├── docs/
├── notebooks/
├── presentation/
├── results/
│
├── src/
│   ├── README.md
│   ├── data_validation.py
│   ├── data_preprocessing.py
│   ├── feature_extraction.py
│   └── source_evaluation.py
│
├── .gitignore
├── README.md
├── download_dataset.py
└── explore_dataset.py
```

Les dossiers `datasets/raw/` et `datasets/processed/` contiennent les données locales et sont exclus du versionnement Git.

### Scripts principaux

| Script | Description |
|---|---|
| `download_dataset.py` | Télécharge le jeu de données depuis Hugging Face et l'enregistre au format Parquet. |
| `explore_dataset.py` | Effectue une analyse exploratoire (*Exploratory Data Analysis – EDA*) : dimensions, colonnes, valeurs manquantes, doublons, distribution des classes et analyse par source. |
| `src/data_validation.py` | Vérifie la structure et la qualité des données. |
| `src/data_preprocessing.py` | Nettoie et prépare le contenu des courriels pour la classification. |
| `src/feature_extraction.py` | Réalise la vectorisation TF-IDF, l'entraînement et l'évaluation du modèle principal. |
| `src/source_evaluation.py` | Évalue la généralisation du modèle sur une source non vue, TREC-07. |

### Ordre d'exécution

Pour reproduire les expériences :

1. Télécharger les données avec `download_dataset.py`.
2. Explorer les données avec `explore_dataset.py`.
3. Valider les données avec `src/data_validation.py`.
4. Prétraiter les données avec `src/data_preprocessing.py`.
5. Exécuter l'expérience principale avec `src/feature_extraction.py`.
6. Exécuter l'évaluation par source avec `src/source_evaluation.py`.

Les deux dernières expériences peuvent être exécutées indépendamment après la préparation des données requises.

## 8. Utilisation responsable

Ce projet est réalisé dans un cadre universitaire, pédagogique et défensif.

Il vise à étudier les méthodes de détection des courriels frauduleux ainsi que leurs limites. Aucune campagne de phishing ne sera déployée contre des utilisateurs réels et aucun véritable identifiant ne sera collecté.

## 9. État du projet

Le projet est en cours de développement.

Les prochaines étapes concernent notamment :

- L'analyse détaillée des erreurs de classification.
- L'étude des faux positifs et des faux négatifs.
- La création de visualisations complémentaires.
- L'expérimentation avec d'autres algorithmes de Machine Learning.
- L'amélioration des performances et de la capacité de généralisation du modèle.
- L'approfondissement de la documentation technique.