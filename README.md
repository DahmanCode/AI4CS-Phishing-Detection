# AI4CS : Détection des courriels de phishing et de spam à l'aide de l'intelligence artificielle


## 1. Introduction

Le phishing (hameçonnage) est une technique d'ingénierie sociale qui consiste à usurper l'identité d'une personne ou d'un organisme de confiance afin d'inciter une victime à divulguer des informations sensibles ou à effectuer une action dangereuse.

Le développement de l'intelligence artificielle générative introduit de nouveaux défis : elle peut faciliter la production de messages frauduleux convaincants et personnalisés.

Ce projet étudie l'utilisation de l'intelligence artificielle et du Machine Learning pour analyser et classifier les courriels.

**Précision sur les données :** la classe 0 représente les courriels légitimes (ham), tandis que la classe 1 regroupe les courriels de phishing et de spam. Le modèle ne distingue donc pas nécessairement le phishing du spam commercial.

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
- Étude des seuils de décision.
- Évaluation sur une source absente de l'entraînement.

## 4. Jeu de données

Le projet utilise le jeu de données Hugging Face :

`puyang2025/seven-phishing-email-datasets`

- Configuration utilisée : `train`
- Nombre d'enregistrements : 162 413
- Nombre de sources : 7
- Étiquettes : 0 (légitime), 1 (phishing/spam)

Sources : Assassin, CEAS-08, Enron, Ling, TREC-05, TREC-06 et TREC-07.

Les données sont conservées localement et exclues du dépôt Git.

## 5. Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Git et GitHub

## 6. Résultats expérimentaux

### Découpage aléatoire stratifié

- Accuracy : **97,71 %**
- ROC-AUC : **0,9969**

### Évaluation par source — TREC-07

Le modèle est entraîné sur six sources et testé exclusivement sur TREC-07.

- Données d'entraînement : 119 445 courriels
- Données de test : 42 964 courriels
- Accuracy : **90,45 %**
- ROC-AUC : **0,9657**
- F1-score de la classe 1 au seuil de 0,5 : **0,91**

Cette expérience montre que les performances diminuent lorsque le modèle est évalué sur une source absente de l'entraînement. Cela souligne l'importance de mesurer la généralisation du modèle.

### Étude du seuil de décision sur TREC-07

| Seuil | Précision | Rappel | F1-score |
|---:|---:|---:|---:|
| 0,3 | 0,8988 | 0,9429 | 0,9203 |
| 0,4 | 0,9140 | 0,9212 | 0,9176 |
| 0,5 | 0,9257 | 0,8977 | 0,9115 |
| 0,6 | 0,9389 | 0,8673 | 0,9017 |
| 0,7 | 0,9546 | 0,8239 | 0,8845 |

Un seuil plus faible augmente le rappel, mais peut également augmenter les faux positifs. Cette comparaison est exploratoire : le choix final du seuil devra être réalisé sur un jeu de validation indépendant.

## 7. Structure du dépôt

Le dépôt est organisé en plusieurs dossiers :

- `datasets/` : données brutes et prétraitées.
- `docs/` : documentation théorique et méthodologique.
- `notebooks/` : expérimentations Jupyter.
- `presentation/` : supports de présentation.
- `results/` : résultats et visualisations.
- `src/` : scripts Python.

Les scripts suivants sont également disponibles à la racine du dépôt :

| Script | Description |
|---|---|
| `download_dataset.py` | Télécharge le jeu de données depuis Hugging Face et l'enregistre localement au format Parquet dans `datasets/raw/`. |
| `explore_dataset.py` | Effectue une analyse exploratoire (*Exploratory Data Analysis – EDA*) : dimensions, colonnes, valeurs manquantes, doublons, distribution des classes et analyse par source. |

**Ordre d'utilisation :**

1. Exécuter `download_dataset.py` pour télécharger les données.
2. Exécuter `explore_dataset.py` pour examiner leur structure et leurs caractéristiques.
3. Continuer avec les scripts de validation et de prétraitement présents dans `src/`.

## 8. Utilisation responsable

Ce projet est réalisé dans un cadre universitaire, pédagogique et défensif. Il vise à étudier les méthodes de détection et leurs limites. Aucune campagne de phishing ne sera déployée contre des utilisateurs réels et aucun véritable identifiant ne sera collecté.

## 9. État du projet

Le projet est en cours de développement. Les prochaines étapes concernent l'approfondissement de l'évaluation, l'analyse des erreurs, la création de visualisations et l'amélioration de la documentation technique.