
# Scripts Python du projet

Ce dossier contient les scripts Python du projet **AI4CS – Phishing Detection**.

Ils couvrent les principales étapes du pipeline de Machine Learning : validation des données, prétraitement, extraction des caractéristiques et évaluation des modèles.

## Contenu du dossier

### 1. `data_validation.py` — Validation des données

Vérifie la structure et la qualité du jeu de données brut :

- Présence des colonnes requises.
- Validité des étiquettes (`label`).
- Valeurs manquantes.
- Corps d'e-mails vides.
- Lignes dupliquées.
- Taille du jeu de données et distribution des classes.

### 2. `data_preprocessing.py` — Prétraitement des données

Prépare les e-mails pour la classification :

- Suppression des e-mails dont le corps est vide.
- Remplacement des sujets manquants par des chaînes vides.
- Combinaison du sujet et du corps dans `email_content`.
- Conservation des colonnes `email_content` et `label`.
- Enregistrement dans `datasets/processed/emails_clean.parquet`.

### 3. `feature_extraction.py` — Extraction des caractéristiques et classification

Réalise l'expérience de classification principale :

- Séparation stratifiée en trois ensembles : entraînement (60 %), validation (20 %) et test (20 %).
- Extraction des caractéristiques textuelles avec TF-IDF (`max_features=20000`).
- Entraînement d'un modèle Logistic Regression.
- Comparaison des seuils de décision sur l'ensemble de validation.
- Sélection du seuil ayant le meilleur F1-score parmi les seuils testés.
- Évaluation finale sur l'ensemble de test.
- Calcul de l'Accuracy, Precision, Recall, F1-score et ROC-AUC.
- Affichage de la matrice de confusion et de la courbe ROC.

Le vocabulaire TF-IDF est appris uniquement sur les données d'entraînement. Les données de validation et de test sont transformées avec ce même vocabulaire.

### 4. `source_evaluation.py` — Évaluation par source

Étudie la capacité de généralisation du modèle à une source d'e-mails absente de l'entraînement.

L'expérience utilise **TREC-07** comme source de test :

- Les autres sources constituent les données de développement et d'entraînement.
- Une partie des données des sources d'entraînement est réservée à la validation.
- Le seuil de décision est sélectionné à partir des résultats de validation.
- Le modèle final est réentraîné sur toutes les sources autres que TREC-07.
- L'évaluation finale est réalisée sur TREC-07, jamais utilisé pour choisir le seuil.

Cette expérience permet d'étudier la généralisation du modèle à une source de données non observée pendant son apprentissage.

## Technologies utilisées

- Python
- Pandas
- Scikit-learn
- Matplotlib
- TF-IDF
- Logistic Regression

## Ordre d'exécution

Pour reproduire le pipeline principal :

1. `data_validation.py`
2. `data_preprocessing.py`
3. `feature_extraction.py`

L'expérience complémentaire par source peut être exécutée indépendamment :

4. `source_evaluation.py`

## Données nécessaires

- Données brutes : `datasets/raw/emails.parquet`
- Données préparées : `datasets/processed/emails_clean.parquet`

Ces fichiers sont stockés localement et exclus du versionnement Git.

## Remarque sur les classes

Le jeu de données regroupe les e-mails légitimes (`0`) et une classe combinée de phishing/spam (`1`). Le projet ne doit donc pas présenter les résultats comme ceux d'un détecteur de phishing pur.

## Remarque méthodologique

Les ensembles de validation servent aux décisions de développement, notamment au choix du seuil. Les ensembles de test restent réservés à l'évaluation finale.

L'évaluation par source sur TREC-07 complète l'évaluation aléatoire en mesurant les performances sur une source entièrement absente des données d'entraînement.
