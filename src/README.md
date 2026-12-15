# Scripts Python du projet

Ce dossier contient les scripts Python réutilisables du projet **AI4CS – Phishing Detection**.

Ils permettent de réaliser les principales étapes du pipeline de Machine Learning, depuis la validation des données jusqu'à l'évaluation du modèle.

## Contenu du dossier

### 1. `data_validation.py` — Validation des données

Ce script vérifie la qualité et la structure du jeu de données.

Il permet notamment de :

- Vérifier la présence des colonnes nécessaires.
- Contrôler les valeurs des étiquettes (*labels*).
- Identifier les valeurs manquantes.
- Détecter les corps d'e-mails vides.
- Vérifier les lignes dupliquées.
- Afficher la taille du jeu de données et la distribution des classes.

### 2. `data_preprocessing.py` — Prétraitement des données

Ce script prépare les données avant leur utilisation par le modèle.

Les opérations effectuées sont :

- Suppression des e-mails dont le corps est vide.
- Remplacement des sujets manquants par des chaînes vides.
- Combinaison du sujet et du corps de l'e-mail.
- Conservation du contenu textuel et de son étiquette.
- Enregistrement du jeu de données préparé dans `datasets/processed/emails_clean.parquet`.

### 3. `feature_extraction.py` — Extraction des caractéristiques et classification

Ce script réalise le premier pipeline expérimental de classification.

Il comprend :

- La séparation des données en ensembles d'entraînement (80 %) et de test (20 %).
- L'extraction des caractéristiques textuelles avec TF-IDF (`max_features=20000`).
- L'entraînement d'un modèle Logistic Regression.
- Le calcul de l'Accuracy, de la Precision, du Recall et du F1-score.
- L'affichage de la matrice de confusion.
- La comparaison de plusieurs seuils de décision.
- Le calcul du ROC-AUC et l'affichage de la courbe ROC.

### 4. `source_evaluation.py` — Évaluation par source

Ce script étudie la capacité de généralisation du modèle à une source de données non observée pendant l'entraînement.

L'expérience utilise **TREC-07** comme source de test :

- Les autres sources sont utilisées pour l'entraînement.
- TREC-07 est entièrement réservé au test.
- Les caractéristiques textuelles sont extraites avec TF-IDF.
- Un modèle Logistic Regression est entraîné sur les autres sources.
- Les performances sont évaluées sur TREC-07.
- Plusieurs seuils de décision sont comparés.

Cette approche permet d'étudier les performances du modèle sur une source différente de celles utilisées pour son apprentissage.

## Technologies utilisées

- Python
- Pandas
- Scikit-learn
- Matplotlib
- TF-IDF
- Logistic Regression

## Ordre d'exécution

Pour reproduire le pipeline principal, les scripts peuvent être exécutés dans l'ordre suivant :

1. `data_validation.py`
2. `data_preprocessing.py`
3. `feature_extraction.py`

Le script `source_evaluation.py` constitue une expérience complémentaire indépendante, qui utilise directement le jeu de données brut.

## Données nécessaires

Les scripts utilisent les chemins suivants :

- Données brutes : `datasets/raw/emails.parquet`
- Données préparées : `datasets/processed/emails_clean.parquet`

Ces fichiers sont stockés localement et ne sont pas versionnés dans Git.

**Remarque méthodologique :** les comparaisons de seuils présentes dans les scripts sont exploratoires, car elles utilisent les probabilités calculées sur le jeu de test. Le choix définitif du seuil devra être effectué à partir d'un ensemble de validation indépendant.