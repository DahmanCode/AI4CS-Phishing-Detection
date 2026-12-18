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

### Fonctionnement du système

Le système suit plusieurs étapes pour classifier les courriels :

1. **Chargement des données :** récupération du jeu de données contenant des courriels légitimes et des courriels de phishing/spam.

2. **Prétraitement (Data Preprocessing) :** suppression des courriels dont le corps est vide, nettoyage des sujets et combinaison du sujet avec le contenu du message.

3. **Extraction des caractéristiques (Feature Extraction) :** transformation du texte en valeurs numériques avec TF-IDF. Le vocabulaire est limité à 20 000 caractéristiques.

4. **Entraînement (Model Training) :** apprentissage du modèle Logistic Regression à partir des données d'entraînement.

5. **Sélection du seuil (Threshold Selection) :** comparaison de plusieurs seuils sur les données de validation afin de sélectionner celui qui donne le meilleur F1-score.

6. **Classification (Prediction) :** le modèle estime la probabilité qu'un courriel appartienne à la classe positive. Le seuil sélectionné permet de déterminer sa classe.

7. **Évaluation (Evaluation) :** mesure des performances avec Accuracy, Precision, Recall, F1-score et ROC-AUC, puis analyse des erreurs.

8. **Test sur une source inconnue :** une deuxième expérience réserve TREC-07 pour évaluer la capacité du modèle à généraliser à des courriels provenant d'une source jamais utilisée pendant l'entraînement.

### Comment le modèle prend-il une décision ?

Logistic Regression calcule un score à partir des caractéristiques TF-IDF du courriel.

Ce score est transformé en une probabilité comprise entre 0 et 1 grâce à la fonction sigmoïde (*Sigmoid Function*).

Le système utilise ensuite un seuil de décision (*Decision Threshold*) de 0,5 :

- Probabilité supérieure ou égale à 0,5 : classe 1 (phishing/spam).
- Probabilité inférieure à 0,5 : classe 0 (courriel légitime).

Le seuil est sélectionné à partir des données de validation, et non des données de test.

Pour consulter les diagrammes détaillés du fonctionnement du système, voir [Architecture du système](docs/system-architecture.md).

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
│
├── presentation/
│   ├── graphics/
│   │   ├── accuracy_comparison.png
│   │   ├── confusion_matrix_test.png
│   │   ├── confusion_matrix_trec07.png
│   │   ├── feature_importance.png
│   │   ├── model_pipeline.png
│   │   ├── precision_recall_curve.png
│   │   ├── roc_curve.png
│   │   ├── sigmoid_function.png
│   │   ├── tfidf_visualization.png
│   │   └── validation_threshold_comparison.png
│   └── README.md
│
├── results/
│   └── models/
│       └── email_classifier.pkl
│
├── src/
│   ├── README.md
│   ├── analyze_error_patterns.py
│   ├── compare_error_patterns.py
│   ├── data_preprocessing.py
│   ├── data_validation.py
│   ├── error_analysis.py
│   ├── feature_extraction.py
│   ├── predict_email.py
│   ├── model_visualization.py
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
| `download_dataset.py` | Télécharge le jeu de données depuis Hugging Face. |
| `explore_dataset.py` | Réalise l'analyse exploratoire des données (EDA). |
| `src/data_validation.py` | Vérifie la structure et la qualité des données. |
| `src/data_preprocessing.py` | Nettoie et prépare le contenu des courriels. |
| `src/feature_extraction.py` | Applique TF-IDF, entraîne Logistic Regression et évalue le modèle principal. |
| `src/source_evaluation.py` | Évalue la généralisation sur la source indépendante TREC-07. |
| `src/error_analysis.py` | Extrait et analyse les erreurs de classification. |
| `src/analyze_error_patterns.py` | Identifie les caractéristiques fréquentes dans les erreurs. |
| `src/compare_error_patterns.py` | Compare les tendances des faux positifs et faux négatifs. |
| `src/model_visualization.py` | Génère des visualisations expliquant le fonctionnement du modèle. |
| `src/predict_email.py` | Charge le modèle sauvegardé et permet de classifier un nouveau courriel. |


### Ordre d'exécution

Pour reproduire les expériences :

1. Télécharger les données avec `download_dataset.py`.
2. Explorer les données avec `explore_dataset.py`.
3. Valider les données avec `src/data_validation.py`.
4. Prétraiter les données avec `src/data_preprocessing.py`.
5. Exécuter l'expérience principale avec `src/feature_extraction.py`.
6. Exécuter l'évaluation par source avec `src/source_evaluation.py`.

Les deux dernières expériences peuvent être exécutées indépendamment après la préparation des données requises.

### Tester un courriel avec le modèle sauvegardé

Le projet inclut un modèle entraîné et sauvegardé dans :

`results/models/email_classifier.pkl`

Le script `src/predict_email.py` permet de tester un nouveau courriel sans réentraîner le modèle.

**Lancement :**

Depuis la racine du projet, exécuter :

```bash
python src/predict_email.py
```

**Étapes du test :**

1. Saisir le sujet du courriel (*Email subject*).
2. Coller le contenu complet du message (*Email body*).
3. Appuyer sur `Ctrl + Z`, puis `Entrée` sous Windows pour terminer la saisie.
4. Consulter le résultat affiché.

**Résultat :**

- `PHISHING / SPAM` : le modèle classe le courriel dans la classe positive.
- `LEGITIMATE` : le modèle classe le courriel comme légitime.
- `Phishing/Spam probability` : probabilité estimée par le modèle.
- `Decision threshold` : seuil utilisé pour prendre la décision.

**Remarque :** la classe positive regroupe le phishing et le spam. La probabilité affichée est une estimation du modèle, et non une garantie qu'un courriel est malveillant.

## 8. Utilisation responsable

Ce projet est réalisé dans un cadre universitaire, pédagogique et défensif.

Il vise à étudier les méthodes de détection des courriels frauduleux ainsi que leurs limites. Aucune campagne de phishing ne sera déployée contre des utilisateurs réels et aucun véritable identifiant ne sera collecté.

## 9. État du projet

Les principales étapes du projet ont été réalisées :

- Exploration, validation et prétraitement des données.
- Vectorisation TF-IDF et entraînement du modèle Logistic Regression.
- Évaluation avec une séparation aléatoire stratifiée.
- Évaluation sur une source indépendante (TREC-07).
- Analyse des faux positifs et des faux négatifs.
- Création de visualisations des résultats et du fonctionnement du modèle.

### Limites actuelles

- La classe positive regroupe le phishing et le spam.
- Le modèle utilise uniquement le sujet et le corps des courriels.
- Les métadonnées de l'expéditeur, la date et les informations sur les URL ne sont pas utilisées.
- Les performances diminuent sur TREC-07, ce qui montre une difficulté de généralisation à des sources différentes.

### Perspectives

- Distinguer le phishing du spam grâce à des étiquettes plus précises.
- Intégrer des caractéristiques supplémentaires, notamment les URL et les informations sur l'expéditeur.
- Comparer Logistic Regression à d'autres algorithmes.
- Évaluer le système sur d'autres sources indépendantes.
- Étudier des méthodes pour réduire les faux positifs et les faux négatifs.