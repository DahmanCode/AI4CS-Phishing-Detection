# Résultats des expériences

Ce dossier est destiné à regrouper les résultats expérimentaux du projet **AI4CS – Phishing Detection**.

Les résultats permettent d'évaluer les performances des modèles de Machine Learning et d'analyser leur capacité à distinguer les e-mails malveillants (phishing/spam) des e-mails légitimes (*benign emails*).

## Expériences réalisées

Les travaux expérimentaux comprennent actuellement :

- L'évaluation initiale du modèle **Logistic Regression**.
- Le calcul des métriques de classification : Accuracy, Precision, Recall et F1-score.
- L'analyse de la matrice de confusion (*Confusion Matrix*).
- Le calcul et l'analyse de la courbe ROC et du score ROC-AUC.
- L'étude de l'influence du seuil de décision (*Decision Threshold*).
- L'évaluation sur une source non observée pendant l'entraînement, à savoir **TREC-07** (*Unseen-Source Evaluation*).

## Principaux résultats

### 1. Évaluation avec une séparation aléatoire

Le modèle Logistic Regression, entraîné avec les caractéristiques textuelles TF-IDF, a obtenu :

| Métrique | Résultat |
|---|---:|
| Accuracy | 97,71 % |
| ROC-AUC | 0,9969 |
| Precision (classe 1) | 97,28 % |
| Recall (classe 1) | 97,80 % |
| F1-score (classe 1) | 97,54 % |

### 2. Évaluation sur une source non observée

Lors de l'expérience où les données TREC-07 sont réservées au test :

| Métrique | Résultat |
|---|---:|
| Accuracy | 90,45 % |
| ROC-AUC | 0,9657 |
| Precision (classe 1) | 92,57 % |
| Recall (classe 1) | 89,77 % |
| F1-score (classe 1) | 91,15 % |

Cette expérience permet d'étudier la capacité du modèle à généraliser à une source de données différente de celles utilisées pendant l'entraînement.

## Analyse des seuils de décision

Plusieurs seuils ont été étudiés afin d'observer leur influence sur la Precision et le Recall.

- Un seuil plus faible favorise généralement le Recall, mais peut augmenter les faux positifs (*False Positives*).
- Un seuil plus élevé favorise généralement la Precision, mais peut augmenter les faux négatifs (*False Negatives*).

Le choix du seuil doit tenir compte de l'objectif de détection et être effectué à partir d'un ensemble de validation indépendant.

## Organisation des résultats

Les graphiques, tableaux et rapports générés au cours des expériences pourront être conservés dans ce dossier afin de faciliter leur consultation et leur utilisation dans la présentation du projet.

**Remarque :** les résultats présentés sont expérimentaux. Les performances obtenues sur une séparation aléatoire ne garantissent pas les mêmes performances sur de nouvelles sources d'e-mails.