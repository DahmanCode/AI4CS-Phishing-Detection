# Présentation du projet

Ce dossier est destiné à regrouper les supports de présentation du projet **AI4CS – Phishing Detection**.

Le projet porte sur l'utilisation de techniques d'intelligence artificielle et de Machine Learning pour détecter les e-mails de phishing et de spam.

## Objectifs de la présentation

La présentation a pour objectif de :

- Introduire le contexte et la problématique du phishing à l'ère de l'intelligence artificielle générative.
- Présenter le jeu de données utilisé et ses principales caractéristiques.
- Expliquer les étapes de préparation et de traitement des données (*Data Preprocessing*).
- Présenter l'extraction des caractéristiques textuelles avec TF-IDF.
- Expliquer le fonctionnement du modèle Logistic Regression.
- Présenter les méthodes d'évaluation et les métriques utilisées.
- Analyser les résultats expérimentaux et les limites du modèle.

## Résultats à mettre en évidence

La présentation pourra notamment comparer :

- Les performances obtenues avec une séparation aléatoire des données.
- Les performances obtenues lors de l'évaluation sur une source non observée pendant l'entraînement (TREC-07).
- L'influence du seuil de décision (*Decision Threshold*) sur la Precision, le Recall et le F1-score.

## Supports de présentation

Ce dossier accueillera les supports utilisés pour présenter le projet, notamment :

- Les diapositives (*Presentation Slides*).
- Les graphiques et visualisations utiles à l'explication des résultats.
- Les schémas décrivant la méthodologie et l'architecture du système.

Les fichiers seront ajoutés au fur et à mesure de la préparation de la présentation finale.

## Visualisation des résultats expérimentaux

Les graphiques suivants permettent d'interpréter les performances du modèle Logistic Regression dans l'expérience avec séparation aléatoire des données.

### 1. Matrice de confusion (Confusion Matrix)

![Matrice de confusion](graphics/confusion_matrix_test.png)

Cette matrice présente les prédictions correctes et les erreurs du modèle sur le jeu de test. Elle permet d'identifier les faux positifs (*False Positives*) et les faux négatifs (*False Negatives*).

### 2. Comparaison des seuils de décision (Decision Threshold)

![Comparaison des seuils](graphics/validation_threshold_comparison.png)

Ce graphique compare la Precision, le Recall et le F1-score pour différents seuils de décision. Le seuil 0.5 a obtenu le meilleur F1-score sur les données de validation : **0.9726**.

### 3. Courbe ROC (Receiver Operating Characteristic)

![Courbe ROC](graphics/roc_curve.png)

La courbe ROC évalue la capacité du modèle à distinguer les deux classes. Le ROC-AUC obtenu sur le jeu de test est de **0.9966**.

### 4. Courbe Precision–Recall

![Courbe Precision-Recall](graphics/precision_recall_curve.png)

Cette courbe représente la relation entre la Precision et le Recall. L'Average Precision obtenu sur le jeu de test est de **0.9959**.

## Visualisation du fonctionnement du modèle

Ces graphiques illustrent les principales étapes du fonctionnement de notre système de détection des e-mails.

### 1. Fonction Sigmoïde (Sigmoid Function)

![Fonction Sigmoïde](graphics/sigmoid_function.png)

Cette fonction transforme le score calculé par Logistic Regression en une probabilité comprise entre 0 et 1. Le seuil de décision utilisé dans notre expérience est 0.5.

### 2. Représentation TF-IDF

![Visualisation TF-IDF](graphics/tfidf_visualization.png)

Cette visualisation illustre la transformation du texte des e-mails en caractéristiques numériques (*Numerical Features*) grâce à TF-IDF. Les exemples présentés sont illustratifs.

### 3. Architecture du pipeline de classification

![Pipeline du modèle](graphics/model_pipeline.png)

Ce schéma présente le fonctionnement général du système : réception de l'e-mail, prétraitement, extraction des caractéristiques avec TF-IDF, classification avec Logistic Regression et prédiction finale.

- Classe 0 : e-mail légitime.
- Classe 1 : catégorie positive regroupant le phishing et le spam.

### 4. Importance des caractéristiques (Feature Importance)

![Importance des caractéristiques](graphics/feature_importance.png)

Ce graphique présente les mots ayant les coefficients les plus élevés dans le modèle Logistic Regression.

- Les coefficients positifs indiquent une association avec la classe 1 (phishing et spam).
- Les coefficients négatifs indiquent une association avec la classe 0 (e-mails légitimes).

Cette visualisation permet de mieux comprendre les caractéristiques utilisées par le modèle. Ces associations statistiques ne représentent pas des relations de causalité.

## Évaluation sur une source non observée (Unseen-Source Evaluation)

Afin d'évaluer la capacité de généralisation du modèle (*Generalization*), une deuxième expérience a été réalisée en séparant les données selon leur source.

Le modèle a été entraîné sur six sources :

- TREC-05
- CEAS-08
- Enron
- TREC-06
- Assassin
- Ling

La source **TREC-07** a été entièrement réservée au test. Aucun de ses e-mails n'a été utilisé pendant l'entraînement ou la validation.

### 1. Résultats de l'évaluation

| Métrique | Résultat |
|---|---:|
| Accuracy | 90.63 % |
| Precision (classe 1) | 93 % |
| Recall (classe 1) | 90 % |
| F1-score (classe 1) | 91 % |
| ROC-AUC | 0.9704 |

Le seuil de décision sélectionné sur les données de validation est **0.5**.

### 2. Matrice de confusion

```text
                 Prédictions
                 0       1
Réel 0         17853    1578
Réel 1          2448   21085
```

Cette matrice montre que le modèle a correctement classé 17 853 e-mails de classe 0 et 21 085 e-mails de classe 1.

Il a également produit 1 578 faux positifs (*False Positives*) et 2 448 faux négatifs (*False Negatives*).


![Matrice de confusion TREC-07](graphics/confusion_matrix_trec07.png)


### 3. Comparaison des expériences

| Métrique | Séparation aléatoire | Source inconnue (TREC-07) |
|---|---:|---:|
| Accuracy | 97.58 % | 90.63 % |
| ROC-AUC | 0.9966 | 0.9704 |

La diminution des performances sur TREC-07 montre que la généralisation à une source différente est plus difficile que la classification d'e-mails issus de sources déjà représentées dans les données d'entraînement.

Cette différence peut être liée au changement de distribution des données (*Domain Shift*).


### 4. Comparaison graphique des performances

![Comparaison des accuracies](graphics/accuracy_comparison.png)

Ce graphique compare l'Accuracy obtenue avec la séparation aléatoire et celle obtenue lors de l'évaluation sur la source inconnue TREC-07. Il met en évidence une diminution des performances lors du changement de source.


## Limites expérimentales

Le jeu de données utilisé présente une limite importante : la classe positive regroupe des e-mails de phishing et de spam. Les résultats obtenus concernent donc la distinction entre les e-mails légitimes et cette classe positive combinée, et ne permettent pas de mesurer exclusivement la détection du phishing.

## Public cible

La présentation est destinée à un contexte académique. Elle doit permettre de comprendre la problématique, la démarche expérimentale, les résultats obtenus et les perspectives d'amélioration du projet.

## Conclusion générale et perspectives

### Conclusion

Ce projet a permis de développer et d'évaluer un système de classification des e-mails à l'aide du Machine Learning.

La méthode repose sur trois éléments principaux :

- La représentation du contenu des e-mails avec TF-IDF.
- La classification à l'aide de Logistic Regression.
- L'évaluation à travers plusieurs métriques : Accuracy, Precision, Recall, F1-score et ROC-AUC.

Deux expériences ont été réalisées :

| Expérience | Accuracy | ROC-AUC |
|---|---:|---:|
| Séparation aléatoire (Random Split) | 97.58 % | 0.9966 |
| Source inconnue (TREC-07) | 90.63 % | 0.9704 |

Les résultats montrent que le modèle obtient de bonnes performances sur une séparation aléatoire. Cependant, ses performances diminuent lorsqu'il est évalué sur une source qui n'a pas été utilisée pendant l'entraînement.

Cette différence souligne l'importance de tester les modèles sur des données provenant de sources différentes.

### Limites du projet

- La classe positive regroupe les e-mails de phishing et de spam. Le modèle ne distingue donc pas ces deux catégories.
- Le modèle utilise uniquement le sujet et le contenu textuel des e-mails.
- Les informations sur l'expéditeur, les dates et les URL ne sont pas intégrées au modèle principal.
- Les différences entre les sources de données peuvent influencer les performances.

### Perspectives d'amélioration

- Distinguer le phishing du spam à l'aide de labels plus précis.
- Intégrer les caractéristiques des URL et des expéditeurs.
- Tester d'autres algorithmes de classification.
- Évaluer le modèle sur davantage de sources indépendantes.
- Étudier les erreurs afin de réduire les faux positifs et les faux négatifs.