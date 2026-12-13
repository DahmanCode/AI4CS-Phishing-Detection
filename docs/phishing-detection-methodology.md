# Méthodologie de détection du phishing

## 1. Objectif du projet

Développer un système basé sur le Machine Learning capable de classer les e-mails en deux catégories :

- **Légitimes** (*Legitimate*)
- **Phishing**

Dans le cadre du projet, le jeu de données utilisé regroupe également des messages de spam. La classification expérimentale distingue donc les e-mails malveillants (phishing/spam) des e-mails légitimes.

## 2. Jeu de données (Dataset)

Utiliser un jeu de données étiqueté contenant des messages légitimes et malveillants.

Le projet utilise un ensemble de données regroupant plusieurs sources d'e-mails, notamment TREC-05, TREC-06, TREC-07, CEAS-08, Enron, Assassin et Ling.

## 3. Prétraitement des données (Data Preprocessing)

Les principales opérations comprennent :

- Examiner la structure et le contenu du jeu de données.
- Identifier les valeurs manquantes et les doublons.
- Préparer le texte des e-mails.
- Examiner les caractéristiques disponibles.
- Construire le texte d'entrée à partir du sujet et du corps du message.

## 4. Extraction des caractéristiques (Feature Extraction)

Transformer le contenu textuel des e-mails en caractéristiques numériques exploitables par le modèle.

La méthode **TF-IDF (Term Frequency–Inverse Document Frequency)** est utilisée pour représenter les mots et leur importance dans les messages.

Les informations relatives aux URL et aux métadonnées des e-mails peuvent également être étudiées lorsqu'elles sont disponibles. Dans l'expérience actuelle, le modèle utilise principalement le sujet et le corps du message.

## 5. Entraînement du modèle (Model Training)

Entraîner un classificateur supervisé de Machine Learning à partir d'exemples étiquetés.

Le modèle actuellement expérimenté est **Logistic Regression**, entraîné sur les caractéristiques textuelles extraites avec TF-IDF.

## 6. Évaluation du modèle (Model Evaluation)

Évaluer les performances du modèle à l'aide des métriques suivantes :

- **Precision** : proportion de prédictions positives correctes parmi toutes les prédictions positives.
- **Recall** : proportion des exemples positifs correctement détectés.
- **F1-score** : moyenne harmonique de la Precision et du Recall.
- **Confusion Matrix** : tableau permettant d'analyser les prédictions correctes et les erreurs.
- **ROC-AUC** : mesure de la capacité du modèle à distinguer les deux classes.

Les expériences comprennent une séparation aléatoire des données ainsi qu'une évaluation sur une source non observée pendant l'entraînement (TREC-07).

Pour choisir le seuil de décision final, un ensemble de validation indépendant doit être utilisé. Le jeu de test doit rester réservé à l'évaluation finale.

## 7. Analyse des erreurs (Error Analysis)

Examiner les faux positifs (*False Positives*) et les faux négatifs (*False Negatives*) afin de mieux comprendre les limites du modèle.

Cette analyse permet notamment d'étudier les messages légitimes classés comme malveillants et les messages malveillants qui ne sont pas détectés.

## 8. Utilisation responsable (Responsible Use)

Ce projet est réalisé dans un cadre strictement éducatif et défensif.

Aucun identifiant réel ni aucune information privée ne doivent être collectés dans le cadre des expérimentations.

Le système constitue un outil expérimental d'aide à la détection et ne doit pas être considéré comme une garantie absolue contre les attaques de phishing.