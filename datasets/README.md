# Jeux de données (Datasets)

Ce dossier est destiné à accueillir les données utilisées dans le projet **AI4CS – Phishing Detection**.

Le projet utilise un jeu de données regroupant des e-mails provenant de plusieurs sources, afin d'étudier la classification des messages malveillants (phishing/spam) et des messages légitimes.

## Source des données

Le jeu de données utilisé provient de :

- **Hugging Face** : `puyang2025/seven-phishing-email-datasets`
- **Configuration utilisée** : split `train`
- **Format local** : Parquet (`emails.parquet`)

Les sources représentées dans le jeu de données comprennent notamment TREC-05, TREC-06, TREC-07, CEAS-08, Enron, Assassin et Ling.

## Organisation des données

Le projet distingue principalement :

- `raw/` : données originales téléchargées, conservées sans modification.
- `processed/` : données préparées et transformées pour les expériences de Machine Learning.

Ces répertoires sont destinés au stockage local des données et ne sont pas publiés dans Git.

## Protection des données

Les fichiers de données brutes et préparées sont exclus du suivi Git à l'aide du fichier `.gitignore`.

Cette organisation permet de conserver un dépôt léger et d'éviter de versionner inutilement les fichiers de données volumineux.

## Utilisation

Le téléchargement du jeu de données est effectué à l'aide du script situé à la racine du projet :

`download_dataset.py`

Le fichier téléchargé est ensuite utilisé par les scripts d'exploration, de validation et de préparation des données.

**Remarque :** les données ne sont pas incluses dans le dépôt GitHub. Chaque utilisateur doit télécharger le jeu de données pour reproduire les expériences.