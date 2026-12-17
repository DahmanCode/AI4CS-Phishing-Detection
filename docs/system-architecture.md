# Architecture du système

## Vue d'ensemble

Le projet comporte deux parcours expérimentaux complémentaires :

1. **Évaluation aléatoire stratifiée** : mesure les performances du modèle lorsque les données sont réparties aléatoirement entre entraînement, validation et test.
2. **Évaluation par source** : réserve entièrement la source TREC-07 pour mesurer la généralisation à une source absente de l'entraînement.

Le modèle actuellement implémenté utilise le sujet et le corps du courriel, représentés par TF-IDF, puis classés avec Logistic Regression. Les métadonnées et les URL ne sont pas encore intégrées comme caractéristiques du modèle principal.

## 1. Pipeline principal

```mermaid
flowchart TD
    A["Jeu de données multi-sources<br/>162 413 enregistrements initiaux"] --> B["Validation et exploration"]
    B --> C["Prétraitement<br/>Sujet + corps du courriel"]
    C --> D["Données préparées<br/>email_content + label"]
    D --> E["Découpage stratifié<br/>60 % entraînement · 20 % validation · 20 % test"]
    E --> F["TF-IDF<br/>Vocabulaire limité à 20 000 termes"]
    F --> G["Logistic Regression<br/>Apprentissage sur train"]
    G --> H["Validation<br/>Comparaison des seuils"]
    H --> I["Seuil sélectionné"]
    I --> J["Évaluation finale sur test"]
    J --> K["Accuracy · Precision · Recall<br/>F1-score · ROC-AUC"]
    J --> L["Analyse des erreurs<br/>Faux positifs et faux négatifs"]
```

**Point méthodologique important :** le vocabulaire TF-IDF est appris uniquement sur l'ensemble d'entraînement. Les ensembles de validation et de test sont transformés avec ce vocabulaire, afin d'éviter une fuite d'information (*data leakage*). Le seuil de décision est choisi sur la validation, jamais sur le test.

## 2. Évaluation sur une source non vue

```mermaid
flowchart TD
    A["Données brutes multi-sources"] --> B["Préparation du sujet et du corps"]
    B --> C{"Séparation par source"}
    C --> D["Sources hors TREC-07"]
    C --> E["TREC-07<br/>Réservé au test final"]
    D --> F["Découpage entraînement / validation"]
    F --> G["TF-IDF + Logistic Regression<br/>Sélection du seuil sur validation"]
    G --> H["Réentraînement sur toutes les sources<br/>hors TREC-07"]
    H --> I["Évaluation finale sur TREC-07"]
    E --> I
    I --> J["Mesure de la généralisation"]
```

Cette expérience évite que les courriels de TREC-07 interviennent dans l'apprentissage du modèle ou dans le choix du seuil.

## 3. Périmètre actuel et limites

- **Entrées utilisées :** sujet et corps du courriel.
- **Représentation :** TF-IDF, avec un maximum de 20 000 caractéristiques.
- **Classificateur :** Logistic Regression.
- **Métadonnées et URL :** disponibles dans le jeu de données brut, mais non intégrées au modèle principal actuel.
- **Étiquettes :** classe 0 = courriel légitime ; classe 1 = classe combinée phishing/spam.

En conséquence, les résultats actuels évaluent la classification des étiquettes du jeu de données (légitime contre phishing/spam). Ils ne doivent pas être interprétés comme une mesure validée de détection du phishing seul.

## 4. Résultats expérimentaux

Deux protocoles d'évaluation ont été réalisés :

| Métrique | Séparation aléatoire | Test TREC-07 |
|---|---:|---:|
| Accuracy | 97.58 % | 90.63 % |
| ROC-AUC | 0.9966 | 0.9704 |

La séparation aléatoire donne de meilleures performances que l'évaluation sur TREC-07. Cette différence souligne la difficulté de généralisation du modèle à une source de courriels non vue pendant l'entraînement.

Ces résultats doivent être interprétés en tenant compte de la limite des étiquettes : la classe positive regroupe le phishing et le spam.