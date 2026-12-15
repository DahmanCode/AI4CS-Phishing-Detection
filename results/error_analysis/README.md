# Analyse des erreurs – AI4CS Phishing Detection

## 1. Objectif

Cette expérience vise à analyser les erreurs commises par le modèle **Logistic Regression** entraîné avec TF-IDF.

L'objectif est d'identifier les caractéristiques textuelles associées aux e-mails mal classifiés et de mieux comprendre les limites du modèle dans la détection des e-mails de phishing.

## 2. Méthodologie

L'analyse est réalisée sur l'ensemble de validation, composé de **32 482 e-mails**.

Le modèle utilise :
- TF-IDF avec un vocabulaire limité à 20 000 caractéristiques.
- Logistic Regression.
- Un seuil de décision sélectionné à partir des performances sur l'ensemble de validation.

Le seuil retenu est **0,5**, avec un F1-score de **0,9726**.

## 3. Résultats de classification

Les erreurs identifiées sont :

| Type | Nombre |
|---|---:|
| False Positives (FP) | 453 |
| False Negatives (FN) | 376 |
| Total des erreurs | 829 |

### 3.1 False Positives

Les False Positives correspondent aux e-mails légitimes classés à tort comme malveillants.

L'analyse comparative avec les True Negatives montre que certains termes sont plus fréquents dans les e-mails mal classifiés :

- your
- our
- us
- click
- receive
- free
- privacy

Ces résultats suggèrent que le modèle peut confondre certains messages légitimes à caractère promotionnel avec des messages malveillants.

### 3.2 False Negatives

Les False Negatives correspondent aux e-mails portant le label positif mais classés comme légitimes.

L'analyse comparative avec les True Positives met notamment en évidence les termes :

- if
- that
- this
- will
- not
- to the
- of the

Ces résultats montrent que certains e-mails mal classifiés utilisent un vocabulaire conversationnel ou explicatif moins directement associé aux messages promotionnels.

## 4. Interprétation

L'analyse révèle plusieurs limites potentielles du modèle :

- **Ambiguïté lexicale :** certains mots apparaissent aussi bien dans les e-mails légitimes que dans les e-mails malveillants.
- **Limitation contextuelle :** TF-IDF représente les fréquences des termes sans comprendre pleinement l'intention du message.
- **Dépendance aux données :** la qualité des prédictions dépend de la qualité et de la précision des labels du dataset.

Les termes identifiés représentent des associations statistiques et ne démontrent pas une relation causale avec les erreurs.

## 5. Limites de l'expérience

Le dataset initial regroupe des e-mails légitimes et une classe positive combinant phishing et spam.

Par conséquent, les résultats mesurent principalement la capacité du modèle à reproduire les labels du dataset. Ils ne constituent pas une preuve que tous les messages positifs sont réellement des tentatives de phishing.

Une validation sur un dataset contenant des labels phishing vérifiés sera nécessaire pour mesurer plus précisément les performances de détection du phishing.

## 6. Fichiers générés

| Fichier | Description |
|---|---|
| validation_predictions.csv | Prédictions sur l'ensemble de validation |
| validation_errors.csv | Ensemble des e-mails mal classifiés |
| false_positives.csv | E-mails légitimes classés comme positifs |
| false_negatives.csv | E-mails positifs classés comme légitimes |
| false_positives_comparison.csv | Comparaison FP et TN |
| false_negatives_comparison.csv | Comparaison FN et TP |

## 7. Conclusion

Cette expérience permet de dépasser l'évaluation globale du modèle en examinant concrètement ses erreurs.

Elle met en évidence les limites d'une approche fondée uniquement sur TF-IDF et justifie l'étude de caractéristiques supplémentaires pour améliorer la détection du phishing.