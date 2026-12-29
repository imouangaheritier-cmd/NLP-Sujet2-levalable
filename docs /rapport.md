# Rapport de Projet NLP – Sujet 2 : Détection de SMS indésirables

* **Auteur :** Levalable Imouanga Heritier
* **Date de rendu :** Dimanche 10 janvier 2027
* **Dépôt GitHub :** https://github.com
* **Déclaration d'utilisation d'un outil d'IA :** Conformément aux consignes du sujet, je déclare avoir utilisé un assistant d'intelligence artificielle générative pour m'aider à structurer le dépôt GitHub, déboguer l'environnement d'exécution (Google Colab) et organiser la rédaction de ce rapport. L'ensemble du code a été exécuté, vérifié et compris en vue de la soutenance orale.

---

## 1. Exploration et prétraitement des données

### 1.1 Analyse exploratoire (`SMSSpamCollection`)
Le jeu de données initial comporte **5 572 messages** répartis en deux colonnes (`label` et `text`) :
* **Déséquilibre des classes :** Les messages légitimes (`ham`) représentent **86,59 %** du corpus (4 825 messages), contre seulement **13,41 %** de messages indésirables (`spam`, 747 messages). Ce fort déséquilibre justifie l'utilisation du **score F1** plutôt que de la simple exactitude (*accuracy*), ainsi que l'activation du paramètre `class_weight="balanced"` sur nos modèles linéaires.
* **Longueur des messages :** Les spams sont nettement plus longs et plus homogènes que les messages légitimes :
  * **`ham` :** moyenne de **14,31 mots** (médiane à 11 mots, écart-type de 11,52).
  * **`spam` :** moyenne de **23,91 mots** (médiane à 25 mots, écart-type de 5,78), car ils contiennent souvent des appels à l'action, des numéros surtaxés ou des conditions d'offre.
* **Doublons :** Le corpus contient **403 doublons exacts**.

### 1.2 Prétraitement et séparation
1. **Suppression des doublons :** Les 403 doublons ont été supprimés avant toute séparation pour éviter toute fuite de données (*data leakage*) entre l'entraînement et l'évaluation, ramenant le dataset à **5 169 messages uniques**.
2. **Séparation stratifiée (`SEED = 42`) :**
   * **Entraînement (`train`) :** 3 619 messages (~70 %)
   * **Validation (`val`) :** 774 messages (~15 %) — utilisé uniquement pour comparer les réglages et sélectionner la meilleure époque.
   * **Test (`test`) :** 776 messages (~15 %) — conservé strictement intact jusqu'à l'évaluation finale.
3. **Nettoyage du texte (`clean`) :** Passage en minuscules, remplacement des URLs par le jeton `url`, des nombres par `nombre`, et suppression de la ponctuation (en conservant les symboles monétaires `£` et `$`, très discriminants pour les spams).

---

## 2. Modélisation et comparaison sur le jeu de validation

### 2.1 Effet du nettoyage sur les modèles TF-IDF (`ngram_range=(1, 2)`, `min_df=2`)
L'évaluation sur le jeu de validation démontre que la normalisation des URLs, des nombres et des caractères spéciaux améliore nettement les performances des modèles sac-de-mots :

| Modèle | F1 Validation (Texte brut) | F1 Validation (Texte nettoyé) | Gain |
| :--- | :---: | :---: | :---: |
| **TF-IDF + Multinomial Naive Bayes** (`alpha=0.1`) | 0.9171 | **0.9405** | +0.0234 |
| **TF-IDF + LinearSVC** (`class_weight="balanced"`) | 0.9368 | **0.9534** | +0.0166 |

### 2.2 Approche par Embeddings denses
En encodant les SMS bruts avec le modèle pré-entraîné **`all-MiniLM-L6-v2`** suivi d'une régression logistique équilibrée (`class_weight="balanced"`), nous obtenons un **F1 de 0.9320** sur la validation.

### 2.3 Fine-tuning du Transformer (`distilbert-base-uncased`)
L'entraînement sur 3 époques (`learning_rate=2e-5`, `batch_size=32`, `max_length=128`) sur GPU T4 montre une convergence rapide :
* **Époque 1 :** Validation Loss = `0.0479` | F1 = `0.9394`
* **Époque 2 :** Validation Loss = `0.0457` | **F1 = `0.9634`** *(meilleur modèle conservé)*
* **Époque 3 :** Validation Loss = `0.0449` | F1 = `0.9634`

---

## 3. Évaluation finale sur le jeu de test (776 SMS)

Une fois les hyperparamètres figés, tous les modèles ont été évalués en une seule passe sur les 776 messages du jeu de test (dont 98 spams et 678 hams) :

| Modèle | Précision (Spam) | Rappel (Spam) | Score F1 |
| :--- | :---: | :---: | :---: |
| **TF-IDF + Naive Bayes** | 0.9783 | 0.9184 | 0.9474 |
| **TF-IDF + LinearSVC (SVM)** | **1.0000** | 0.9286 | 0.9630 |
| **Embeddings (`MiniLM`) + LR** | 0.7949 | 0.9490 | 0.8651 |
| **DistilBERT (fine-tuné)** | 0.9794 | **0.9694** | **0.9744** |

### Analyse comparative
* **DistilBERT** obtient le meilleur compromis global (**F1 = 0.9744**) grâce à son fort rappel (**96,94 %** des spams détectés) couplé à une excellente précision (**97,94 %**).
* **TF-IDF + SVM** reste un modèle de référence redoutable (**F1 = 0.9630**) avec une **précision parfaite de 100 %** (aucun message légitime bloqué à tort sur le test), pour un coût de calcul infime par rapport à un Transformer.
* **Embeddings + Régression Logistique** souffre d'une baisse de précision (**0.7949**) due à l'équilibrage des classes (`class_weight="balanced"`) sur des représentations généralistes non spécialisées sur le vocabulaire SMS.

---

## 4. Analyse des erreurs de DistilBERT et impact métier

Sur les **776 messages de test**, DistilBERT ne commet que **5 erreurs au total** (soit **99,36 %** de bonnes classifications) : **3 Faux Négatifs** (spams manqués) et **2 Faux Positifs** (messages légitimes classés comme spam).

### 4.1 Classification des 5 erreurs observées

1. **Spams déguisés en message normal ou humoristique (Faux Négatifs) :**
   * *Message 1 (`vrai: 1 | prédit: 0`)* : `"Latest News! Police station toilet stolen, cops have nothing to go on!"` — Ce spam ressemble à une blague courte ou une brève d'actualité sans lien ni numéro surtaxé explicite.
   * *Message 2 (`vrai: 1 | prédit: 0`)* : `"In The Simpsons Movie released in July 2007 name the band that died at the start of the film? A-Green Day, B-Blue Day, C-Red Day. (Send A, B or C)"` — Quiz promotionnel formulé comme une question de culture générale ordinaire, sans vocabulaire commercial agressif (`FREE`, `WIN`, `£`).

2. **Spam transactionnel court sans incitation publicitaire classique (Faux Négatif) :**
   * *Message 3 (`vrai: 1 | prédit: 0`)* : `"RECPT 1/3. You have ordered a Ringtone. Your order is being processed..."` — Message de confirmation d'abonnement automatisé très sobre, dépourvu des marqueurs habituels de sollicitation.

3. **Messages légitimes contenant du vocabulaire d'alerte ou des instructions automatisées (Faux Positifs) :**
   * *Message 4 (`vrai: 0 | prédit: 1`)* : `"Please protect yourself from e-threats. SIB never asks for sensitive information like Passwords,ATM/SMS PIN thru email. Never share your password with anybody."` — Alerte de sécurité légitime d'une banque : la présence de mots sensibles (`Passwords`, `ATM/SMS PIN`, `e-threats`) déclenche à tort le détecteur de phishing/spam.
   * *Message 5 (`vrai: 0 | prédit: 1`)* : `"I (Career Tel) have added u as a contact on INDYAROCKS.COM to send FREE SMS. To remove from phonebook - sms NO to <#>"` — Notification légitime d'un service web reprenant exactement les codes syntaxiques des spams (majuscules `FREE SMS`, URL `.COM`, instruction de désinscription `sms NO to`).

### 4.2 Discussion sur le coût des erreurs (Faux Positifs vs Faux Négatifs)
Dans un système réel de filtrage de SMS, **les deux types d'erreurs n'ont pas le même coût** :
* **Coût d'un Faux Positif (message légitime bloqué à tort) :** Très élevé pour l'utilisateur. Bloquer un code de validation bancaire, un rappel médical ou une alerte de sécurité (comme l'erreur n°4 ci-dessus) peut entraîner une perte financière ou un préjudice important. C'est pourquoi il faut surveiller en priorité la **précision sur la classe `spam`** (ou relever le seuil de décision de `0.5` à `0.7` ou `0.8` avant de bloquer automatiquement un SMS).
* **Coût d'un Faux Négatif (spam non filtré) :** Faible à modéré (simple gêne visuelle dans la boîte de réception).

---

## 5. Application interactive Gradio (`app/app.py`)
Le modèle fine-tuné `modele_distilbert` est intégré dans une interface web **Gradio** permettant à l'utilisateur de saisir n'importe quel SMS et d'obtenir en temps réel les probabilités associées aux classes `spam` et `légitime`.
