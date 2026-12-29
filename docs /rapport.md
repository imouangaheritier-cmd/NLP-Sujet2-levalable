# Rapport de projet NLP – Sujet 2 : Détection de SMS indésirables

* **Auteur :** Levalable Imouanga Heritier
* **Dépôt GitHub :** https://github.com
* **Déclaration d'utilisation d'IA :** Ce projet a été réalisé avec l'assistance d'un outil d'intelligence artificielle générative (aide à la structuration du dépôt, au débogage et à la rédaction).

## 1. Exploration et prétraitement des données
* **Déséquilibre des classes :** Environ 13,4 % de `spam` contre 86,6 % de `ham`.
* **Longueur des messages :** Les SMS indésirables sont nettement plus longs en moyenne que les messages légitimes.
* **Nettoyage :** Suppression de plusieurs centaines de doublons avant la séparation stratifiée (train / validation / test).

## 2. Comparaison des modèles (Jeu de test)
*(Tableau des scores Précision, Rappel, F1 à compléter après exécution sur Google Colab)*

## 3. Analyse des erreurs et impact métier
*(Classification d'au moins 10 erreurs de DistilBERT : spams déguisés, messages légitimes avec lien/numéro, SMS très courts — et discussion sur le coût des faux positifs).*
