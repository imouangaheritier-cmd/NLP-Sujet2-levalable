# Détection de SMS indésirables (NLP - Sujet 2)

Projet de classification binaire de messages SMS (`ham` vs `spam`) comparant des approches classiques (TF-IDF + Naive Bayes / SVM), des représentations denses (Sentence-Transformers) et un modèle Transformer fine-tuné (`DistilBERT`), accompagné d'une interface web interactive Gradio.

## Structure du dépôt

```text
├── app/
│   └── app.py                # Application web interactive Gradio
├── docs/
│   └── rapport.md            # Rapport d'analyse et résultats du projet
├── notebooks/
│   └── exploration.py        # Script d'analyse exploratoire des données
├── src/
│   └── train_eval.py         # Pipeline complet (prétraitement, entraînement, évaluation)
├── .gitignore                # Exclusion des données brutes et des poids du modèle
├── requirements.txt          # Dépendances Python du projet
└── README.md                 # Documentation d'installation et d'utilisation
```

## Installation

1. Cloner le dépôt :
   ```bash
   git clone https://github.com
   cd NLP-Sujet2-levalable
   ```

2. Installer les dépendances :
   ```bash
   pip install -r requirements.txt
   ```

3. Télécharger le jeu de données :
   * Récupérer l'archive **SMS Spam Collection** depuis le dépôt [UCI Machine Learning Repository](https://uci.edu).
   * Créer un dossier `data/` à la racine du projet et y placer le fichier `SMSSpamCollection` (non inclus dans Git).

## Régénération du modèle et exécution

Les poids du modèle fine-tuné (`modele_distilbert/`) ne sont pas stockés sur GitHub en raison de leur taille. Pour les régénérer et afficher les métriques d'évaluation :

```bash
python src/train_eval.py
```
*(L'exécution sur GPU via Google Colab est recommandée pour l'entraînement de DistilBERT).*

## Lancement de l'application Gradio

Une fois le dossier `modele_distilbert/` généré à la racine du projet :

```bash
cd app
python app.py
```
Ouvrir ensuite l'URL locale affichée dans le terminal (généralement `http://127.0.0.1:7860`).
