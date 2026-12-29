import random
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import torch

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from sentence_transformers import SentenceTransformer
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
    set_seed,
)

# ==========================================
# CONFIGURATION GLOBALE
# ==========================================
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
set_seed(SEED)

# ==========================================
# PARTIE 1 – EXPLORATION DES DONNÉES
# ==========================================
df = pd.read_csv("data/SMSSpamCollection", sep="\t", names=["label", "text"])
df["y"] = (df["label"] == "spam").astype(int)

print("--- PARTIE 1 : EXPLORATION ---")
print("Dimensions initiales :", df.shape)
print("\nRépartition des classes :")
print(df["label"].value_counts(normalize=True))
print("\nNombre de doublons :", df.duplicated().sum())

df["n_mots"] = df["text"].str.split().str.len()
print("\nStatistiques du nombre de mots par classe :")
print(df.groupby("label")["n_mots"].describe())

df.boxplot(column="n_mots", by="label")
plt.title("Distribution du nombre de mots par classe")
plt.suptitle("")
plt.xlabel("Classe")
plt.ylabel("Nombre de mots")
plt.show()

print("\nExemples de SPAM :", df[df.y == 1].sample(5, random_state=SEED)["text"].tolist())
print("Exemples de HAM :", df[df.y == 0].sample(5, random_state=SEED)["text"].tolist())

# ==========================================
# PARTIE 2 – PRÉTRAITEMENT ET SÉPARATION
# ==========================================
print("\n--- PARTIE 2 : PRÉTRAITEMENT ---")
df = df.drop_duplicates().reset_index(drop=True)

train_val, test = train_test_split(
    df, test_size=0.15, stratify=df.y, random_state=SEED
)
train, val = train_test_split(
    train_val, test_size=0.176, stratify=train_val.y, random_state=SEED
)
print(f"Tailles des jeux - Train : {len(train)}, Val : {len(val)}, Test : {len(test)}")

def nettoyer(t):
    t = t.lower()
    t = re.sub(r"http\S+|www\S+", " url ", t)
    t = re.sub(r"\d+", " nombre ", t)
    t = re.sub(r"[^a-z\s£$]", " ", t)
    return re.sub(r"\s+", " ", t).strip()

for d in (train, val, test):
    d["clean"] = d["text"].apply(nettoyer)

# ==========================================
# PARTIE 3a – MODÈLES DE RÉFÉRENCE (TF-IDF)
# ==========================================
print("\n--- PARTIE 3a : MODÈLES DE RÉFÉRENCE (TF-IDF) ---")
def evaluer(modele, colonne):
    modele.fit(train[colonne], train.y)
    pred = modele.predict(val[colonne])
    return f1_score(val.y, pred)

nb = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB(alpha=0.1)
)
svm = make_pipeline(
    TfidfVectorizer(ngram_range=(1, 2), min_df=2),
    LinearSVC(class_weight="balanced", random_state=SEED),
)

for nom, m in [("NB", nb), ("SVM", svm)]:
    print(
        f"{nom} -> F1 brut : {round(evaluer(m, 'text'), 4)} | F1 nettoyé : {round(evaluer(m, 'clean'), 4)}"
    )

# Entraînement final sur la colonne nettoyée
nb.fit(train["clean"], train.y)
svm.fit(train["clean"], train.y)

# ==========================================
# PARTIE 3b – APPROCHE PAR EMBEDDINGS
# ==========================================
print("\n--- PARTIE 3b : EMBEDDINGS (SENTENCE-TRANSFORMERS) ---")
enc = SentenceTransformer("all-MiniLM-L6-v2")
X_train = enc.encode(train["text"].tolist(), batch_size=64, show_progress_bar=True)
X_val = enc.encode(val["text"].tolist(), batch_size=64)

emb = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=SEED)
emb.fit(X_train, train.y)
print("Embeddings F1 validation :", round(f1_score(val.y, emb.predict(X_val)), 4))

# ==========================================
# PARTIE 3c – TRANSFORMER DISTILBERT
# ==========================================
print("\n--- PARTIE 3c : FINE-TUNING DISTILBERT ---")
NOM = "distilbert-base-uncased"
tok = AutoTokenizer.from_pretrained(NOM)

def vers_dataset(d):
    ds = Dataset.from_pandas(d[["text", "y"]].rename(columns={"y": "label"}))
    return ds.map(
        lambda b: tok(b["text"], truncation=True, max_length=128), batched=True
    )

ds_train, ds_val, ds_test = (
    vers_dataset(train),
    vers_dataset(val),
    vers_dataset(test),
)
model = AutoModelForSequenceClassification.from_pretrained(NOM, num_labels=2)

def metriques(p):
    pred = p.predictions.argmax(-1)
    return {"f1": f1_score(p.label_ids, pred)}

args = TrainingArguments(
    output_dir="out",
    num_train_epochs=3,
    learning_rate=2e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=64,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    seed=SEED,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=ds_train,
    eval_dataset=ds_val,
    processing_class=tok,
    compute_metrics=metriques,
)
trainer.train()
trainer.save_model("modele_distilbert")
tok.save_pretrained("modele_distilbert")

# ==========================================
# PARTIE 4 – ÉVALUATION FINALE SUR LE TEST
# ==========================================
print("\n--- PARTIE 4 : ÉVALUATION SUR LE JEU DE TEST ---")
X_test = enc.encode(test["text"].tolist(), batch_size=64)
pred_bert = trainer.predict(ds_test).predictions.argmax(-1)

preds = {
    "TF-IDF + NB": nb.predict(test["clean"]),
    "TF-IDF + SVM": svm.predict(test["clean"]),
    "Embeddings + LR": emb.predict(X_test),
    "DistilBERT": pred_bert,
}

lignes = []
for nom, p in preds.items():
    lignes.append(
        {
            "modèle": nom,
            "précision": precision_score(test.y, p),
            "rappel": recall_score(test.y, p),
            "F1": f1_score(test.y, p),
        }
    )
tableau = pd.DataFrame(lignes).round(4)
print(tableau)

sns.heatmap(
    confusion_matrix(test.y, pred_bert),
    annot=True,
    fmt="d",
    xticklabels=["ham", "spam"],
    yticklabels=["ham", "spam"],
)
plt.title("Matrice de confusion - DistilBERT")
plt.xlabel("Prédiction")
plt.ylabel("Réalité")
plt.show()

erreurs = test.assign(pred=pred_bert)
erreurs = erreurs[erreurs.y != erreurs.pred]
print(f"\nNombre total d'erreurs (DistilBERT) : {len(erreurs)}")
for _, r in erreurs.head(15).iterrows():
    print("vrai:", r.y, "prédit:", r.pred, "|", r.text)
