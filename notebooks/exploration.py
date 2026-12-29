import random, numpy as np, pandas as pd
import matplotlib.pyplot as plt

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

df = pd.read_csv("data/SMSSpamCollection", sep="\t", names=["label", "text"])
df["y"] = (df["label"] == "spam").astype(int)

print(df.shape)
print(df["label"].value_counts(normalize=True))
print("Doublons :", df.duplicated().sum())

df["n_mots"] = df["text"].str.split().str.len()
print(df.groupby("label")["n_mots"].describe())

df.boxplot(column="n_mots", by="label")
plt.show()

print(df[df.y == 1].sample(5, random_state=SEED)["text"].tolist())
print(df[df.y == 0].sample(5, random_state=SEED)["text"].tolist())
