import gradio as gr
from transformers import pipeline

clf = pipeline("text-classification", model="../modele_distilbert")

def predire(texte):
    r = clf(texte)[0]
    spam = r["label"] == "LABEL_1"
    return {
        "spam": r["score"] if spam else 1 - r["score"],
        "légitime": 1 - r["score"] if spam else r["score"]
    }

gr.Interface(
    fn=predire,
    inputs=gr.Textbox(lines=3, label="SMS"),
    outputs=gr.Label(num_top_classes=2),
    title="Détecteur de SMS indésirables"
).launch()
