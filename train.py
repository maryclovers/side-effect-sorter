"""python train.py. fine-tunes a small medical language model with LoRA and saves its answers for the test notes.

LoRA leaves the model's own 110 million numbers alone and trains a small set of extra ones beside them.
that is why this runs on an ordinary computer with no graphics card.
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.pipeline import make_pipeline
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HERE = Path(__file__).parent
MODEL = "cambridgeltl/SapBERT-from-PubMedBERT-fulltext"  # PubMedBERT, after more practice on medical names that mean the same thing
ROUNDS, BATCH, SPEED = 3, 64, 1e-3


def batches(notes, size, order=None):
    order = np.arange(len(notes)) if order is None else order
    for start in range(0, len(order), size):
        yield order[start:start + size]


def answer(model, tokenizer, notes):
    model.eval()
    out = []
    with torch.no_grad():
        for pick in batches(notes, 128):
            words = tokenizer([notes[i] for i in pick], padding=True, truncation=True, max_length=48, return_tensors="pt")
            out.append(model(**words).logits.argmax(1).numpy())
    return np.concatenate(out)


def score(right, given):
    return {"accuracy": float(np.mean(np.array(right) == np.array(given))), "macro_f1": float(f1_score(right, given, average="macro"))}


def main():
    torch.manual_seed(0)
    data, test = pd.read_csv(HERE / "data/learn.csv"), pd.read_csv(HERE / "data/test.csv")
    learn, check = data[data["part"] == "learn"], data[data["part"] == "check"]
    systems = sorted(data["system"].unique())
    number = {s: i for i, s in enumerate(systems)}
    results, answers = {}, test.copy()

    # the plain version first. it only looks at pieces of words
    start = time.time()
    plain = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=2, sublinear_tf=True), LogisticRegression(max_iter=2000, C=20))
    plain.fit(learn["note"], learn["system"])
    took = time.time() - start
    answers["word pieces"] = plain.predict(test["note"])
    results["word pieces"] = {"minutes_to_train": took / 60, "check": score(check["system"], plain.predict(check["note"]))}

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=len(systems))
    model = get_peft_model(model, LoraConfig(task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.1, target_modules=["query", "value"]))
    trained, total = model.get_nb_trainable_parameters()
    notes, labels = learn["note"].tolist(), torch.tensor([number[s] for s in learn["system"]])
    steps = ROUNDS * int(np.ceil(len(notes) / BATCH))
    helper = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=SPEED, weight_decay=0.01)
    slow_down = torch.optim.lr_scheduler.OneCycleLR(helper, max_lr=SPEED, total_steps=steps, pct_start=0.1)
    rng, start = np.random.default_rng(0), time.time()
    for turn in range(ROUNDS):
        model.train()
        for pick in batches(notes, BATCH, rng.permutation(len(notes))):
            words = tokenizer([notes[i] for i in pick], padding=True, truncation=True, max_length=48, return_tensors="pt")
            loss = torch.nn.functional.cross_entropy(model(**words).logits, labels[pick])
            loss.backward()
            helper.step(); slow_down.step(); helper.zero_grad()
        given = [systems[i] for i in answer(model, tokenizer, check["note"].tolist())]
        print(f"round {turn + 1}, {(time.time() - start) / 60:.0f} minutes, right on {score(check['system'], given)['accuracy']:.1%} of the terms kept back", flush=True)
    minutes = (time.time() - start) / 60
    start = time.time()
    answers["fine-tuned"] = [systems[i] for i in answer(model, tokenizer, test["note"].tolist())]
    results["fine-tuned"] = {"minutes_to_train": minutes, "check": score(check["system"], given), "trained_numbers": trained, "all_numbers": total,
                             "seconds_for_the_test": time.time() - start}
    model.save_pretrained(HERE / "data/model")
    answers.to_csv(HERE / "answers.csv", index=False)
    (HERE / "training.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()
