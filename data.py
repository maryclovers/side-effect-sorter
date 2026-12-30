"""makes the training list and the test list. python data.py

to learn from: the Human Phenotype Ontology, a public list of about 19,000 signs and symptoms with every name people use for them.
to be tested on: side effects that real case reports blamed on a drug, from the ADE corpus.
nothing in the test is ever in the training, under any of its names.
"""
import json
import random
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path
from urllib.request import urlopen

import pandas as pd

HERE = Path(__file__).parent
TERMS = "https://github.com/obophenotype/human-phenotype-ontology/releases/download/{}/hp.obo"
VERSION = "v2026-12-09"
CASES = "https://huggingface.co/datasets/ade-benchmark-corpus/ade_corpus_v2/resolve/main/Ade_corpus_v2_drug_ade_relation/train-00000-of-00001.parquet"
SYSTEMS = {
    "Abnormality of the nervous system": "brain and nerves", "Abnormality of the cardiovascular system": "heart and circulation",
    "Abnormality of metabolism/homeostasis": "metabolism and blood chemistry", "Abnormality of the eye": "eyes",
    "Abnormality of the digestive system": "digestion and liver", "Abnormality of the genitourinary system": "kidneys, bladder and genitals",
    "Abnormality of the respiratory system": "breathing", "Abnormality of the integument": "skin, hair and nails",
    "Abnormality of blood and blood-forming tissues": "blood", "Abnormality of the musculoskeletal system": "muscles and bones",
    "Abnormality of the immune system": "immune system and infections", "Abnormality of the endocrine system": "hormones",
}


def fetch(address, name):
    path = HERE / "data" / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(urlopen(address, timeout=300).read())
    return path


def read_terms(path):
    terms = {}
    for block in path.read_text(encoding="utf-8").split("\n[Term]\n")[1:]:
        lines = lambda key: re.findall(rf"^{key}: (.+)$", block, re.M)
        if lines("is_obsolete") == ["true"]:
            continue
        synonyms = [re.match(r'"(.*?)" (\w+)', s).groups() for s in lines("synonym")]
        terms[lines("id")[0]] = {"name": lines("name")[0], "parents": [p.split(" ")[0] for p in lines("is_a")],
                                 "exact": [s for s, kind in synonyms if kind == "EXACT"], "all": [s for s, _ in synonyms]}
    return terms


def body_systems(terms):
    """walks up the tree from each term to the part of the body it belongs to. some belong to more than one."""
    tops = {i: SYSTEMS.get(t["name"], "other") for i, t in terms.items() if "HP:0000118" in t["parents"]}

    @lru_cache(None)
    def up(i):
        return frozenset([tops[i]]) if i in tops else frozenset().union(*[up(p) for p in terms[i]["parents"] if p in terms])
    return {i: up(i) for i in terms}


def build(terms, effects, seed=0):
    systems = body_systems(terms)
    by_name = defaultdict(set)
    for i, t in terms.items():
        for name in [t["name"], *t["exact"]]:
            by_name[name.lower()].add(i)

    # a test note is a real side effect that belongs to exactly one part of the body
    test, used = [], set()
    for effect in sorted({e.lower().strip() for e in effects}):
        ids = by_name.get(effect, set())
        found = frozenset().union(*[systems[i] for i in ids]) if ids else frozenset()
        if len(found) == 1 and next(iter(found)) in SYSTEMS.values():
            test.append({"note": effect, "system": next(iter(found))})
            used |= ids
    seen = {t["note"] for t in test}

    learn = []
    for i, t in terms.items():
        if i in used or len(systems[i]) != 1 or next(iter(systems[i])) not in SYSTEMS.values():
            continue
        for name in {n.lower() for n in [t["name"], *t["all"]]} - seen:
            learn.append({"term": i, "note": name, "system": next(iter(systems[i]))})
    learn = pd.DataFrame(learn).drop_duplicates("note")
    # one in ten terms is kept back to choose settings with. all the names of a term go to the same side
    ids = sorted(learn["term"].unique())
    random.Random(seed).shuffle(ids)
    learn["part"] = learn["term"].isin(set(ids[: len(ids) // 10])).map({True: "check", False: "learn"})
    return learn, pd.DataFrame(test)


if __name__ == "__main__":
    terms = read_terms(fetch(TERMS.format(VERSION), "hp.obo"))
    effects = pd.read_parquet(fetch(CASES, "ade.parquet"))["effect"]
    learn, test = build(terms, effects)
    learn.to_csv(HERE / "data/learn.csv", index=False)
    test.to_csv(HERE / "data/test.csv", index=False)
    print(learn["part"].value_counts().to_dict(), len(test), "test notes")
    print(test["system"].value_counts().to_string())
