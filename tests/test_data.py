import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))
from data import SYSTEMS, body_systems, build

LEFT, RIGHT = "Abnormality of the eye", "Abnormality of the respiratory system"


def term(name, *parents, exact=(), other=()):
    return {"name": name, "parents": list(parents), "exact": list(exact), "all": [*exact, *other]}


TERMS = {"HP:0000118": term("Phenotypic abnormality"), "E": term(LEFT, "HP:0000118"), "R": term(RIGHT, "HP:0000118"),
         "e1": term("Cataract", "E", exact=["Clouded lens"], other=["Lens opacity"]), "e2": term("Blurred vision", "E"), "r1": term("Cough", "R", exact=["Coughing"]),
         "both": term("Eye and lung thing", "E", "R")}


def test_a_term_belongs_to_the_top_of_its_branch():
    found = body_systems(TERMS)
    assert found["e1"] == {"eyes"} and found["both"] == {"eyes", "breathing"}


def test_no_name_of_a_test_note_is_ever_in_the_training():
    learn, test = build(TERMS, ["Cataract", "a thing nobody has heard of"])
    assert test["note"].tolist() == ["cataract"]
    assert not {"cataract", "clouded lens", "lens opacity"} & set(learn["note"])
    assert {"blurred vision", "cough", "coughing"} <= set(learn["note"])


def test_a_note_that_fits_two_places_is_left_out():
    learn, test = build(TERMS, ["Eye and lung thing"])
    assert len(test) == 0 and "eye and lung thing" not in set(learn["note"])


@pytest.mark.skipif(not (Path(__file__).parent.parent / "data/learn.csv").exists(), reason="run python data.py first")
def test_the_real_files_do_not_overlap():
    root = Path(__file__).parent.parent
    learn, test = pd.read_csv(root / "data/learn.csv"), pd.read_csv(root / "data/test.csv")
    assert not set(learn["note"]) & set(test["note"])
    assert not set(learn.loc[learn["part"] == "learn", "term"]) & set(learn.loc[learn["part"] == "check", "term"])
    assert set(test["system"]) == set(SYSTEMS.values())
