"""test_models.py - Linguistic, Smoothing, and Showcase Verification Tests."""

import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pytest

from data_manager import build_sentence_emissions, load_model, tokenize, SHOWCASE_EXAMPLES
from hmm_engine import baum_welch_step, viterbi

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@pytest.fixture(scope="module")
def pos_model():
    return load_model(os.path.join(PROJECT_ROOT, "models", "pos_model.json"))


@pytest.fixture(scope="module")
def ner_model():
    return load_model(os.path.join(PROJECT_ROOT, "models", "ner_model.json"))


def _tag_pos(model, text):
    toks = tokenize(text)
    em, _ = build_sentence_emissions(
        toks, model["vocab"], model["log_B"], model["states"], "pos", model.get("metadata")
    )
    v = viterbi(em, model["log_pi"], model["log_A"])
    return toks, [model["states"][s] for s in v["path"]]


def _tag_ner(model, text):
    toks = tokenize(text)
    em, _ = build_sentence_emissions(
        toks, model["vocab"], model["log_B"], model["states"], "ner", model.get("metadata")
    )
    v = viterbi(em, model["log_pi"], model["log_A"])
    return toks, [model["states"][s] for s in v["path"]]


def test_pos_showcase_disambiguation(pos_model):
    """Verify primary POS showcase sentences disambiguate ambiguous words properly."""
    # 1. Syntactic context: flies VERB -> NOUN
    toks, tags = _tag_pos(pos_model, SHOWCASE_EXAMPLES["pos"][0]["text"])
    assert tags == ["NOUN", "VERB", "ADV", ".", "DET", "NOUN", "VERB", "DET", "NOUN", "."]

    # 2. Polysemy: like VERB -> ADP, flies NOUN
    toks, tags = _tag_pos(pos_model, SHOWCASE_EXAMPLES["pos"][1]["text"])
    assert tags == ["PRON", "VERB", "PRT", "VERB", "DET", "NOUN", "VERB", "ADP", "DET", "NOUN", "."]

    # 3. Triple polysemy: watch VERB -> VERB -> NOUN
    toks, tags = _tag_pos(pos_model, SHOWCASE_EXAMPLES["pos"][2]["text"])
    assert tags == ["PRON", "VERB", "DET", "NOUN", "VERB", "DET", "ADJ", "NOUN", "."]

    # 4. Contractions & OOV morphology
    toks, tags = _tag_pos(pos_model, SHOWCASE_EXAMPLES["pos"][3]["text"])
    assert tags == ["PRON", "VERB", "VERB", "PRT", "VERB", "ADJ", "NOUN", "ADV", "."]


def test_ner_showcase_disambiguation(ner_model):
    """Verify NER showcase sentences disambiguate ORG, PER, LOC, and lowercase O."""
    toks, tags = _tag_ner(ner_model, SHOWCASE_EXAMPLES["ner"][0]["text"])
    assert tags == ["O", "B-ORG", "I-ORG", "O", "O", "B-PER", "I-PER", "O", "O", "B-LOC", "O"]

    toks, tags = _tag_ner(ner_model, SHOWCASE_EXAMPLES["ner"][1]["text"])
    assert tags == ["B-PER", "I-PER", "O", "B-LOC", "O", "O", "O", "O", "O", "B-LOC", "I-LOC", "O", "O"]


def test_smoothing_no_rare_state_inflation(pos_model, ner_model):
    """Verify observed words in common states (O, NOUN) beat unobserved rare states (I-MISC, CONJ)."""
    # In NER: 'visited' and 'announced' were observed in 'O', never in 'I-MISC'
    for word in ["visited", "announced", "reported", "crossed"]:
        assert word in ner_model["vocab"]
        w_idx = ner_model["vocab"][word]
        o_idx = ner_model["states"].index("O")
        imisc_idx = ner_model["states"].index("I-MISC")
        assert ner_model["log_B"][o_idx, w_idx] > ner_model["log_B"][imisc_idx, w_idx]

    # In POS: 'running' was observed as VERB, never as DET or CONJ
    w_idx = pos_model["vocab"]["running"]
    verb_idx = pos_model["states"].index("VERB")
    det_idx = pos_model["states"].index("DET")
    conj_idx = pos_model["states"].index("CONJ")
    assert pos_model["log_B"][verb_idx, w_idx] > pos_model["log_B"][det_idx, w_idx]
    assert pos_model["log_B"][verb_idx, w_idx] > pos_model["log_B"][conj_idx, w_idx]


def test_contraction_and_possessive_tokenization():
    """Verify negative contractions stay intact and possessive 's splits cleanly."""
    assert tokenize("She doesn't like Apple's phone.") == ["She", "doesn't", "like", "Apple", "'s", "phone", "."]


def test_map_em_preserves_pretrained_pos_knowledge(pos_model):
    """Verify MAP-EM adaptation with prior_weight preserves unrelated vocabulary emissions."""
    toks = tokenize("The government announced substantial reforms yesterday .")
    em, oids = build_sentence_emissions(
        toks, pos_model["vocab"], pos_model["log_B"], pos_model["states"], "pos", pos_model.get("metadata")
    )
    pi, A, B, _ = baum_welch_step(
        [em],
        [oids],
        pos_model["log_pi"],
        pos_model["log_A"],
        pos_model["log_B"],
        vocab_size=len(pos_model["vocab"]),
        pseudocount=1e-4,
        prior_weight=500.0,
    )
    test_toks = tokenize("We watch the guards watch the old watch .")
    em2, _ = build_sentence_emissions(
        test_toks, pos_model["vocab"], B, pos_model["states"], "pos", pos_model.get("metadata")
    )
    v2 = viterbi(em2, pi, A)
    assert [pos_model["states"][s] for s in v2["path"]] == ["PRON", "VERB", "DET", "NOUN", "VERB", "DET", "ADJ", "NOUN", "."]
