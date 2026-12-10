"""train_models.py - Standalone Model Training & Parameter Export Pipeline.

Extracts empirical transition and emission frequencies from standard NLTK corpora:
- Universal POS: NLTK Brown + Penn Treebank mapped to the 12 Universal POS tags.
- CoNLL NER: NLTK Treebank with Named Entity tags mapped to the 9 CoNLL BIO states.

Applies state-proportional emission smoothing (preventing rare-tag inflation)
and exports compact JSON artifacts ready for instant loading in the interactive app.
"""

from collections import Counter
import os
import sys
from typing import Any, Dict, List, Tuple
import nltk
from nltk.chunk import tree2conlltags
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_manager import UNIVERSAL_POS_TAGS, CONLL_NER_TAGS, save_model


def train_pos_hmm(
    alpha_trans: float = 0.01,
    eps_emit: float = 1e-4,
    min_word_freq: int = 2,
    max_vocab_size: int = 25000,
) -> Tuple[List[str], Dict[str, int], np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Train HMM on Brown + Penn Treebank with Universal POS tagset."""
    print("Training POS HMM on Brown + Penn Treebank (Universal Tagset)...")
    tagged_sents = list(nltk.corpus.treebank.tagged_sents(tagset="universal"))
    corpora_used = ["Penn Treebank"]
    try:
        brown_sents = list(nltk.corpus.brown.tagged_sents(tagset="universal"))
        tagged_sents = brown_sents + tagged_sents
        corpora_used.insert(0, "Brown")
    except LookupError:
        print("Warning: Brown corpus not found; training on Penn Treebank only.")

    print(f"Total sentences: {len(tagged_sents)} ({', '.join(corpora_used)})")

    states = UNIVERSAL_POS_TAGS
    state_to_idx = {s: i for i, s in enumerate(states)}
    N = len(states)

    # 1. Build vocabulary with frequency threshold
    word_counts = Counter()
    for sent in tagged_sents:
        for word, _ in sent:
            word_counts[word.lower()] += 1

    common_words = [w for w, c in word_counts.most_common(max_vocab_size) if c >= min_word_freq]
    vocab = {w: i for i, w in enumerate(common_words)}
    M = len(vocab)
    print(f"Vocabulary size: {M} words")

    # 2. Count transitions, emissions, and initial states
    pi_counts = np.full(N, alpha_trans, dtype=np.float64)
    A_counts = np.full((N, N), alpha_trans, dtype=np.float64)
    B_counts = np.zeros((N, M), dtype=np.float64)

    for sent in tagged_sents:
        if not sent:
            continue
        _, first_tag = sent[0]
        if first_tag in state_to_idx:
            pi_counts[state_to_idx[first_tag]] += 1.0

        for t in range(len(sent)):
            word, tag = sent[t]
            w_lower = word.lower()
            if tag not in state_to_idx:
                continue
            st = state_to_idx[tag]

            if w_lower in vocab:
                B_counts[st, vocab[w_lower]] += 1.0

            if t < len(sent) - 1:
                _, next_tag = sent[t + 1]
                if next_tag in state_to_idx:
                    A_counts[st, state_to_idx[next_tag]] += 1.0

    # State-proportional emission smoothing prevents rare tags (e.g. CONJ, X)
    # from receiving higher smoothed probabilities than frequent tags on unseen pairs.
    state_totals = np.maximum(np.sum(B_counts, axis=1, keepdims=True), 1.0)
    B_smoothed = B_counts + eps_emit * (state_totals / M)

    pi_probs = pi_counts / np.sum(pi_counts)
    log_pi = np.log(np.maximum(pi_probs, 1e-300))

    A_probs = A_counts / np.sum(A_counts, axis=1, keepdims=True)
    log_A = np.log(np.maximum(A_probs, 1e-300))

    B_probs = B_smoothed / np.sum(B_smoothed, axis=1, keepdims=True)
    log_B = np.log(np.maximum(B_probs, 1e-300))

    metadata = {
        "corpus": " + ".join(corpora_used),
        "tagset": "Universal POS",
        "num_states": N,
        "case_sensitive": False,
    }
    return states, vocab, log_pi, log_A, log_B, metadata


def map_ner_tag(conll_tag: str) -> str:
    """Map raw NLTK entity tag to our 9 canonical CoNLL BIO tags."""
    if not conll_tag or conll_tag == "O":
        return "O"
    parts = conll_tag.split("-")
    prefix = parts[0]
    entity = parts[1] if len(parts) > 1 else ""

    if entity in ("PERSON", "PER"):
        ent_type = "PER"
    elif entity in ("ORGANIZATION", "ORG"):
        ent_type = "ORG"
    elif entity in ("GPE", "LOCATION", "LOC"):
        ent_type = "LOC"
    else:
        ent_type = "MISC"

    mapped = f"{prefix}-{ent_type}"
    return mapped if mapped in CONLL_NER_TAGS else "O"


def train_ner_hmm(
    alpha_trans: float = 0.05,
    eps_emit: float = 1e-3,
    min_word_freq: int = 1,
    max_vocab_size: int = 20000,
) -> Tuple[List[str], Dict[str, int], np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Train case-sensitive NER HMM on NLTK NE chunked Treebank sentences."""
    print("Training case-sensitive NER HMM on chunked Treebank...")
    tagged_sents = list(nltk.corpus.treebank.tagged_sents())
    print(f"Total sentences to chunk: {len(tagged_sents)}")

    states = CONLL_NER_TAGS
    state_to_idx = {s: i for i, s in enumerate(states)}
    N = len(states)

    all_ner_sents: List[List[Tuple[str, str]]] = []
    word_counts = Counter()
    for ne_tree in nltk.ne_chunk_sents(tagged_sents):
        conll_triples = tree2conlltags(ne_tree)
        ner_sent = [(w, map_ner_tag(bio)) for w, pos, bio in conll_triples]
        all_ner_sents.append(ner_sent)
        for w, _ in ner_sent:
            word_counts[w] += 1  # Case-sensitive vocabulary

    common_words = [w for w, c in word_counts.most_common(max_vocab_size) if c >= min_word_freq]
    vocab = {w: i for i, w in enumerate(common_words)}
    M = len(vocab)
    print(f"NER Cased Vocabulary size: {M} words")

    pi_counts = np.full(N, alpha_trans, dtype=np.float64)
    A_counts = np.full((N, N), alpha_trans, dtype=np.float64)
    B_counts = np.zeros((N, M), dtype=np.float64)

    hapax_cap = Counter()
    hapax_low = Counter()
    tot_state = Counter()

    for sent in all_ner_sents:
        if not sent:
            continue
        _, first_tag = sent[0]
        pi_counts[state_to_idx.get(first_tag, state_to_idx["O"])] += 1.0

        for t in range(len(sent)):
            word, tag = sent[t]
            st = state_to_idx.get(tag, state_to_idx["O"])
            tot_state[tag] += 1

            if word_counts[word] <= 1:
                if word and word[0].isupper():
                    hapax_cap[(tag, t > 0)] += 1
                else:
                    hapax_low[(tag, t > 0)] += 1

            if word in vocab:
                B_counts[st, vocab[word]] += 1.0

            if t < len(sent) - 1:
                _, next_tag = sent[t + 1]
                st_next = state_to_idx.get(next_tag, state_to_idx["O"])
                A_counts[st, st_next] += 1.0

    # Strictly penalize invalid BIO transitions (e.g. O -> I-PER or B-ORG -> I-PER)
    for i, s_from in enumerate(states):
        for j, s_to in enumerate(states):
            if s_to.startswith("I-"):
                entity = s_to.split("-")[1]
                if not (s_from == f"B-{entity}" or s_from == f"I-{entity}"):
                    A_counts[i, j] = 1e-9

    state_totals = np.maximum(np.sum(B_counts, axis=1, keepdims=True), 1.0)
    B_smoothed = B_counts + eps_emit * (state_totals / M)

    pi_probs = pi_counts / np.sum(pi_counts)
    log_pi = np.log(np.maximum(pi_probs, 1e-300))

    A_probs = A_counts / np.sum(A_counts, axis=1, keepdims=True)
    log_A = np.log(np.maximum(A_probs, 1e-300))

    B_probs = B_smoothed / np.sum(B_smoothed, axis=1, keepdims=True)
    log_B = np.log(np.maximum(B_probs, 1e-300))

    metadata = {
        "corpus": "NLTK NE Chunked Treebank",
        "tagset": "CoNLL 9-state BIO",
        "num_states": N,
        "case_sensitive": True,
        "hapax_cap_mid": {s: float((hapax_cap[(s, True)] + 0.1) / (tot_state[s] + 1.0)) for s in states},
        "hapax_cap_init": {s: float((hapax_cap[(s, False)] + 0.1) / (tot_state[s] + 1.0)) for s in states},
        "hapax_low_mid": {s: float((hapax_low[(s, True)] + 0.1) / (tot_state[s] + 1.0)) for s in states},
        "hapax_low_init": {s: float((hapax_low[(s, False)] + 0.1) / (tot_state[s] + 1.0)) for s in states},
    }
    return states, vocab, log_pi, log_A, log_B, metadata


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    pos_path = os.path.join(models_dir, "pos_model.json")
    ner_path = os.path.join(models_dir, "ner_model.json")

    pos_states, pos_vocab, pos_log_pi, pos_log_A, pos_log_B, pos_meta = train_pos_hmm()
    save_model(
        pos_path,
        pos_states,
        pos_vocab,
        pos_log_pi,
        pos_log_A,
        pos_log_B,
        metadata=pos_meta,
    )
    print(f"Saved POS model to {pos_path}")

    ner_states, ner_vocab, ner_log_pi, ner_log_A, ner_log_B, ner_meta = train_ner_hmm()
    save_model(
        ner_path,
        ner_states,
        ner_vocab,
        ner_log_pi,
        ner_log_A,
        ner_log_B,
        metadata=ner_meta,
    )
    print(f"Saved NER model to {ner_path}")
    print("Model generation completed successfully!")


if __name__ == "__main__":
    main()
