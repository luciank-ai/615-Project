"""train_models.py - Standalone Model Training & Parameter Export Pipeline.

Extracts empirical transition and emission frequencies from standard NLTK corpora:
- Universal POS: NLTK Penn Treebank mapped to the 12 Universal POS tags.
- CoNLL NER: NLTK Treebank with Named Entity tags mapped to the 9 CoNLL BIO states.

Applies Laplace (add-alpha) smoothing and exports compact, lightweight JSON artifacts
ready for instant loading in the interactive application.
"""

from collections import Counter, defaultdict
import os
import sys
from typing import Dict, List, Set, Tuple
import nltk
from nltk.chunk import tree2conlltags
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_manager import UNIVERSAL_POS_TAGS, CONLL_NER_TAGS, save_model


def train_pos_hmm(
    alpha: float = 0.5,
    min_word_freq: int = 2,
    max_vocab_size: int = 12000,
) -> Tuple[List[str], Dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    """Train HMM on Penn Treebank with Universal POS tagset."""
    print("Training POS HMM on Penn Treebank (Universal Tagset)...")
    tagged_sents = list(nltk.corpus.treebank.tagged_sents(tagset="universal"))
    print(f"Total sentences: {len(tagged_sents)}")

    states = UNIVERSAL_POS_TAGS
    state_to_idx = {s: i for i, s in enumerate(states)}
    N = len(states)

    # 1. Build vocabulary with frequency threshold
    word_counts = Counter()
    for sent in tagged_sents:
        for word, _ in sent:
            word_counts[word.lower()] += 1

    # Keep frequent words
    common_words = [w for w, c in word_counts.most_common(max_vocab_size) if c >= min_word_freq]
    vocab = {w: i for i, w in enumerate(common_words)}
    M = len(vocab)
    print(f"Vocabulary size: {M} words")

    # 2. Count transitions, emissions, and initial states
    pi_counts = np.full(N, alpha, dtype=np.float64)
    A_counts = np.full((N, N), alpha, dtype=np.float64)
    B_counts = np.full((N, M), alpha, dtype=np.float64)

    for sent in tagged_sents:
        if not sent:
            continue
        first_word, first_tag = sent[0]
        if first_tag in state_to_idx:
            s0 = state_to_idx[first_tag]
            pi_counts[s0] += 1.0

        for t in range(len(sent)):
            word, tag = sent[t]
            w_lower = word.lower()
            if tag not in state_to_idx:
                continue
            st = state_to_idx[tag]

            if w_lower in vocab:
                w_idx = vocab[w_lower]
                B_counts[st, w_idx] += 1.0

            if t < len(sent) - 1:
                next_word, next_tag = sent[t + 1]
                if next_tag in state_to_idx:
                    st_next = state_to_idx[next_tag]
                    A_counts[st, st_next] += 1.0

    # 3. Normalize to probabilities and take log
    pi_probs = pi_counts / np.sum(pi_counts)
    log_pi = np.log(np.maximum(pi_probs, 1e-300))

    A_probs = A_counts / np.sum(A_counts, axis=1, keepdims=True)
    log_A = np.log(np.maximum(A_probs, 1e-300))

    B_probs = B_counts / np.sum(B_counts, axis=1, keepdims=True)
    log_B = np.log(np.maximum(B_probs, 1e-300))

    return states, vocab, log_pi, log_A, log_B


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
    alpha: float = 0.2,
    min_word_freq: int = 1,
    max_vocab_size: int = 12000,
) -> Tuple[List[str], Dict[str, int], np.ndarray, np.ndarray, np.ndarray]:
    """Train HMM on NLTK NE chunked treebank sentences."""
    print("Training NER HMM on chunked Treebank...")
    tagged_sents = list(nltk.corpus.treebank.tagged_sents())
    print(f"Total sentences to chunk: {len(tagged_sents)}")

    states = CONLL_NER_TAGS
    state_to_idx = {s: i for i, s in enumerate(states)}
    N = len(states)

    # Chunk sentences into BIO entity tags
    all_ner_sents = []
    word_counts = Counter()
    for sent in tagged_sents:
        ne_tree = nltk.ne_chunk(sent)
        conll_triples = tree2conlltags(ne_tree)
        ner_sent = [(w, map_ner_tag(bio)) for w, pos, bio in conll_triples]
        all_ner_sents.append(ner_sent)
        for w, _ in ner_sent:
            word_counts[w.lower()] += 1

    common_words = [w for w, c in word_counts.most_common(max_vocab_size) if c >= min_word_freq]
    vocab = {w: i for i, w in enumerate(common_words)}
    M = len(vocab)
    print(f"NER Vocabulary size: {M} words")

    pi_counts = np.full(N, alpha, dtype=np.float64)
    A_counts = np.full((N, N), alpha, dtype=np.float64)
    B_counts = np.full((N, M), alpha, dtype=np.float64)

    # Prevent impossible BIO transitions (e.g. O -> I-PER)
    for i, s_from in enumerate(states):
        for j, s_to in enumerate(states):
            if s_to.startswith("I-"):
                entity = s_to.split("-")[1]
                # Can only transition to I-X from B-X or I-X
                if not (s_from == f"B-{entity}" or s_from == f"I-{entity}"):
                    A_counts[i, j] = 1e-6  # very strong penalty

    for sent in all_ner_sents:
        if not sent:
            continue
        _, first_tag = sent[0]
        s0 = state_to_idx.get(first_tag, state_to_idx["O"])
        pi_counts[s0] += 1.0

        for t in range(len(sent)):
            word, tag = sent[t]
            st = state_to_idx.get(tag, state_to_idx["O"])
            w_lower = word.lower()

            if w_lower in vocab:
                w_idx = vocab[w_lower]
                B_counts[st, w_idx] += 1.0

            if t < len(sent) - 1:
                _, next_tag = sent[t + 1]
                st_next = state_to_idx.get(next_tag, state_to_idx["O"])
                A_counts[st, st_next] += 1.0

    pi_probs = pi_counts / np.sum(pi_counts)
    log_pi = np.log(np.maximum(pi_probs, 1e-300))

    A_probs = A_counts / np.sum(A_counts, axis=1, keepdims=True)
    log_A = np.log(np.maximum(A_probs, 1e-300))

    B_probs = B_counts / np.sum(B_counts, axis=1, keepdims=True)
    log_B = np.log(np.maximum(B_probs, 1e-300))

    return states, vocab, log_pi, log_A, log_B


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(base_dir, "models")
    os.makedirs(models_dir, exist_ok=True)

    pos_path = os.path.join(models_dir, "pos_model.json")
    ner_path = os.path.join(models_dir, "ner_model.json")

    # Train POS
    pos_states, pos_vocab, pos_log_pi, pos_log_A, pos_log_B = train_pos_hmm()
    save_model(
        pos_path,
        pos_states,
        pos_vocab,
        pos_log_pi,
        pos_log_A,
        pos_log_B,
        metadata={"corpus": "Penn Treebank", "tagset": "Universal POS", "num_states": len(pos_states)},
    )
    print(f"Saved POS model to {pos_path}")

    # Train NER
    ner_states, ner_vocab, ner_log_pi, ner_log_A, ner_log_B = train_ner_hmm()
    save_model(
        ner_path,
        ner_states,
        ner_vocab,
        ner_log_pi,
        ner_log_A,
        ner_log_B,
        metadata={"corpus": "NLTK NE Chunked Treebank", "tagset": "CoNLL 9-state BIO", "num_states": len(ner_states)},
    )
    print(f"Saved NER model to {ner_path}")
    print("Model generation completed successfully!")


if __name__ == "__main__":
    main()
