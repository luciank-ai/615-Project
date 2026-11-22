"""data_manager.py - Data Management, Tokenization, Morphological OOV, and Model I/O.

Handles:
- Regex-based NLP tokenization
- Morphologically conditioned emission smoothing for Out-of-Vocabulary (OOV) tokens
- Model serialization and deserialization (JSON format)
- Curated benchmark showcase examples with pedagogical notes
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

# Universal 12 POS tagset definition
UNIVERSAL_POS_TAGS = [
    "ADJ",   # Adjective
    "ADP",   # Adposition (preposition / postposition)
    "ADV",   # Adverb
    "CONJ",  # Conjunction
    "DET",   # Determiner / article
    "NOUN",  # Noun (including proper nouns in Universal scheme)
    "NUM",   # Numeral
    "PRON",  # Pronoun
    "PRT",   # Particle
    "VERB",  # Verb
    ".",     # Punctuation
    "X",     # Other / foreign / symbol
]

# CoNLL 9-State NER BIO scheme definition
CONLL_NER_TAGS = [
    "O",       # Outside of any entity
    "B-PER",   # Beginning of Person entity
    "I-PER",   # Inside of Person entity
    "B-ORG",   # Beginning of Organization entity
    "I-ORG",   # Inside of Organization entity
    "B-LOC",   # Beginning of Location entity
    "I-LOC",   # Inside of Location entity
    "B-MISC",  # Beginning of Miscellaneous entity
    "I-MISC",  # Inside of Miscellaneous entity
]

# Tag Descriptions for user inspection
TAG_DESCRIPTIONS = {
    # POS
    "ADJ": "Adjective (e.g. quick, blue, great)",
    "ADP": "Adposition / Preposition (e.g. in, of, at, with)",
    "ADV": "Adverb (e.g. really, silently, quickly)",
    "CONJ": "Conjunction (e.g. and, or, but)",
    "DET": "Determiner (e.g. the, a, this, every)",
    "NOUN": "Noun (e.g. apple, time, arrow, student)",
    "NUM": "Numeral (e.g. 1, 42, first, two)",
    "PRON": "Pronoun (e.g. they, it, who, someone)",
    "PRT": "Particle (e.g. 's, not, off, up)",
    "VERB": "Verb (e.g. flies, can, run, announced)",
    ".": "Punctuation marks (e.g. ., !, ?, ,, ;)",
    "X": "Other / Foreign words / Symbols",
    # NER
    "O": "Outside of named entities (common words)",
    "B-PER": "Beginning of a Person name (e.g. George, Paris)",
    "I-PER": "Inside continuation of a Person name (e.g. Washington, Jackson)",
    "B-ORG": "Beginning of an Organization (e.g. Apple, Washington)",
    "I-ORG": "Inside continuation of an Organization (e.g. Post)",
    "B-LOC": "Beginning of a Location (e.g. Paris, Delaware)",
    "I-LOC": "Inside continuation of a Location (e.g. River)",
    "B-MISC": "Beginning of a Miscellaneous entity (e.g. Nobel, Olympic)",
    "I-MISC": "Inside continuation of a Miscellaneous entity (e.g. Prize)",
}

# Curated Ambiguity Benchmarks
SHOWCASE_EXAMPLES = {
    "pos": [
        {
            "title": "Syntactic Ambiguity (flies / like)",
            "text": "Time flies like an arrow ; fruit flies like a banana .",
            "notes": (
                "Notice how 'flies' shifts from VERB ('Time flies') to NOUN ('fruit flies'), "
                "and 'like' shifts from PREP/ADP ('like an arrow') to VERB ('fruit flies like'). "
                "The HMM transition matrix prior resolves this emission ambiguity!"
            ),
        },
        {
            "title": "Modal vs. Noun Polysemy (can / fish)",
            "text": "They can fish in a can .",
            "notes": (
                "The word 'can' appears first as a modal VERB following PRON 'They', "
                "and later as a NOUN preceded by DET 'a'. 'Fish' functions as a VERB. "
                "Watch how the Viterbi trellis transitions navigate this."
            ),
        },
        {
            "title": "Garden-Path Syntax (man)",
            "text": "The old man the boat .",
            "notes": (
                "A classic linguistic garden-path sentence: 'man' is used as a VERB ('to operate/crew') "
                "rather than a NOUN, and 'old' is the nominal subject."
            ),
        },
    ],
    "ner": [
        {
            "title": "Entity vs. Common Noun & Polysemy (Apple / Paris)",
            "text": "Apple announced that Paris Jackson visited Paris yesterday .",
            "notes": (
                "Disambiguates 'Apple' as an Organization (B-ORG) rather than fruit, "
                "'Paris Jackson' as a Person (B-PER, I-PER), and 'Paris' as a Location (B-LOC). "
                "Contextual transition probabilities guide the entity classification."
            ),
        },
        {
            "title": "Identical Token Across Three Entity Types (Washington)",
            "text": "The Washington Post reported that George Washington crossed the Delaware River in Washington .",
            "notes": (
                "The single word 'Washington' appears 3 times with 3 completely different entities: "
                "B-ORG ('The Washington Post'), I-PER ('George Washington'), and B-LOC ('in Washington')."
            ),
        },
    ],
}


def tokenize(text: str) -> List[str]:
    """Tokenize user input into words, punctuation, and contractions cleanly."""
    if not text or not text.strip():
        return []
    # Regex splitting words, contractions, numbers, and individual punctuation marks
    pattern = r"\w+(?:'\w+)?|[^\w\s]"
    tokens = re.findall(pattern, text)
    return tokens


def get_morphological_emission_logprobs(
    token: str,
    states: List[str],
    task: str = "pos",
) -> np.ndarray:
    """Computes a smoothed emission distribution for unknown words using morphological cues.

    Prevents uniform flat noise on OOV words by utilizing capitalization,
    digits, and productive grammatical suffixes.
    """
    N = len(states)
    probs = np.full(N, 0.05, dtype=np.float64)
    state_to_idx = {s: i for i, s in enumerate(states)}

    is_title = token[0].isupper() if token else False
    is_all_caps = token.isupper() if len(token) > 1 else False
    is_numeric = any(c.isdigit() for c in token)
    is_punct = all(not c.isalnum() for c in token)
    lower = token.lower()

    if task == "pos":
        if is_punct:
            if "." in state_to_idx:
                probs[state_to_idx["."]] += 10.0
        elif is_numeric:
            if "NUM" in state_to_idx:
                probs[state_to_idx["NUM"]] += 10.0
        else:
            if is_title or is_all_caps:
                if "NOUN" in state_to_idx:
                    probs[state_to_idx["NOUN"]] += 6.0
            if lower.endswith(("ing", "ed", "ize", "ise", "ate")):
                if "VERB" in state_to_idx:
                    probs[state_to_idx["VERB"]] += 7.0
            if lower.endswith("ly"):
                if "ADV" in state_to_idx:
                    probs[state_to_idx["ADV"]] += 8.0
            if lower.endswith(("able", "ible", "al", "ful", "ic", "ive", "less", "ous")):
                if "ADJ" in state_to_idx:
                    probs[state_to_idx["ADJ"]] += 7.0
            if lower.endswith(("tion", "ment", "ness", "ity", "ism", "er", "or", "ist", "ship")):
                if "NOUN" in state_to_idx:
                    probs[state_to_idx["NOUN"]] += 7.0

    elif task == "ner":
        if is_punct or is_numeric:
            if "O" in state_to_idx:
                probs[state_to_idx["O"]] += 10.0
        elif is_title or is_all_caps:
            # Boost entity start tags
            for ent in ["B-PER", "B-ORG", "B-LOC", "B-MISC"]:
                if ent in state_to_idx:
                    probs[state_to_idx[ent]] += 3.0
            if "O" in state_to_idx:
                probs[state_to_idx["O"]] += 1.0
        else:
            # Lowercase words in English are predominantly non-entities
            if "O" in state_to_idx:
                probs[state_to_idx["O"]] += 8.0

    # Normalize to probabilities then convert to log
    probs = probs / np.sum(probs)
    return np.log(np.maximum(probs, 1e-12))


def build_sentence_emissions(
    tokens: List[str],
    vocab: Dict[str, int],
    log_B: np.ndarray,
    states: List[str],
    task: str = "pos",
) -> Tuple[np.ndarray, List[Optional[int]]]:
    """Builds the (T, N) emission log-probability matrix for a sequence of tokens.

    Known words query the pre-trained empirical emission matrix;
    Unknown words are smoothed with morphological heuristics.
    """
    T = len(tokens)
    N = len(states)
    emission_matrix = np.zeros((T, N), dtype=np.float64)
    obs_ids: List[Optional[int]] = []

    for t, tok in enumerate(tokens):
        w_lower = tok.lower()
        if w_lower in vocab:
            w_idx = vocab[w_lower]
            emission_matrix[t, :] = log_B[:, w_idx]
            obs_ids.append(w_idx)
        else:
            # OOV token: use morphological heuristics
            morph_logprobs = get_morphological_emission_logprobs(tok, states, task=task)
            emission_matrix[t, :] = morph_logprobs
            obs_ids.append(None)

    return emission_matrix, obs_ids


def save_model(
    filepath: str,
    states: List[str],
    vocab: Dict[str, int],
    log_pi: np.ndarray,
    log_A: np.ndarray,
    log_B: np.ndarray,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Serializes an HMM model to a JSON file."""
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    payload = {
        "metadata": metadata or {},
        "states": states,
        "vocab": vocab,
        "log_pi": log_pi.tolist(),
        "log_A": log_A.tolist(),
        "log_B": log_B.tolist(),
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)


def load_model(filepath: str) -> Dict[str, Any]:
    """Loads an HMM model from a JSON file into numpy arrays."""
    with open(filepath, "r", encoding="utf-8") as f:
        payload = json.load(f)

    return {
        "metadata": payload.get("metadata", {}),
        "states": payload["states"],
        "vocab": payload["vocab"],
        "log_pi": np.array(payload["log_pi"], dtype=np.float64),
        "log_A": np.array(payload["log_A"], dtype=np.float64),
        "log_B": np.array(payload["log_B"], dtype=np.float64),
    }
