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
            "title": "Syntactic Context Disambiguation (flies: VERB vs. NOUN)",
            "text": "Time flies swiftly ; the flies love a banana .",
            "notes": (
                "Notice how 'flies' shifts from VERB ('Time flies swiftly') to NOUN ('the flies love'). "
                "The HMM transition matrix prior resolves the lexical ambiguity of 'flies' using "
                "the surrounding context (NOUN -> VERB -> ADV vs. DET -> NOUN -> VERB)."
            ),
        },
        {
            "title": "Lexical Polysemy: Verb vs. Preposition (like / flies)",
            "text": "I like to watch the flies fly like an arrow .",
            "notes": (
                "'like' appears first as a main VERB after PRON ('I like to watch') and later as an "
                "adposition/preposition ADP ('like an arrow'), while 'flies' is a NOUN after DET ('the flies') "
                "and 'fly' is a VERB."
            ),
        },
        {
            "title": "Triple Polysemy Across Contexts (watch: VERB / VERB / NOUN)",
            "text": "We watch the guards watch the old watch .",
            "notes": (
                "The exact same word 'watch' appears three times with distinct syntactic roles: "
                "finite VERB ('We watch'), bare-infinitive VERB ('guards watch'), and NOUN ('the old watch')."
            ),
        },
        {
            "title": "Contractions & OOV Morphological Suffixes",
            "text": "She doesn't want to buy shiny headphones quickly .",
            "notes": (
                "Demonstrates contraction handling ('doesn't' -> VERB) and morphologically conditioned "
                "smoothing for unseen words ('headphones' -> NOUN, 'quickly' -> ADV)."
            ),
        },
        {
            "title": "Model Limitation: Garden-Path Syntax (man)",
            "text": "The old man the boat .",
            "notes": (
                "Why 1st-order HMMs can fail on garden-path sentences: here 'man' is linguistically a VERB "
                "('to crew/operate'), but in natural corpora 'old' is overwhelmingly ADJ and 'man' is 400x more "
                "frequent as NOUN than VERB. Local bigram transitions cannot override that +10 log-prob emission "
                "prior without global clause-level structure. Try correcting it in Tab 4!"
            ),
        },
    ],
    "ner": [
        {
            "title": "Person, Organization & Location Entities (Washington Post)",
            "text": "The Washington Post reported that Satya Nadella spoke in Washington .",
            "notes": (
                "Disambiguates 'Washington' in 'The Washington Post' (B-ORG, I-ORG) vs. 'in Washington' (B-LOC), "
                "while identifying unseen person name 'Satya Nadella' (B-PER, I-PER) via OOV capitalization cues."
            ),
        },
        {
            "title": "Common Noun vs. Proper Location & Person (apple / New York)",
            "text": "Barack Obama visited London and ate an apple in New York yesterday .",
            "notes": (
                "Case-sensitive NER distinguishes lowercase common noun 'apple' (O) from capitalized entity spans "
                "'Barack Obama' (B-PER, I-PER), 'London' (B-LOC), and 'New York' (B-LOC, I-LOC)."
            ),
        },
    ],
}


def tokenize(text: str) -> List[str]:
    """Tokenize user input into words, contractions, possessives, and punctuation cleanly."""
    if not text or not text.strip():
        return []
    # Keep negative contractions like doesn't together (matching Brown),
    # split possessive 's cleanly (matching Treebank), and separate punctuation.
    pattern = r"\w+n't\b|\w+(?='s\b)|'s\b|\w+(?:'\w+)?|[^\w\s]"
    tokens = re.findall(pattern, text)
    return tokens


def get_morphological_emission_logprobs(
    token: str,
    states: List[str],
    task: str = "pos",
    vocab_size: int = 10000,
    token_pos: int = 1,
    metadata: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """Computes a scaled emission distribution for unknown words using morphological cues.

    Prevents uniform flat noise on OOV words by utilizing capitalization,
    sentence position, digits, and productive grammatical suffixes, scaled
    to match the 1/M empirical emission matrix scale.
    """
    N = len(states)
    state_to_idx = {s: i for i, s in enumerate(states)}

    is_title = token[0].isupper() if token else False
    is_all_caps = token.isupper() if len(token) > 1 else False
    is_numeric = any(c.isdigit() for c in token)
    is_punct = all(not c.isalnum() for c in token)
    lower = token.lower()

    if task == "pos":
        probs = np.full(N, 0.02, dtype=np.float64)
        if is_punct:
            if "." in state_to_idx:
                probs[state_to_idx["."]] += 20.0
        elif is_numeric:
            if "NUM" in state_to_idx:
                probs[state_to_idx["NUM"]] += 20.0
        elif lower == "'s":
            if "PRT" in state_to_idx:
                probs[state_to_idx["PRT"]] += 20.0
        elif lower.endswith("n't"):
            if "ADV" in state_to_idx:
                probs[state_to_idx["ADV"]] += 10.0
            if "VERB" in state_to_idx:
                probs[state_to_idx["VERB"]] += 10.0
        else:
            if is_title or is_all_caps:
                if "NOUN" in state_to_idx:
                    probs[state_to_idx["NOUN"]] += 6.0
            if lower.endswith(("ing", "ed", "ize", "ise", "ate", "ify")):
                if "VERB" in state_to_idx:
                    probs[state_to_idx["VERB"]] += 7.0
            if lower.endswith("ly"):
                if "ADV" in state_to_idx:
                    probs[state_to_idx["ADV"]] += 8.0
            if lower.endswith(("able", "ible", "al", "ful", "ic", "ive", "less", "ous", "est")):
                if "ADJ" in state_to_idx:
                    probs[state_to_idx["ADJ"]] += 7.0
            if lower.endswith(("tion", "ment", "ness", "ity", "ism", "er", "or", "ist", "ship", "s")) and not lower.endswith(("ss", "us", "is")):
                if "NOUN" in state_to_idx:
                    probs[state_to_idx["NOUN"]] += 6.0
                if lower.endswith("s") and "VERB" in state_to_idx:
                    probs[state_to_idx["VERB"]] += 3.5

        probs = probs / np.sum(probs)
        return np.log(np.maximum(probs, 1e-12)) - np.log(max(vocab_size, 100))

    elif task == "ner":
        probs = np.full(N, 1e-4, dtype=np.float64)
        meta = metadata or {}
        if is_punct or is_numeric:
            if "O" in state_to_idx:
                probs[state_to_idx["O"]] = 0.999
        elif is_title or is_all_caps:
            key = "hapax_cap_mid" if token_pos > 0 else "hapax_cap_init"
            if key in meta:
                for i, s in enumerate(states):
                    probs[i] = float(meta[key].get(s, 1e-5))
            else:
                if token_pos > 0:
                    for ent, wt in [("B-PER", 0.15), ("I-PER", 0.22), ("B-ORG", 0.15), ("I-ORG", 0.10), ("B-LOC", 0.08), ("I-LOC", 0.05), ("B-MISC", 0.08), ("I-MISC", 0.07)]:
                        if ent in state_to_idx:
                            probs[state_to_idx[ent]] = wt
                    if "O" in state_to_idx:
                        probs[state_to_idx["O"]] = 0.004
                else:
                    for ent, wt in [("B-PER", 0.15), ("B-ORG", 0.15), ("B-LOC", 0.08), ("B-MISC", 0.05)]:
                        if ent in state_to_idx:
                            probs[state_to_idx[ent]] = wt
                    if "O" in state_to_idx:
                        probs[state_to_idx["O"]] = 0.03
        else:
            key = "hapax_low_mid" if token_pos > 0 else "hapax_low_init"
            if key in meta:
                for i, s in enumerate(states):
                    probs[i] = float(meta[key].get(s, 1e-5))
            elif "O" in state_to_idx:
                probs[state_to_idx["O"]] = 0.95

        return np.log(np.maximum(probs, 1e-8)) - np.log(max(vocab_size, 100))

    probs = np.full(N, 1.0 / N, dtype=np.float64)
    return np.log(probs) - np.log(max(vocab_size, 100))


def build_sentence_emissions(
    tokens: List[str],
    vocab: Dict[str, int],
    log_B: np.ndarray,
    states: List[str],
    task: str = "pos",
    metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, List[Optional[int]]]:
    """Builds the (T, N) emission log-probability matrix for a sequence of tokens.

    Known words query the pre-trained empirical emission matrix;
    Unknown words are smoothed with morphological heuristics.
    """
    T = len(tokens)
    N = len(states)
    M = max(len(vocab), 100)
    case_sensitive = bool((metadata or {}).get("case_sensitive", False))
    emission_matrix = np.zeros((T, N), dtype=np.float64)
    obs_ids: List[Optional[int]] = []

    for t, tok in enumerate(tokens):
        if case_sensitive:
            if tok in vocab:
                w_idx = vocab[tok]
                emission_matrix[t, :] = log_B[:, w_idx]
                obs_ids.append(w_idx)
                continue
            elif tok.islower() and tok.lower() in vocab:
                w_idx = vocab[tok.lower()]
                emission_matrix[t, :] = log_B[:, w_idx]
                obs_ids.append(w_idx)
                continue
        else:
            w_lower = tok.lower()
            if w_lower in vocab:
                w_idx = vocab[w_lower]
                emission_matrix[t, :] = log_B[:, w_idx]
                obs_ids.append(w_idx)
                continue

        # OOV token: use morphological heuristics
        morph_logprobs = get_morphological_emission_logprobs(
            tok,
            states,
            task=task,
            vocab_size=M,
            token_pos=t,
            metadata=metadata,
        )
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
