# src/nlp_matcher.py
import re
import os
from typing import List, Tuple, Dict

# NLTK for tokenization, stopwords, and lemmatization
import nltk
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer

# Fallback to difflib if RapidFuzz is not installed
try:
    from rapidfuzz import process as rf_process
    USE_RAPIDFUZZ = True
except Exception:
    import difflib
    USE_RAPIDFUZZ = False

# --- safe downloads if missing (no-ops if already present) ---
def _ensure_nltk():
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
    try:
        nltk.data.find('corpora/stopwords')
    except LookupError:
        nltk.download('stopwords', quiet=True)
    try:
        nltk.data.find('corpora/wordnet')
    except LookupError:
        nltk.download('wordnet', quiet=True)

_ensure_nltk()

STOP = set(stopwords.words('english'))
LEM  = WordNetLemmatizer()

def normalize_text(s: str) -> str:
    s = s.replace("_", " ")
    s = re.sub(r"[^a-zA-Z0-9\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def normalize_feature_name(s: str) -> str:
    # model features are like "skin_rash" -> "skin rash"
    return normalize_text(s)

def tokenize_and_ngrams(text: str, n_max: int = 3) -> List[str]:
    # very robust: whitespace split + lemmatize + drop stopwords
    text = normalize_text(text)
    toks = [LEM.lemmatize(t) for t in text.split() if t not in STOP]
    if not toks:
        return []
    spans = []
    for n in range(1, n_max + 1):
        for i in range(len(toks) - n + 1):
            spans.append(" ".join(toks[i:i+n]))
    return spans

def build_vocabulary(feature_names: List[str],
                     synonyms_map: Dict[str, List[str]] = None) -> Dict[str, str]:
    """
    Returns a dict: normalized_phrase -> canonical_feature_name
    Includes:
      - the feature itself ("skin rash")
      - its underscore form ("skin_rash")
      - any synonyms provided
    """
    vocab = {}
    for f in feature_names:
        canon = f  # keep the exact feature for the model
        key1 = normalize_feature_name(f)         # "skin rash"
        key2 = normalize_text(f)                 # same as key1
        vocab[key1] = canon
        vocab[key2] = canon
        # add synonyms
        if synonyms_map and f in synonyms_map:
            for syn in synonyms_map[f]:
                k = normalize_text(syn)
                vocab[k] = canon
    return vocab

def read_synonyms_csv(path: str) -> Dict[str, List[str]]:
    """
    CSV format:
      feature,synonyms
      skin_rash,rash;eruptions;skin eruption
      headache,head ache;head pain;migraine
    """
    if not path or not os.path.exists(path):
        return {}
    import pandas as pd
    df = pd.read_csv(path)
    synmap = {}
    for _, row in df.iterrows():
        feat = str(row.get("feature","")).strip()
        syns = str(row.get("synonyms","")).strip()
        if not feat or not syns:
            continue
        syn_list = [s.strip() for s in re.split(r"[;,]", syns) if s.strip()]
        synmap[feat] = syn_list
    return synmap

def match_symptoms_free_text(
    text: str,
    feature_names: List[str],
    synonyms_csv: str = None,
    fuzzy_cutoff: float = 85.0  # for RapidFuzz 0–100; difflib uses 0–1 internally
) -> Tuple[List[str], List[str], List[Tuple[str, str]]]:
    """
    Returns:
      matched_features:    list of model feature names found
      unmatched_terms:     list of phrases we couldn't map
      fuzzy_pairs:         list of (typed, matched_feature) for fuzzy matches
    """
    if not text or not text.strip():
        return [], [], []

    synonyms_map = read_synonyms_csv(synonyms_csv) if synonyms_csv else {}
    vocab = build_vocabulary(feature_names, synonyms_map)

    candidates = tokenize_and_ngrams(text, n_max=3)
    if not candidates:
        return [], [], []

    matched = []
    unmatched = []
    fuzzy_pairs = []

    # exact first
    for cand in candidates:
        if cand in vocab:
            matched.append(vocab[cand])
        else:
            unmatched.append(cand)

    # fuzzy for the remaining
    if unmatched:
        keys = list(vocab.keys())
        if USE_RAPIDFUZZ:
            # RapidFuzz score 0..100
            for cand in unmatched:
                best = rf_process.extractOne(cand, keys)  # (best_key, score, _)
                if best and best[1] >= fuzzy_cutoff:
                    canonical = vocab[best[0]]
                    matched.append(canonical)
                    fuzzy_pairs.append((cand, canonical))
        else:
            # difflib score 0..1
            import difflib
            for cand in unmatched:
                close = difflib.get_close_matches(cand, keys, n=1, cutoff=0.86)
                if close:
                    canonical = vocab[close[0]]
                    matched.append(canonical)
                    fuzzy_pairs.append((cand, canonical))

    # de-duplicate keep order
    seen, dedup = set(), []
    for m in matched:
        if m not in seen:
            seen.add(m)
            dedup.append(m)

    # compute truly-unmatched (those not fuzzily matched)
    matched_set = set(dedup)
    truly_unmatched = [c for c in candidates if c not in vocab and
                       c not in {fp[0] for fp in fuzzy_pairs}]

    return dedup, truly_unmatched, fuzzy_pairs
