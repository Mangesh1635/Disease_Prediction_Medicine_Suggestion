# app/streamlit_app.py
import os
import sys
import re
import difflib
import unicodedata
import streamlit as st
import pandas as pd
import numpy as np

# -------------------------------------------------------------------
# Make sure Python can import from the repo root / "src"
# -------------------------------------------------------------------
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(current_dir, os.pardir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.utils import (
    load_model,
    load_medicine_mapping,
    load_inventory,
    INVENTORY_PATH,
)
# -------------------------------------------------------------------
# =========================
# NLP helpers (inline)
# =========================
def _norm_text(s: str) -> str:
    """Normalize text: unicode fold, underscores->spaces, lowercase, collapse whitespace."""
    s = unicodedata.normalize("NFKC", str(s)).replace("\u00a0", " ")
    s = s.replace("_", " ")
    s = re.sub(r"[^a-zA-Z0-9\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

def _make_feature_map(feature_names):
    """
    Map normalized human-readable symptom text -> canonical model feature name.
    Example: "skin rash" -> "skin_rash"
    """
    fmap = {}
    for f in feature_names:
        key = _norm_text(f)  # "skin rash"
        fmap[key] = f        # "skin_rash"
    return fmap

def _tokenize_candidates(text: str, n_max: int = 3):
    """
    Robust whitespace tokenization + n-grams (1..n_max) for matching.
    """
    text = _norm_text(text)
    toks = [t for t in text.split() if t]
    spans = []
    for n in range(1, n_max + 1):
        for i in range(len(toks) - n + 1):
            spans.append(" ".join(toks[i:i+n]))
    return spans

def parse_free_text_to_features(text: str, feature_names, fuzzy_cutoff: float = 0.86):
    """
    Convert user-typed symptoms into model feature names.
    Returns (matched_features, unmatched_terms, fuzzy_pairs)
      fuzzy_pairs: list of (typed_phrase, matched_feature)
    """
    if not text or not text.strip():
        return [], [], []

    display_map = _make_feature_map(feature_names)
    candidates = _tokenize_candidates(text, n_max=3)
    if not candidates:
        return [], [], []

    matched = []
    unmatched = []

    # exact matches first
    for c in candidates:
        if c in display_map:
            matched.append(display_map[c])
        else:
            unmatched.append(c)

    # fuzzy match the still-unmatched (difflib)
    fuzzy_pairs = []
    if unmatched:
        keys = list(display_map.keys())
        for cand in unmatched:
            close = difflib.get_close_matches(cand, keys, n=1, cutoff=fuzzy_cutoff)
            if close:
                canonical = display_map[close[0]]
                matched.append(canonical)
                fuzzy_pairs.append((cand, canonical))

    # de-duplicate preserving order
    seen = set()
    dedup = []
    for m in matched:
        if m not in seen:
            seen.add(m)
            dedup.append(m)

    # compute terms truly unmatched (not exact, not fuzzied)
    fuzz_src = {a for a, _ in fuzzy_pairs}
    truly_unmatched = [c for c in candidates if (c not in display_map and c not in fuzz_src)]

    return dedup, truly_unmatched, fuzzy_pairs

def build_binary_vector(selected_features, all_features):
    """Binary vector aligned to model feature order."""
    idx_map = {f: i for i, f in enumerate(all_features)}
    x = [0] * len(all_features)
    for f in selected_features:
        j = idx_map.get(f)
        if j is not None:
            x[j] = 1
    return x

# =========================
# Disease mapping: normalized + fuzzy finder
# =========================
def _norm_disease(s: str) -> str:
    return _norm_text(s)

def find_medicine_row(df: pd.DataFrame, disease_text: str):
    """
    Return (row_df, matched_name_or_None).
    Tries exact normalized match, then fuzzy on normalized names.
    """
    dnorm = _norm_disease(disease_text)

    # Ensure a normalized column exists (loaded via utils patch or do on the fly)
    if "Disease_norm" not in df.columns:
        df = df.copy()
        df["Disease_norm"] = df["Disease"].astype(str).map(_norm_disease)

    exact = df[df["Disease_norm"] == dnorm]
    if not exact.empty:
        return exact, None  # exact match

    names = df["Disease"].astype(str).tolist()
    names_norm = df["Disease_norm"].astype(str).tolist()
    close = difflib.get_close_matches(dnorm, names_norm, n=1, cutoff=0.86)
    if close:
        idx = names_norm.index(close[0])
        return df.iloc[[idx]], names[idx]
    return df.iloc[0:0], None  # empty row, no match

# =========================
# Load artifacts
# =========================
try:
    model, FEATURES = load_model()
except Exception as e:
    st.error(f"Error loading model: {e}")
    st.stop()

disease_med_df = load_medicine_mapping()  # now includes Disease_norm
# inventory is loaded lazily where needed

# =========================
# UI
# =========================
st.title("AI-Driven Hospital Digital Twin — Disease Prediction & Inventory Check")
st.markdown("Predict disease from symptoms → recommend medicines → check inventory (digital twin).")

# 1) Input mode
st.sidebar.header("Input Options")
input_mode = st.sidebar.radio(
    "Symptom Input Mode",
    ["Multi-select (structured)", "Free-text (natural language)"]
)

selected_features = []
input_vector = [0] * len(FEATURES)

if input_mode == "Multi-select (structured)":
    # Keep native feature names for zero mismatch with the model
    selected_features = st.multiselect("Select symptoms you observe", FEATURES, default=[])
    input_vector = build_binary_vector(selected_features, FEATURES)

else:
    st.subheader("Type your symptoms")
    text = st.text_area(
        "Describe your symptoms (e.g., 'fever, headache and sore throat')",
        height=120,
        placeholder="fever, headache, skin rash, nausea ..."
    )

    matched, unmatched, fuzzy_pairs = parse_free_text_to_features(text, FEATURES, fuzzy_cutoff=0.86)

    # Feedback to user
    if text.strip():
        if matched:
            st.success("Matched: " + ", ".join(m.replace("_", " ") for m in matched))
        if fuzzy_pairs:
            st.info(
                "Fuzzy matches: " +
                ", ".join(f"“{a}” → “{b.replace('_',' ')}”" for a, b in fuzzy_pairs)
            )
        if unmatched:
            short_unmatched = ", ".join(unmatched[:8]) + (" ..." if len(unmatched) > 8 else "")
            st.warning("Not recognized: " + short_unmatched)

    selected_features = matched
    input_vector = build_binary_vector(selected_features, FEATURES)

# 2) Predict
if st.button("Predict Disease"):
    if not any(input_vector):
        st.error("Please select or type at least one valid symptom.")
    else:
        x = np.array(input_vector).reshape(1, -1)
        st.subheader("Predicted disease(s):")

        if hasattr(model, "predict_proba"):
            try:
                # Get probability distribution
                p = model.predict_proba(x)[0]
                classes = list(model.classes_)
                # Combine classes with probabilities
                results = sorted(zip(classes, p), key=lambda z: z[1], reverse=True)
                top3 = results[:3]

                # Main prediction (top-1)
                main_pred, main_conf = top3[0]
                st.success(f"🩺 {main_pred}  (confidence: {main_conf:.1%})")

                # Show top 3
                st.write("### 🔍 Top 3 probable diseases:")
                for i, (disease, conf) in enumerate(top3, start=1):
                    bar = "█" * int(conf * 40)  # small text bar
                    st.write(f"{i}. {disease} — **{conf:.1%}**")

                # You can use the top disease for medicine/inventory lookup
                pred = main_pred
                proba = main_conf

            except Exception as e:
                st.warning(f"Unable to compute probabilities: {e}")
                pred = model.predict(x)[0]
                proba = None
        else:
            # Fallback if model doesn’t support predict_proba
            pred = model.predict(x)[0]
            proba = None
            st.success(f"🩺 {pred}")


        # 3) Medicines for disease (normalized + fuzzy)
        row, fuzzy_name = find_medicine_row(disease_med_df, pred)
        if row.empty:
            st.warning("No medicine mapping found for this disease in disease_medicine_dataset_india.csv")
        else:
            if fuzzy_name:
                st.info(f"Using closest match in mapping: “{fuzzy_name}”.")
            meds_field = row["Common_Medicines"].values[0]
            # Handle both comma and pipe separated lists
            sep = '|' if '|' in str(meds_field) else ','
            med_list = [m.strip() for m in str(meds_field).split(sep) if str(m).strip()]

            st.subheader("Recommended medicines:")
            for m in med_list:
                st.write(f"• {m}")

            # 4) Inventory check
            st.subheader("Inventory availability (Digital Twin)")
            inv = load_inventory()
            merged = []
            for med in med_list:
                r = inv[inv['medicine_name'].str.lower() == med.lower()]
                if not r.empty:
                    stock = int(r['stock_remaining'].values[0])
                    reorder = int(r['reorder_level'].values[0])
                    if stock <= 0:
                        status = ("Out of stock", "danger")
                    elif stock <= reorder:
                        status = (f"Low ({stock} units)", "warning")
                    else:
                        status = (f"Available ({stock} units)", "success")
                else:
                    status = ("Not found in inventory", "info")
                merged.append((med, status[0], status[1]))

            # Display status with colors
            for med, txt, tag in merged:
                if tag == "danger":
                    st.error(f"{med} — {txt}")
                elif tag == "warning":
                    st.warning(f"{med} — {txt}")
                elif tag == "success":
                    st.success(f"{med} — {txt}")
                else:
                    st.info(f"{med} — {txt}")

            # Summary / action
            low = [m for m, t, _ in merged if ("Low" in t or "Out" in t or "Not found" in t)]
            if low:
                st.markdown("### ⚠️ Action recommended")
                st.write("The following medicines need attention (low or unavailable):")
                for m in low:
                    st.write(f"- {m}")

# =========================
# Sidebar: Inventory tools
# =========================
st.sidebar.header("Inventory Management")

if st.sidebar.button("Show full inventory"):
    inv_all = load_inventory()
    st.subheader("Full Inventory")
    st.dataframe(inv_all)

if st.sidebar.button("Simulate consumption: use 1 unit for each medicine"):
    inv_all = load_inventory().copy()
    inv_all['stock_remaining'] = inv_all['stock_remaining'].apply(lambda x: max(0, int(x) - 1))
    inv_all.to_csv(INVENTORY_PATH, index=False)
    st.success("Simulated consumption: decremented each medicine by 1 unit. Refresh to see updated inventory.")

st.write("----")
st.caption("Model trained on provided Training/Testing CSVs. Inventory is synthetic; update data/inventory.csv to reflect a real hospital.")
