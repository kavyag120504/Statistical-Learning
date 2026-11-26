#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
prepare_mrsa_dataset.py
==================================================================
Builds a REAL, experimentally validated anti-MRSA peptide dataset
from three published, freely available databases:

  1. UniDL4BioPep  — Anti-MRSA benchmark (train.xlsx + test.xlsx)
  2. DRAMP 2.0     — Filter by MRSA / Staphylococcus aureus activity
  3. DBAASP v3     — Filter by MRSA target, label by MIC threshold

ALL sequences are real. No sequence is generated or invented.
Every sequence traces back to a published paper or database entry.

Output (matches the existing repo schema exactly):
  data/clean/mrsa.csv        — final cleaned dataset
  data/raw/mrsa/             — place your downloaded raw files here

Columns (same as ace.csv / acp.csv / etc.):
  dataset    "mrsa"
  sequence   uppercase amino-acid letters (standard 20 only)
  length     len(sequence)
  label      1 = active against MRSA, 0 = inactive
  split      train / val / test

Usage
-----
1. Download raw files (see DOWNLOADS section below) and place them in
   data/raw/mrsa/

2. pip install pandas openpyxl scikit-learn

3. python prepare_mrsa_dataset.py

If a source file is missing the script warns and skips it gracefully.
It never crashes on a missing file.
"""

import os
import sys
import re

import pandas as pd
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------------ #
# DOWNLOADS  (do these by hand before running)
# ------------------------------------------------------------------ #
# UniDL4BioPep  → https://github.com/dzjxzyd/UniDL4BioPep
#   Anti-MRSA/train.xlsx   Anti-MRSA/test.xlsx
#
# DRAMP 2.0     → https://dramp.cpu-bioinfor.org/downloads/
#   DRAMP2.0_all.csv   (unzip the downloaded archive)
#
# DBAASP v3     → https://dbaasp.org/download
#   peptide.csv + mic.csv  (unzip the downloaded archive)
# ------------------------------------------------------------------ #

# ------------------------------------------------------------------ #
# CONFIG  — change anything here; nothing else is hardcoded
# ------------------------------------------------------------------ #
class MRSA_CFG:
    DATASET_NAME     = "mrsa"

    # Paths (relative to this script)
    HERE             = os.path.dirname(os.path.abspath(__file__))
    RAW_DIR          = os.path.join(HERE, "data", "raw",   "mrsa")
    OUT_DIR          = os.path.join(HERE, "data", "clean")

    # UniDL4BioPep raw files (place inside RAW_DIR)
    UNI_TRAIN        = "UniDL4_MRSA_train.xlsx"
    UNI_TEST         = "UniDL4_MRSA_test.xlsx"

    # DRAMP raw file
    DRAMP_CSV        = "DRAMP2.0_all.csv"

    # DBAASP raw files
    DBAASP_PEP       = "dbaasp_peptide.csv"
    DBAASP_MIC       = "dbaasp_mic.csv"

    # Filtering
    MRSA_KEYWORDS    = ["MRSA", "Staphylococcus aureus", "S. aureus",
                        "methicillin-resistant"]
    VALID_AA         = set("ACDEFGHIKLMNPQRSTVWY")
    MIN_LEN          = 5          # shortest peptide to keep
    MAX_LEN          = 50         # longest peptide to keep
    MIC_THRESHOLD    = 32         # µM — DBAASP: MIC ≤ this → label 1

    # Dataset size (downsample if combined exceeds this)
    MAX_TOTAL        = 500        # set to None to keep everything

    # Splits  (val carved from train; test = UniDL4 test, unchanged)
    VAL_FRACTION     = 0.15
    RANDOM_STATE     = 42


# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #
def _keyword_match(text, keywords):
    """Return True if any keyword appears in text (case-insensitive)."""
    if not isinstance(text, str):
        return False
    t = text.lower()
    return any(k.lower() in t for k in keywords)


def _clean(df):
    """
    Apply uniform cleaning to ANY source dataframe that already has
    columns ['sequence', 'label']:
      - uppercase
      - keep only standard 20-AA letters
      - apply length filter
      - drop nulls
    """
    df = df.copy()
    df["sequence"] = df["sequence"].astype(str).str.strip().str.upper()
    # keep only rows whose sequence consists entirely of valid amino acids
    valid_mask = df["sequence"].apply(
        lambda s: bool(s) and all(c in MRSA_CFG.VALID_AA for c in s)
    )
    df = df[valid_mask].copy()
    df["length"] = df["sequence"].str.len()
    df = df[(df["length"] >= MRSA_CFG.MIN_LEN) &
            (df["length"] <= MRSA_CFG.MAX_LEN)].copy()
    df["label"] = df["label"].astype(int)
    return df.reset_index(drop=True)


def _find_col(df, candidates):
    """Return the first column name whose lowercase version is in candidates."""
    for c in df.columns:
        if c.strip().lower() in candidates:
            return c
    return None


# ------------------------------------------------------------------ #
# Source 1 — UniDL4BioPep
# ------------------------------------------------------------------ #
def load_unidl4():
    """
    Load the Anti-MRSA train and test xlsx files from UniDL4BioPep.
    Labels are already binary (1 = active, 0 = inactive).
    The original test split is PRESERVED — it becomes our held-out test set.
    """
    print("\n[Source 1] UniDL4BioPep Anti-MRSA ...")
    train_path = os.path.join(MRSA_CFG.RAW_DIR, MRSA_CFG.UNI_TRAIN)
    test_path  = os.path.join(MRSA_CFG.RAW_DIR, MRSA_CFG.UNI_TEST)

    frames = []
    for path, split_name in [(train_path, "train"), (test_path, "test")]:
        if not os.path.exists(path):
            print("  [skip] file not found: {}".format(path))
            print("         → download from https://github.com/dzjxzyd/UniDL4BioPep")
            continue
        try:
            raw = pd.read_excel(path)
        except Exception as e:
            print("  [skip] could not read {}: {}".format(path, e))
            continue

        raw.columns = [c.strip().lower() for c in raw.columns]
        seq_col   = _find_col(raw, {"sequence", "seq", "peptide"})
        label_col = _find_col(raw, {"label", "labels", "y", "class", "target"})

        if seq_col is None or label_col is None:
            print("  [skip] cannot find sequence/label columns in {}".format(path))
            continue

        part = raw[[seq_col, label_col]].copy()
        part.columns = ["sequence", "label"]
        part["split"]  = split_name
        part["source"] = "UniDL4"
        frames.append(part)
        print("  loaded {} rows (split={})".format(len(part), split_name))

    if not frames:
        return pd.DataFrame(columns=["sequence","label","split","source"])

    df = pd.concat(frames, ignore_index=True)
    df = _clean(df)
    df["split"] = df["split"]           # preserve train/test from original
    print("  → {} rows after cleaning".format(len(df)))
    return df


# ------------------------------------------------------------------ #
# Source 2 — DRAMP
# ------------------------------------------------------------------ #
def load_dramp():
    """
    Load DRAMP 2.0 all-peptides CSV, filter to MRSA entries.
    Every DRAMP entry is a KNOWN ACTIVE antimicrobial peptide → label = 1.
    """
    print("\n[Source 2] DRAMP 2.0 ...")
    path = os.path.join(MRSA_CFG.RAW_DIR, MRSA_CFG.DRAMP_CSV)

    if not os.path.exists(path):
        print("  [skip] file not found: {}".format(path))
        print("         → download from https://dramp.cpu-bioinfor.org/downloads/")
        return pd.DataFrame(columns=["sequence","label","split","source"])

    try:
        raw = pd.read_csv(path, low_memory=False)
    except Exception as e:
        print("  [skip] could not read DRAMP CSV: {}".format(e))
        return pd.DataFrame(columns=["sequence","label","split","source"])

    # Find sequence column
    seq_col = None
    for c in raw.columns:
        if "sequence" in c.lower() or c.lower() in {"seq", "peptide"}:
            seq_col = c
            break
    if seq_col is None:
        print("  [skip] no sequence column found in DRAMP CSV")
        return pd.DataFrame(columns=["sequence","label","split","source"])

    # Find activity/target column
    act_col = None
    for c in raw.columns:
        cl = c.lower()
        if any(k in cl for k in ["activity", "target", "organism", "function"]):
            act_col = c
            break

    if act_col is None:
        print("  [warn] no activity column found — keeping all DRAMP sequences as label=1")
        filtered = raw.copy()
    else:
        mask = raw[act_col].apply(
            lambda x: _keyword_match(str(x), MRSA_CFG.MRSA_KEYWORDS)
        )
        filtered = raw[mask].copy()
        print("  matched {} / {} rows on MRSA keywords".format(len(filtered), len(raw)))

    df = pd.DataFrame({
        "sequence": filtered[seq_col].values,
        "label"   : 1,                     # all DRAMP entries are known actives
        "split"   : "train",               # goes into training pool
        "source"  : "DRAMP",
    })
    df = _clean(df)
    print("  → {} rows after cleaning".format(len(df)))
    return df


# ------------------------------------------------------------------ #
# Source 3 — DBAASP
# ------------------------------------------------------------------ #
def load_dbaasp():
    """
    Load DBAASP peptide + MIC files, merge, filter to MRSA entries.
    Label by MIC threshold: MIC ≤ MRSA_CFG.MIC_THRESHOLD µM → 1, else 0.
    """
    print("\n[Source 3] DBAASP v3 ...")
    pep_path = os.path.join(MRSA_CFG.RAW_DIR, MRSA_CFG.DBAASP_PEP)
    mic_path = os.path.join(MRSA_CFG.RAW_DIR, MRSA_CFG.DBAASP_MIC)

    if not os.path.exists(pep_path) or not os.path.exists(mic_path):
        print("  [skip] one or both DBAASP files not found")
        print("         → download from https://dbaasp.org/download")
        return pd.DataFrame(columns=["sequence","label","split","source"])

    try:
        pep = pd.read_csv(pep_path, low_memory=False)
        mic = pd.read_csv(mic_path, low_memory=False)
    except Exception as e:
        print("  [skip] could not read DBAASP files: {}".format(e))
        return pd.DataFrame(columns=["sequence","label","split","source"])

    # Find ID columns to merge on
    pep_id = _find_col(pep, {"pep_id","id","peptide_id","peptideid"})
    mic_id = _find_col(mic, {"pep_id","id","peptide_id","peptideid"})

    if pep_id is None or mic_id is None:
        print("  [skip] cannot find ID column in DBAASP files")
        return pd.DataFrame(columns=["sequence","label","split","source"])

    merged = pd.merge(pep, mic, left_on=pep_id, right_on=mic_id, how="inner")
    print("  merged {} rows".format(len(merged)))

    # Filter by MRSA target
    target_col = None
    for c in merged.columns:
        cl = c.lower()
        if any(k in cl for k in ["target","organism","strain","bacteria"]):
            target_col = c
            break

    if target_col:
        mask = merged[target_col].apply(
            lambda x: _keyword_match(str(x), MRSA_CFG.MRSA_KEYWORDS)
        )
        merged = merged[mask].copy()
        print("  matched {} rows on MRSA keywords".format(len(merged)))

    # Find MIC column
    mic_col = None
    for c in merged.columns:
        if c.lower() == "mic" or (c.lower().startswith("mic") and "value" in c.lower()):
            mic_col = c
            break
    if mic_col is None:
        for c in merged.columns:
            if "mic" in c.lower():
                mic_col = c
                break

    if mic_col is None:
        print("  [warn] no MIC column found — labelling all DBAASP rows as active")
        merged["label"] = 1
    else:
        merged[mic_col] = pd.to_numeric(merged[mic_col], errors="coerce")
        merged = merged.dropna(subset=[mic_col])
        merged["label"] = (merged[mic_col] <= MRSA_CFG.MIC_THRESHOLD).astype(int)
        n_act = int((merged["label"] == 1).sum())
        n_ina = int((merged["label"] == 0).sum())
        print("  labelled: active={}, inactive={} (MIC threshold={} µM)".format(
            n_act, n_ina, MRSA_CFG.MIC_THRESHOLD))

    # Find sequence column
    seq_col = None
    for c in merged.columns:
        cl = c.lower()
        if "sequence" in cl or cl in {"seq", "peptide"}:
            seq_col = c
            break

    if seq_col is None:
        print("  [skip] no sequence column in merged DBAASP table")
        return pd.DataFrame(columns=["sequence","label","split","source"])

    df = pd.DataFrame({
        "sequence": merged[seq_col].values,
        "label"   : merged["label"].values,
        "split"   : "train",
        "source"  : "DBAASP",
    })
    df = _clean(df)
    print("  → {} rows after cleaning".format(len(df)))
    return df


# ------------------------------------------------------------------ #
# Combine, deduplicate, split
# ------------------------------------------------------------------ #
def build_mrsa_dataset():
    uni   = load_unidl4()
    dramp = load_dramp()
    dbaas = load_dbaasp()

    # ── Separate the UniDL4 test set (kept frozen) ──────────────────
    uni_test  = uni[uni["split"] == "test"].copy()   if len(uni) else pd.DataFrame()
    uni_train = uni[uni["split"] == "train"].copy()  if len(uni) else pd.DataFrame()

    # ── Pool training sources ────────────────────────────────────────
    train_pool = pd.concat([uni_train, dramp, dbaas], ignore_index=True)

    # ── Deduplicate: same sequence → keep label=1 if conflict ───────
    train_pool = train_pool.sort_values(
        ["sequence", "label"], ascending=[True, False]
    ).drop_duplicates(subset="sequence", keep="first").reset_index(drop=True)

    # ── Remove from train any sequence that appears in test ──────────
    if len(uni_test):
        test_seqs = set(uni_test["sequence"].str.upper())
        train_pool = train_pool[
            ~train_pool["sequence"].isin(test_seqs)
        ].reset_index(drop=True)

    # ── Optional downsample ──────────────────────────────────────────
    if MRSA_CFG.MAX_TOTAL and len(train_pool) > MRSA_CFG.MAX_TOTAL:
        # stratify to keep class balance
        n_target = MRSA_CFG.MAX_TOTAL
        pos = train_pool[train_pool["label"] == 1]
        neg = train_pool[train_pool["label"] == 0]
        n_pos = min(len(pos), n_target // 2)
        n_neg = min(len(neg), n_target - n_pos)
        train_pool = pd.concat([
            pos.sample(n_pos, random_state=MRSA_CFG.RANDOM_STATE),
            neg.sample(n_neg, random_state=MRSA_CFG.RANDOM_STATE),
        ], ignore_index=True).sample(frac=1, random_state=MRSA_CFG.RANDOM_STATE
                                     ).reset_index(drop=True)
        print("\n  Downsampled training pool to {} rows".format(len(train_pool)))

    # ── Val split from training pool ─────────────────────────────────
    if len(train_pool) >= 10:
        train_df, val_df = train_test_split(
            train_pool,
            test_size=MRSA_CFG.VAL_FRACTION,
            stratify=train_pool["label"],
            random_state=MRSA_CFG.RANDOM_STATE,
        )
        train_df = train_df.copy()
        val_df   = val_df.copy()
        train_df["split"] = "train"
        val_df["split"]   = "val"
    else:
        train_df = train_pool.copy()
        train_df["split"] = "train"
        val_df = pd.DataFrame(columns=train_pool.columns)

    # ── Finalise test set ────────────────────────────────────────────
    if len(uni_test):
        uni_test = uni_test.copy()
        uni_test["split"] = "test"
    else:
        uni_test = pd.DataFrame(columns=train_df.columns)

    # ── Combine all splits ───────────────────────────────────────────
    final = pd.concat([train_df, val_df, uni_test], ignore_index=True)
    final["dataset"] = MRSA_CFG.DATASET_NAME
    final["length"]  = final["sequence"].str.len()
    final = final[["dataset", "sequence", "length", "label", "split", "source"]]

    return final


# ------------------------------------------------------------------ #
# Save + summary
# ------------------------------------------------------------------ #
def main():
    print("=" * 65)
    print("  Anti-MRSA Peptide Dataset Builder")
    print("  Real sequences only — no generated or fake peptides")
    print("=" * 65)

    os.makedirs(MRSA_CFG.RAW_DIR, exist_ok=True)
    os.makedirs(MRSA_CFG.OUT_DIR, exist_ok=True)

    df = build_mrsa_dataset()

    if len(df) == 0:
        print("\n  [!] No data collected. Place your raw files in:")
        print("      {}".format(MRSA_CFG.RAW_DIR))
        print("  See the DOWNLOADS section at the top of this script.")
        return 1

    # Validation checks
    print("\n" + "=" * 65)
    print("  VALIDATION")
    print("=" * 65)

    # 1. No test sequence in train
    test_seqs  = set(df[df["split"] == "test"]["sequence"])
    train_seqs = set(df[df["split"] == "train"]["sequence"])
    overlap    = test_seqs & train_seqs
    print("  Train-test sequence overlap : {} (must be 0)".format(len(overlap)))

    # 2. Only valid amino acids
    bad = df[~df["sequence"].apply(
        lambda s: all(c in MRSA_CFG.VALID_AA for c in s)
    )]
    print("  Rows with invalid AA letters: {} (must be 0)".format(len(bad)))

    # 3. Length check
    out_of_range = df[
        (df["length"] < MRSA_CFG.MIN_LEN) | (df["length"] > MRSA_CFG.MAX_LEN)
    ]
    print("  Rows outside length [{}, {}]: {} (must be 0)".format(
        MRSA_CFG.MIN_LEN, MRSA_CFG.MAX_LEN, len(out_of_range)))

    # Save
    out_path = os.path.join(MRSA_CFG.OUT_DIR, "{}.csv".format(MRSA_CFG.DATASET_NAME))
    df.to_csv(out_path, index=False)

    # Summary table
    print("\n" + "=" * 65)
    print("  FINAL DATASET SUMMARY")
    print("=" * 65)
    for split in ["train", "val", "test"]:
        part = df[df["split"] == split]
        if len(part) == 0:
            continue
        n_act = int((part["label"] == 1).sum())
        n_ina = int((part["label"] == 0).sum())
        lens  = part["length"]
        print("  {:6s}  rows={:4d}  active={:3d}  inactive={:3d}  "
              "len min/avg/max = {}/{:.1f}/{}".format(
            split.upper(), len(part), n_act, n_ina,
            lens.min(), lens.mean(), lens.max()
        ))

    if "source" in df.columns:
        print("\n  Source breakdown:")
        for src, grp in df.groupby("source"):
            print("    {:12s} {:4d} rows".format(src, len(grp)))

    print("\n  Saved → {}".format(out_path))
    print("  Columns: {}".format(list(df.columns)))
    print("\n  To add mrsa to the main pipeline:")
    print("    In config.py add 'mrsa' to CFG.DATASETS list.")
    print("    Then re-run embed_sequences, train, masking, optimise.")
    print("=" * 65)
    return 0


if __name__ == "__main__":
    sys.exit(main())
