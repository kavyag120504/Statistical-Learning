from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import numpy as np
import sys, os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import CFG
from src.inference import predict, explain_sequence, clean_sequence, MODELS
from src.optimise import active_aa_frequencies, optimise_peptide
from src.masking import build_predictor

from contextlib import asynccontextmanager
from src.embed import _load_model

@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Pre-loading ESM-2 and canonical CNN model into memory...")
    try:
        _load_model()
        build_predictor("mrsa")
        print("ESM-2 and CNN model ready for instant inference!")
    except Exception as e:
        print("Warmup warning:", e)
    yield

app = FastAPI(
    title="BioPep AI API", 
    description="Antimicrobial Peptide Prediction & Optimization",
    lifespan=lifespan
)

# Allow CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class PeptideRequest(BaseModel):
    sequence: str
    dataset: str = "mrsa"
    model: str = "cnn"

@app.get("/api/health")
def health():
    return {"status": "ok", "available_datasets": CFG.DATASETS, "models": MODELS}

@app.get("/api/dataset")
def get_dataset(name: str = "mrsa"):
    import pandas as pd
    path = os.path.join(CFG.DATA_CLEAN, f"{name}.csv")
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Dataset not found")
    df = pd.read_csv(path)
    records = df.to_dict(orient="records")
    summary = {
        "total": len(df),
        "active": int((df["label"] == 1).sum()),
        "inactive": int((df["label"] == 0).sum()),
        "min_len": int(df["length"].min()) if "length" in df else int(df["sequence"].str.len().min()),
        "max_len": int(df["length"].max()) if "length" in df else int(df["sequence"].str.len().max()),
        "avg_len": round(float(df["length"].mean() if "length" in df else df["sequence"].str.len().mean()), 1),
        "train": int((df["split"] == "train").sum()) if "split" in df else 0,
        "test": int((df["split"] == "test").sum()) if "split" in df else 0,
    }
    return {"dataset": name, "summary": summary, "data": records}

@app.post("/api/analyze")
def analyze_peptide(req: PeptideRequest):
    seq, problem = clean_sequence(req.sequence)
    if problem:
        raise HTTPException(status_code=400, detail=problem)

    # 1. Base prediction
    prob = float(predict(req.dataset, req.model, seq)[0])

    # 2. Residue attribution (sliding-window masking)
    imp, p_full = explain_sequence(req.dataset, seq)
    max_imp = max(float(np.abs(imp).max()), 1e-4)

    residues = []
    for i, (char, w) in enumerate(zip(seq, imp)):
        norm = max(0.0, min(1.0, float(w) / max_imp))
        residues.append({
            "position": i + 1,
            "char": char,
            "weight": round(float(w), 3),
            "normalized": round(norm, 3)
        })

    # 3. Live optimization
    predict_fn, info = build_predictor(req.dataset)
    aa_freq = active_aa_frequencies(req.dataset)

    recommendations = []
    for seed in [0, 1, 2, 3, 4]:
        best_mutant, best_p, _ = optimise_peptide(seq, predict_fn, aa_freq, seed=seed, rounds=70)
        diff = best_p - prob
        mut_positions = [i + 1 for i, (a, b) in enumerate(zip(seq, best_mutant)) if a != b]
        if best_mutant != seq:
            recommendations.append({
                "sequence": best_mutant,
                "length": len(best_mutant),
                "probability": round(float(best_p), 4),
                "gain": round(float(diff), 4),
                "change": ", ".join([f"Pos {p} ({seq[p-1]}→{best_mutant[p-1]})" for p in mut_positions])
            })

    # Terminal additions (+K / +R)
    for ext in ["K", "R"]:
        ext_seq = seq + ext
        ext_p = float(predict_fn([ext_seq])[0])
        if ext_p > prob:
            recommendations.append({
                "sequence": ext_seq,
                "length": len(ext_seq),
                "probability": round(float(ext_p), 4),
                "gain": round(float(ext_p - prob), 4),
                "change": f"Added +{ext} at C-terminus"
            })

    # Deduplicate
    unique_recs = {}
    for r in recommendations:
        if r["sequence"] not in unique_recs or r["probability"] > unique_recs[r["sequence"]]["probability"]:
            unique_recs[r["sequence"]] = r

    sorted_recs = sorted(unique_recs.values(), key=lambda x: x["probability"], reverse=True)

    return {
        "sequence": seq,
        "length": len(seq),
        "dataset": req.dataset,
        "model": req.model,
        "probability": round(prob, 4),
        "is_active": bool(prob >= 0.5),
        "residues": residues,
        "recommendations": sorted_recs[:6]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
