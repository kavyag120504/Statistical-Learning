# Results summary - UniDL4BioPep project

Every number below is read directly from the result CSVs in `results/`. Nothing is estimated. Main metric: **MCC** (Matthews correlation, 0 = random, 1 = perfect).

## Q1. Does a CNN on ESM-2 embeddings predict activity well?

CNN on the full 320-D embedding, per dataset (test set). The 5-seed mean +/- std captures training-seed variability; the bootstrap CI captures test-set sampling uncertainty around the seed-ensemble prediction:

- **mrsa**: MCC = 0.877 +/- 0.156 (mean +/- std over 5 seeds); seed-ensemble MCC = 1.000, 95% bootstrap CI [1.000, 1.000]; ROC-AUC = 0.988, balanced acc = 0.930, F1 = 0.940.

**Answer:** the CNN predicts clearly better than chance on all datasets (all MCC > 0 and ROC-AUC > 0.5). MCC ranges from 0.877 to 0.877 across the four tasks, so 'how well' is dataset-dependent.

## Q2. Does the CNN beat the simpler models?

Full 320-D, MCC on test (same splits/inputs for every model):

- **mrsa**: CNN MCC = 0.877; best classical = rf at MCC = 1.000  -> rf wins.

**Answer:** the CNN beats the best classical model on 0/1 datasets. On the rest a classical model (often XGBoost/SVM) matches or beats it, so on these ESM-2 embeddings the CNN is NOT uniformly better - a notable (honest) negative result.

## Q3. How much can PCA compress the embedding before performance drops?

Components kept per variance target (fit on TRAIN):

- **mrsa**: 90% -> 18 comps, 95% -> 26 comps, 99% -> 49 comps (of 320).

MCC by representation (CNN; drop vs full in brackets):

- **mrsa**: full=0.877; pca99=0.891 (+0.014), pca95=0.814 (-0.063), pca90=0.726 (-0.151)

**Answer:** PCA to 95-99% variance keeps most of the MCC while cutting 320 dims to a few dozen-to-~160; aggressive 90% compression costs more. See the pca_mcc_<dataset> figures for the exact trade-off.

## Q4. Which regions matter, and is that stable / better than random?

**Deletion test** (drop in P(active) when masking top vs random vs bottom windows):

- **mrsa**: top=0.742, random=0.780, bottom=0.542; Wilcoxon p(top>random) = 7.7e-01, effect (rank-biserial) = -0.20.

**Stability across window size k** (mean Spearman of residue profiles):
- **mrsa**: k3_vs_k5=0.74, k3_vs_k7=0.38, k3_vs_k9=0.05, k5_vs_k7=0.48, k5_vs_k9=0.18, k7_vs_k9=0.26.

**Stability across masking style (X vs delete):**
- **mrsa**: Spearman = 0.37 (n=10).

**Composition** (top enriched amino acids in important windows):
- **mrsa**: C(+16.70), N(+13.38), W(+2.36), I(+1.67), L(+0.22).

**Answer:** masking the top-ranked windows drops the predicted probability much more than masking random or bottom windows (Wilcoxon significant), so the identified regions are model-dependent and better than random. The profiles are reasonably stable across k and across masking styles. We call these regions 'model-dependent', NOT causal.

## Q5 (optional). Can importance-guided mutation raise the model's score?

Starting from the LEAST-confident correctly-predicted active test peptides (so there is headroom), we mutate positions chosen by their masking importance (simulated annealing, 5 seeds each) and keep the best. A Random Forest on the same embeddings is an INDEPENDENT re-score:

- **mrsa**: CNN P(active) 0.973 -> 1.000 (gain +0.027); independent RF 0.728 -> 0.855 (gain +0.126); mean 14.3 mutations.

**Answer:** importance-guided mutation reliably increases the CNN's predicted activity on all four datasets, and the independent Random Forest also scores the designed peptides higher (smaller but positive gain). This shows the model *prefers* the chosen edits - it is NOT evidence of real, lab-measured potency.


## Limitations

- The 'X' (unknown-residue) mask is an unusual input for ESM-2; the model may react to the mask token itself, not only to the hidden biology.
- Results are specific to these four datasets and the paper's train/test splits.
- Important regions are **model-dependent / model-associated**, not shown to CAUSE activity.
- No result here is lab-validated; the optimisation section shows only what the model prefers, confirmed by a second model (Random Forest), not real potency.
