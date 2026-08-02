# Reaxys integration in Chemical Checker

The Chemical Checker (CC) encodes small-molecule bioactivity as numerical signatures across 25 spaces. Here we expand it by integrating over 20 million compound–target interactions from the Reaxys database, producing an enriched chemical space — CC+Reaxys — with broader target coverage than the original CC alone. We release the updated type IV (B4) signaturizer and 15 compound–target interaction classifiers trained on the new signatures.

Associated with: **Rojas, Dalton et al.** — *Expanding Chemical Checker bioactivity signatures with Reaxys compound–target interaction data*



## Overview

We release two components from this work:

1. **Signaturizer** — a local model that generates bioactivity signatures - CC+Reaxys type IV (B4) - (128-dimensional) from SMILES.
2. **Target prediction models** — 15 compound–target interaction classifiers built on CC+Reaxys B4 signatures.

![Figure 3](assets/fig_03.png)

**Figure 3 | Compound–target interaction prediction models.**
(a) Target-specific models were built for all protein targets in the combined CC+Reaxys dataset with at least five annotated active compounds. Active molecules were paired with 10× or 100× randomly selected inactives to train KNNs, logistic regression, random forest, XGBoost, or MLP classifiers. The best-performing model per target was retrained on the full dataset. CC+Reaxys type IV signatures were used as input features; CC-only models were built for comparison on targets already present in the original CC dataset.
(b) Proportion of targets for which models could be built (≥ 5 actives).
(c) Breakdown by target category: those exclusive to CC+Reaxys vs. those shared with the original CC dataset. Darker shades = AUPRC > 0.95.
(d) ΔAUPRC between models trained on CC vs. CC+Reaxys signatures for shared targets. Negative = better with CC; positive = better with CC+Reaxys.
(e) Head-to-head performance comparison across multiple evaluation metrics.



## Installation

```bash
conda env create -f environment.yml
conda activate bdf_models
```



## Usage

### 1. Generate signatures (`signaturize.ipynb`)

Generates CC+Reaxys B4 signatures (128-dimensional) for a list of SMILES.

```python
from signaturizer import Signaturizer
import numpy as np

smiles = [
    "CC(=O)Oc1ccccc1C(=O)O",   # aspirin
    "c1ccc2ccccc2c1",           # naphthalene
]

sign = Signaturizer(model_name="models/signaturizer/cc_reaxys/B4", local=True, verbose=False)
results = sign.predict(smiles, molecule_fmt="SMILES", keys=smiles, drop_invalid=False)

signatures    = results.signature[~results.failed]   # shape: (n_compounds, 128)
applicability = results.applicability[~results.failed]
```

Open [`signaturize.ipynb`](signaturize.ipynb) for a self-contained walkthrough.



### 2. Predict compound–target interactions (`predict.ipynb`)

Runs all 15 models on a list of SMILES and returns predicted active targets per compound.

```python
import sys
sys.path.append("models")
from RXTargetPredictor.model import RXTargetPredictor

smiles = [
    "CC(=O)Oc1ccccc1C(=O)O",   # aspirin
    "c1ccc2ccccc2c1",           # naphthalene
]

predictor = RXTargetPredictor(
    cc_space="space.reaxys_qualitative.b4",
    descriptor="cc_reaxys_b4",
    smiles=smiles,
    data_dir="models/target_prediction",
    signaturizer_dir="models/signaturizer",
    target_idxs=[2364, 2934, 4939, 5041, 5051, 5086, 5102, 5125, 5200, 5282, 6435, 6443, 6445, 6515, 7130],
    bin_thr=0.5,
)

valid_smiles, mask, y_preds_matrix, hits_df = predictor.predict_all()
print(hits_df.to_string(index=False))
```

Open [`predict.ipynb`](predict.ipynb) for a self-contained walkthrough.



## Models

The 15 released target prediction models, grouped by how the CC+Reaxys dataset compares to the original CC dataset:

| Target gene | Model group | Architecture | Training actives | AUPRC | Target name |
|---|---|---|---:|---:|---|
| UGT8 | only in CC+Reaxys | LogisticRegression | 471 | 1.00 | 2-hydroxyacylsphingosine 1-beta-galactosyltransferase |
| TNFRSF9 | only in CC+Reaxys | LogisticRegression | 209 | 1.00 | Tumor necrosis factor receptor superfamily member 9 |
| PMAIP1 | only in CC+Reaxys | LogisticRegression | 354 | 1.00 | Phorbol-12-myristate-13-acetate-induced protein 1 |
| BIRC7 | only in CC+Reaxys | LogisticRegression | 50 | 0.98 | Baculoviral IAP repeat-containing protein 7 |
| NHERF2 | only in CC+Reaxys | LogisticRegression | 143 | 0.99 | Na(+)/H(+) exchange regulatory cofactor NHE-RF2 |
| GRIN2B | great advantage | XGBClassifier | 6138 | 0.99 | Glutamate receptor ionotropic, NMDA 2B |
| TLR9 | great advantage | XGBClassifier | 10232 | 0.99 | Toll-like receptor 9 |
| NLRP3 | great advantage | XGBClassifier | 4183 | 0.99 | NACHT, LRR and PYD domains-containing protein 3 |
| STING1 | great advantage | XGBClassifier | 4705 | 0.99 | Stimulator of interferon genes protein |
| MRGPRX2 | great advantage | XGBClassifier | 1295 | 0.98 | Mas-related G-protein coupled receptor member X2 |
| MTAP | no advantage | LogisticRegression | 539 | 1.00 | S-methyl-5'-thioadenosine phosphorylase |
| GCKR | no advantage | LogisticRegression | 212 | 1.00 | Glucokinase regulatory protein |
| KAT6A | no advantage | LogisticRegression | 845 | 1.00 | Histone acetyltransferase KAT6A |
| PCSK5 | no advantage | MLPClassifier | 72 | 1.00 | Proprotein convertase subtilisin/kexin type 5 |
| TFPI | no advantage | LogisticRegression | 902 | 1.00 | Tissue factor pathway inhibitor |

**Model groups:**
- **only in CC+Reaxys** — target is absent from the original CC dataset; model trained exclusively on CC+Reaxys signatures.
- **great advantage** — target is present in CC; CC+Reaxys signatures yield substantially better AUPRC.
- **no advantage** — target is present in CC; performance is comparable between CC and CC+Reaxys signatures.
