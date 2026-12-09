# Reaxys integration in Chemical Checker

The Chemical Checker (CC) encodes small-molecule bioactivity as numerical signatures across 25 spaces. Here we expand it by integrating over 20 million compound–target interactions from the Reaxys database, producing an enriched chemical space — CC+Reaxys — with broader target coverage than the original CC alone. We release the updated type IV (B4) signaturizer, compound–target interaction classifiers for a 15-target panel (3 models per target) and 2,854 target models trained on public Chemical Checker 2026_04 labels.

Associated with: **Rojas, Dalton et al.** 



## Overview

1. **Signaturizer** (`models/signaturizer/cc_reaxys/B4`): local model that generates 128-dimension bioactivity signatures, CC+Reaxys type IV (B4), from SMILES.
2. **Panel models** (`models/panel15/`): 45 classifiers, 15 targets x 3 final models, trained on CC+Reaxys B4 signatures and CC+Reaxys labels.
3. **Public models** (`models/public/`): 2,854 classifiers, one per target (209 species), trained on CC+Reaxys B4 signatures and public CC 2026_04 labels. 882 are flagged high performing.
4. **Metadata** (`metadata/`): `model_metadata.csv` (one row per model, 2,899) and the library predictions of the models on RepoHub and Prestwick (Supplementary Table 8, extended).

## Installation

```bash
conda env create -f environment.yml
conda activate bdf_models
```

Tested with Python 3.10, scikit-learn 1.2.2, xgboost 2.1.3, tensorflow 2.15.1, signaturizer 1.1.16, rdkit 2024.09.3. Loading XGBoost models prints an "older version" warning; predictions are unaffected.

## Usage

### 1. Generate signatures (`signaturize.ipynb`)

```python
from signaturizer import Signaturizer

sign = Signaturizer(model_name="models/signaturizer/cc_reaxys/B4", local=True, verbose=False)
results = sign.predict(smiles, molecule_fmt="SMILES", keys=smiles, drop_invalid=False)
signatures = results.signature[~results.failed]   # (n_compounds, 128)
```

### 2. Predict a compound library (`predict_library.ipynb`)

SMILES -> InChI (RDKit) -> B4 signaturizer -> selected models. CPU only. Set `INPUT`, `SMILES_COL` and `MODE` in the first code cell and run all cells; `example_compounds.csv` has 20 compounds to try.

* `MODE = "panel15"`: all 45 panel models at once.
* `MODE = "public"`: `PUBLIC_SET` = `"high_performing"` (882 models), `"released"` (2,626) or `"all"` (2,854); `SPECIES = "Homo sapiens"` by default (`None` = all species); `UNIPROTS = [...]` restricts targets.

Output in `predictions/`: `<mode>_probabilities.csv` (compounds x models), `<mode>_predicted_active.csv` (probability >= 0.5) and `<mode>_predicted_pairs.csv`.

## Metadata

`metadata/model_metadata.csv`: model id, UniProt, gene, protein name, species, training actives, architecture, training labels, held-out split, held-out actives, held-out AUPRC and F1, and the flags `support_rule_met`, `released_set`, `high_performing`, `default_selection`.

`metadata/Supplementary_Table_8_*.tsv`: predictions (probability >= 0.5) of the models on RepoHub (6,598 compounds) and Prestwick (1,487 compounds), one row per model: `predicted_pairs`, `in_training`, `novel`. `in_training` is the set of known actives of the target in CC+Reaxys type 0 (panel) or the training actives of the model (public); the public tables also have `known_cc2026_not_sampled`. The public tables cover the 882 high-performing models. Probabilities of the public tables were stored as float16, so 12 of 1,764 rows are 1-2 pairs higher than a recomputation with the released models.

## How the models were built

* CC+Reaxys B4 signatures (128-d); negatives 1:100; at most 990 actives per model; 10-configuration grid (kNN, logistic regression, random forest, XGBoost, MLP) selected by inner CV on AUPRC; scaffold-grouped (Bemis-Murcko) held-out folds. A prediction is active at probability >= 0.5.
* **Panel**: 5 disjoint scaffold held-out folds per target; the 3 models of a target come from 3 different folds (`heldout_split`). Selection rule: held-out AUPRC >= 0.90 and F1 >= 0.85, no annotated in-training RepoHub compound missed, most RepoHub-annotated compounds recovered, fewest in-training predictions. For the 5 targets with more than 990 actives (GRIN2B, RIPK1, CD274, C5AR1, LPAR1) each model is the best of 20 random draws of the training actives of its fold. The selection used RepoHub annotations, so recovery of those compounds is optimistic.
* **Public**: public CC 2026_04 labels (real targets with at least 20 actives); one scaffold held-out fold per model, then the selected configuration refit on all data of the target. `support_rule_met`: training >= 10 and held-out >= 3 actives (2,631 models); `released_set`: support rule and scaffold fold (2,626); `high_performing`: released set and held-out AUPRC >= 0.90 (882). Models outside the support rule are included for completeness.

## Panel models

| Target gene | UniProt | Model group | Architectures (3 models) | Training actives | Held-out AUPRC (mean) | Held-out F1 (mean) | Target name |
|---|---|---|---|---:|---:|---:|---|
| BIRC7 | Q96CA5 | only in CC+Reaxys | LogisticRegression | 28-43 | 1.00 | 0.95 | Baculoviral IAP repeat-containing protein 7 |
| NHERF2 | Q15599 | only in CC+Reaxys | LogisticRegression | 83-140 | 1.00 | 0.99 | Na(+)/H(+) exchange regulatory cofactor NHE-RF2 |
| PMAIP1 | Q13794 | only in CC+Reaxys | LogisticRegression / MLPClassifier | 297-310 | 1.00 | 0.99 | Phorbol-12-myristate-13-acetate-induced protein 1 |
| TNFRSF9 | Q07011 | only in CC+Reaxys | LogisticRegression / MLPClassifier | 96-188 | 0.99 | 0.98 | Tumor necrosis factor receptor superfamily member 9 |
| UGT8 | Q16880 | only in CC+Reaxys | LogisticRegression / MLPClassifier | 192-458 | 1.00 | 1.00 | 2-hydroxyacylsphingosine 1-beta-galactosyltransferase |
| C5AR1 | P21730 | great advantage | MLPClassifier | 990 | 0.99 | 0.97 | C5a anaphylatoxin chemotactic receptor 1 |
| CD274 | Q9NZQ7 | great advantage | MLPClassifier | 990 | 0.99 | 0.97 | Programmed cell death 1 ligand 1 |
| GRIN2B | Q13224 | great advantage | XGBClassifier | 990 | 0.93 | 0.91 | Glutamate receptor ionotropic, NMDA 2B |
| LPAR1 | Q92633 | great advantage | LogisticRegression | 990 | 0.99 | 0.93 | Lysophosphatidic acid receptor 1 |
| RIPK1 | Q13546 | great advantage | LogisticRegression | 990 | 0.98 | 0.87 | Receptor-interacting serine/threonine-protein kinase 1 |
| GCKR | Q14397 | no advantage | LogisticRegression | 138-181 | 1.00 | 0.96 | Glucokinase regulatory protein |
| KAT6A | Q92794 | no advantage | LogisticRegression / MLPClassifier | 570-774 | 1.00 | 0.98 | Histone acetyltransferase KAT6A |
| MTAP | Q13126 | no advantage | MLPClassifier / RandomForestClassifier | 335-494 | 0.98 | 0.97 | S-methyl-5'-thioadenosine phosphorylase |
| PCSK5 | Q92824 | no advantage | LogisticRegression / MLPClassifier | 57-62 | 1.00 | 0.97 | Proprotein convertase subtilisin/kexin type 5 |
| TFPI | P10646 | no advantage | LogisticRegression / MLPClassifier | 800-821 | 1.00 | 0.98 | Tissue factor pathway inhibitor |

**Model groups:** *only in CC+Reaxys*: target absent from the original CC; *great advantage*: present in CC, CC+Reaxys signatures give substantially better AUPRC; *no advantage*: present in CC, comparable performance.
