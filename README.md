# Reaxys integration in Chemical Checker

The Chemical Checker (CC) encodes small-molecule bioactivity as numerical signatures across 25 spaces. We integrate over 20 million compound–target interactions from Reaxys® into the binding (B4) space, producing CC+Reaxys, and release the updated type IV signaturizer together with compound–target interaction models: 2,854 for public targets (CC v2026_04) and 45 for 15 CC+Reaxys panel targets (3 models per target).

Associated with: **Rojas, Dalton et al.**

![Figure 3](assets/fig_03.png)

*Compound–target interaction models built on CC+Reaxys type IV signatures: model construction (a), target and model coverage (b, c), per-target ΔAUPRC against CC alone (d), and overall performance (e).*

## What's released

| Path | Content |
|---|---|
| `models/signaturizer/cc_reaxys/B4` | CC+Reaxys type IV (B4) signaturizer: SMILES → 128-d signature |
| `models/panel15/` | 45 models — 15 targets × 3 scaffold folds, CC+Reaxys labels |
| `models/public/` | 2,854 models — one per target, 209 species (1,696 human), public CC 2026_04 labels; 882 high-performing |
| `metadata/` | `model_metadata.csv` (one row per model) and the RepoHub / Prestwick predictions of Supplementary Table 8 |

Panel targets — *only in CC+Reaxys*: BIRC7, NHERF2, PMAIP1, TNFRSF9, UGT8 · *great advantage*: C5AR1, CD274, GRIN2B, LPAR1, RIPK1 · *no advantage*: GCKR, KAT6A, MTAP, PCSK5, TFPI. Groups follow the CC vs CC+Reaxys comparison in the paper.

## Install

```bash
conda env create -f environment.yml
conda activate ccrx_env
```

Loading XGBoost models prints an "older version" warning; predictions are unaffected.

## Use

**Signatures** (`signaturize.ipynb`):

```python
from signaturizer import Signaturizer

sign = Signaturizer(model_name="models/signaturizer/cc_reaxys/B4", local=True, verbose=False)
res  = sign.predict(smiles, molecule_fmt="SMILES", keys=smiles, drop_invalid=False)
signatures = res.signature[~res.failed]   # (n_compounds, 128)
```

**Predictions** (`predict_library.ipynb`): set `INPUT`, `SMILES_COL` and `MODE` in the first code cell and run all cells. CPU only; `example_compounds.csv` has 20 compounds to try.

- `MODE = "panel15"` — all 45 panel models.
- `MODE = "public"` — `PUBLIC_SET` = `"high_performing"` (882), `"released"` (2,626) or `"all"` (2,854); `SPECIES = "Homo sapiens"` by default.

Writes `<mode>_probabilities.csv`, `<mode>_predicted_active.csv` (p ≥ 0.5) and `<mode>_predicted_pairs.csv` to `predictions/`. For one value per panel target, average its three models; in the public set, `default_selection` marks the 482 human high-performing models.

## How the models were built

CC+Reaxys B4 signatures; negatives sampled 1:100 from unannotated pairs; at most 990 actives per model; 10 configurations (kNN, logistic regression, random forest, XGBoost, MLP) selected by inner CV on AUPRC; Bemis–Murcko scaffold-grouped held-out folds. A prediction is active at p ≥ 0.5.

- **Panel** — 5 disjoint scaffold folds per target; the 3 released models come from 3 different folds. Candidates were screened on held-out AUPRC ≥ 0.90, F1 ≥ 0.85 and recovery of RepoHub annotations. For the 5 targets above 990 actives, each model is the best of 20 random draws of its fold's actives.
- **Public** — public CC 2026_04 labels, targets with ≥ 20 actives; one scaffold fold per model, then the selected configuration refit on all data. `support_rule_met`: ≥ 10 training and ≥ 3 held-out actives (2,631); `released_set`: + scaffold fold (2,626); `high_performing`: + held-out AUPRC ≥ 0.90 (882).

Held-out AUPRC across the panel is 0.91–1.00 (F1 0.86–1.00); per-model values are in `metadata/model_metadata.csv`.

## Library annotations (Supplementary Table 8, extended)

Predictions of the released models on two drug libraries, RepoHub (Broad Drug Repurposing Hub, 6,598 compounds) and Prestwick (1,487 compounds), one row per model, in `metadata/`:

| File | Models | Rows |
|---|---|---|
| `Supplementary_Table_8_panel15_models_RepoHub.tsv` | panel (3 per target) | 45 |
| `Supplementary_Table_8_panel15_models_Prestwick.tsv` | panel (3 per target) | 45 |
| `Supplementary_Table_8_public882_RepoHub.tsv` | public, high-performing | 882 |
| `Supplementary_Table_8_public882_Prestwick.tsv` | public, high-performing | 882 |

Each row has the model information (target gene, UniProt, held-out AUPRC and F1, training actives; the panel files also have model group, model number, held-out scaffold fold and architecture) and these counts:

- `predicted_pairs`: library compounds predicted active by the model (p ≥ 0.5).
- `in_training`: predicted compounds that are known actives of the target. Panel: known actives in CC+Reaxys type 0. Public: the training actives of the model.
- `known_cc2026_not_sampled` (public only): predicted compounds known active in CC 2026_04 but not in the model's training sample.
- `novel`: predicted compounds not known as active for the target.

For the public files, `predicted_pairs = in_training + known_cc2026_not_sampled + novel`. The files are the manuscript tables, unchanged. The public probabilities behind them were stored as float16, so 12 of the 1,764 public rows are 1–2 pairs higher than a recomputation with the released models (`predict_library.ipynb`) gives.

## Data availability

Chemical structures from the proprietary Reaxys® database are not redistributed. `preprocessing/` documents the extraction queries and the pipeline that turns raw Reaxys records into the B4 input, so the procedure is reproducible with RMC access. The signaturizer and all models are released here.

Released under the MIT licence — see `LICENSE`.