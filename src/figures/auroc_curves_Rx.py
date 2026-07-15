import os
import numpy as np
import pickle, logging
import h5py
import random
from sklearn import metrics
from sklearn.metrics import pairwise_distances
import sys
import pandas as pd
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def compute_distances(sig, metric):
    distance_matrix = pairwise_distances(sig, metric=metric, n_jobs=-1)
    logging.info("distances computed")
    distances = distance_matrix[np.triu_indices_from(distance_matrix, k=1)]
    return distances


task_id = sys.argv[1]  # <TASK_ID>
filename = sys.argv[2]  # <FILE>

input_pickle = pickle.load(open(filename, "rb"))
file1 = input_pickle[task_id][0]  # file to compare
pvalues1 = input_pickle[task_id][1]  # pvalues to be considered true neighbor
file2 = input_pickle[task_id][2]  # file to evaluate
output_name = input_pickle[task_id][3]
logging.info("Task %s" % task_id)

# Some input variables
n_samples = 10
n_mols = 10000
PATH_TO_OUTPUT = "YOUR_PATH"
PATH_TO_PVALUES = os.path.join(PATH_TO_OUTPUT, "pvalues")
PATH_TO_AUROCS = os.path.join(PATH_TO_OUTPUT, "aurocs")

# Set random seed
random.seed(0)

logging.info("Load files to compare")
# Get shared molecules between both sign types
with h5py.File(os.path.join(file1)) as h5:
    keys_1 = np.array([i.decode("utf-8") for i in h5["keys"][:]])

with h5py.File(os.path.join(file2)) as h5:
    keys_2 = np.array([i.decode("utf-8") for i in h5["keys"][:]])

# Molecules to use (are in both spaces/signs)
mols_to_use = sorted(set(keys_1).intersection(set(keys_2)))
logging.info("# Molecules overlapping between sets: %d" % len(mols_to_use))

# Load the pvalues
pvalues = pickle.load(open(pvalues1, "rb"))

# Repetition
logging.info("Compute aurocs %d times" % n_samples)

aurocs = []
auprs = []
recalls = []
precisions = []
tprs = []
fprs = []
nmols = []

if len(mols_to_use) <= n_mols:
    n_samples = 1

for samp in tqdm(range(n_samples)):

    # Subsampling
    if len(mols_to_use) > n_mols:
        logging.info("Taking a subsample of %d molecules" % n_mols)
        mols_to_use_SUBSAMPLE = random.sample(sorted(mols_to_use), n_mols)
    else:
        mols_to_use_SUBSAMPLE = mols_to_use

    # Get indices
    logging.info("Get indices")
    ind_1 = np.where(np.isin(keys_1, mols_to_use_SUBSAMPLE))
    ind_2 = np.where(np.isin(keys_2, mols_to_use_SUBSAMPLE))

    # Get signatures
    logging.info("Load signatures")
    with h5py.File(file1) as h5:
        try:
            X_1 = np.array(h5["V"][ind_1])[:10000, :]
        except:
            X_1 = np.array(h5["X"][ind_1])[:10000, :]
    with h5py.File(file2) as h5:
        try:
            X_2 = np.array(h5["V"][ind_2])[:10000, :]
        except:
            X_2 = np.array(h5["X"][ind_2])[:10000, :]

    logging.info("Shape matrix 1: %d x %d" % X_1.shape)
    logging.info("Shape matrix 2: %d x %d" % X_2.shape)
    # Calculate distances
    logging.info("Compute distances")
    # Metric
    values = np.unique(X_1[:10])
    logging.info("Unique values in the first 10 molecules: %s" % str(values[:10]))
    if len(values) == 2:
        metric = "jaccard"
    else:
        metric = "cosine"

    dists_1 = compute_distances(X_1, metric=metric)
    dists_2 = compute_distances(X_2, metric="cosine")

    logging.info("Build y_pred and y_true")
    mask = dists_1 <= np.mean(pvalues["0.01"])
    y_pred_1 = -dists_2[mask]
    y_pred_0 = -dists_2[~mask]
    y_pred = list(y_pred_1) + list(y_pred_0)
    y_t = [1] * len(y_pred_1) + [0] * len(y_pred_0)

    # Calculate AUROC
    logging.info("Get AUROC")
    fpr, tpr, _ = metrics.roc_curve(y_t, y_pred)
    auroc = metrics.roc_auc_score(y_t, y_pred)
    recall, precision, _ = metrics.precision_recall_curve(y_t, y_pred)
    aupr = metrics.average_precision_score(y_t, y_pred)

    logging.info("AUROC: %.2f" % auroc)
    # Save results
    nmols.append(len(mols_to_use_SUBSAMPLE))
    aurocs.append(auroc)
    auprs.append(aupr)
    # precisions.append(precision)
    # recalls.append(recall)
    # tprs.append(tpr)
    # fprs.append(fpr)

logging.info("Save results")
# Save to dictionary
results_dict = {
    "n mols": nmols,
    "AUPR": auprs,
    "AUROC": aurocs,
    # "precision": precisions,
    # "recall": recalls,
    # "tpr": tprs,
    # "fpr": fprs,
}

with open(os.path.join(PATH_TO_AUROCS, output_name + ".p"), "wb") as f:
    pickle.dump(results_dict, f)

logging.info("Done")
