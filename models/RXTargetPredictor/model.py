# imports
import pandas as pd, numpy as np, joblib, os, logging
from multiprocessing import Pool
from signaturizer import Signaturizer
from tqdm.contrib.concurrent import process_map
import pickle
import sys
from typing import *
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed
import tensorflow as tf
import h5py
import os
from rdkit import Chem
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Disable GPU
import tensorflow as tf

class RXTargetPredictor:
    def __init__(
        self,
        cc_space: str,
        descriptor: str,
        smiles: str,
        data_dir: str = "../../models/target_prediction",
        signaturizer_dir: str = "../../models/signaturizer",
        save_h5: bool = False,
        save_csv: bool = False,
        target_idxs: List = None,
        bin_thr: float = 0.5,
        n_actives_thr: int = 50,
        f1_thr: float = 0.5,
        auprc_thr: float = 0.5,
        signaturize_inchi: bool = False,
    ):
        self.cc_space = cc_space
        self.descriptor = descriptor
        self.smiles = np.array(smiles)
        self.data_dir = data_dir
        self.signaturizer_dir = signaturizer_dir
        self.save_h5 = save_h5
        self.save_csv = save_csv
        self.target_idxs = target_idxs
        self.bin_thr = bin_thr
        self.n_actives_thr = n_actives_thr
        self.f1_thr = f1_thr
        self.auprc_thr = auprc_thr
        self.signaturize_inchi = signaturize_inchi

        print(
            f"Parameters: cc_space: {self.cc_space}, descriptor: {self.descriptor}, nº of compounds: {len(self.smiles)}"
        )

    def perform_pca(self, compound_signatures: np.array) -> np.array:
        """Perform PCA
        Arg:
            - compound_signatures(np.array): compound signatures
        Return:
            - PCA transformed compound signatures
        """
        assert self.descriptor.endswith(
            "global"
        ), "PCA can only be performed on GLOBAL signatures"

        # define path - PCA model is a signaturizer-level artifact, not per-target
        pca_path = os.path.join(
            self.signaturizer_dir,
            "pca.models.descriptor_cc_reaxys_global.joblib",
        )

        # load pca object
        pca_object = joblib.load(pca_path)

        # perform PCA
        pca_compound_signatures = pca_object.transform(compound_signatures)

        return pca_compound_signatures

    def smiles_to_inchi(self, smiles_list):
        """Convert a list of SMILES strings into InChI strings using RDKit.

        Args:
            smiles_list (list of str): A list of SMILES strings.

        Returns:
            list of str: Corresponding InChI strings.
                        If a SMILES fails to parse, the output will be None (or an error message).
        """
        inchi_list = []
        failed = []
        for idx, smi in enumerate(smiles_list):
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                # Could not parse SMILES
                inchi_list.append(None)
                failed.append(True)
            else:
                try:
                    inchi = Chem.MolToInchi(
                        mol
                    )  # Requires RDKit built with InChI support
                    inchi_list.append(inchi)
                    failed.append(False)
                except Exception as e:
                    # If InChI conversion fails for some reason
                    inchi_list.append(None)
                    failed.append(True)

        return np.array(inchi_list), np.array(failed)

    def signaturize_smiles(self) -> Tuple[np.array, np.array, np.array]:
        """Signaturize SMILES"""

        # load Signaturizer models
        split_descriptor = self.descriptor.split("_")

        # get specific cc_version and signature_space
        cc_version = "_".join(split_descriptor[:-1])
        signature_space = split_descriptor[-1].upper()

        signaturizer_models = {
            "cc_2021_b4": os.path.join(
                self.signaturizer_dir,
                cc_version,
                signature_space,
            ),
            "cc_reaxys_b4": os.path.join(
                self.signaturizer_dir,
                cc_version,
                signature_space,
            ),
            "cc_reaxys_global": [
                os.path.join(self.signaturizer_dir, cc_version, a + i)
                for a in "ABCDE"
                for i in "12345"
            ],
        }

        # signaturize SMILES
        print(
            f"Signaturizing Compounds . . .\n models used {signaturizer_models.get(self.descriptor)}"
        )
        sign = Signaturizer(
            model_name=signaturizer_models[self.descriptor], local=True, verbose=False
        )
        if self.signaturize_inchi:

            print(self.smiles)
            inchis, failed_inchis = self.smiles_to_inchi(self.smiles)
            passed_smiles = self.smiles[~failed_inchis]

            results = sign.predict(
                inchis, molecule_fmt="INCHI", keys=self.smiles, drop_invalid=False
            )
            non_failed_smiles = passed_smiles[~results.failed]
        else:
            results = sign.predict(
                self.smiles, molecule_fmt="SMILES", keys=self.smiles, drop_invalid=False
            )
            # filter out failed compounds
            non_failed_smiles = self.smiles[~results.failed]

        # filter out failed results from signaturizer
        compound_signatures = results.signature[~results.failed]
        compound_applicability = results.applicability[~results.failed]
        print(f"Signature Shape:  {compound_signatures.shape}")

        if self.descriptor.endswith("global"):

            # Compute global signature applicability
            compound_applicability = np.mean(compound_applicability, axis=1)

            # Perform PCA on GLOBAL signatures
            compound_signatures = self.perform_pca(compound_signatures)

            print(f"Signature Shape after PCA reduced to:  {compound_signatures.shape}")

        return (
            compound_signatures,
            compound_applicability,
            non_failed_smiles,
            ~results.failed,
        )

    def get_endpoints(self) -> Tuple[List, List]:
        """Get Endpoints
        Args:
            - cc_space(str): chemical space
        Return:
            - target_idxs(List): target indexes
            - target_names(List): target names
            - target_n_actives(List): number of actives

        """
        # define endpoint information path
        target_data_path = os.path.join(self.data_dir, "target_data.csv")

        # load endpoints
        df_target = pd.read_csv(target_data_path)

        # filter-out endpoints w/ not sufficient data
        df_target_filtered = df_target.dropna(
            subset=["target_n_actives"], inplace=False
        )

        if not self.target_idxs:
            self.target_idxs = df_target_filtered["target_idx"].to_list()

        df_target_filtered = df_target_filtered[
            df_target_filtered["target_idx"].isin(self.target_idxs)
        ]

        idx_2_name = dict(
            zip(
                df_target_filtered["target_idx"],
                df_target_filtered["target_endpoint"],
            )
        )
        idx_2_n_actives = dict(
            zip(
                df_target_filtered["target_idx"],
                df_target_filtered["target_n_actives"],
            )
        )

        idx_2_id = dict(
            zip(
                df_target_filtered["target_idx"],
                df_target_filtered["target_id"],
            )
        )

        target_names = [idx_2_name.get(idx) for idx in self.target_idxs]
        target_n_actives = [idx_2_n_actives.get(idx) for idx in self.target_idxs]
        target_ids = [idx_2_id.get(idx) for idx in self.target_idxs]
        return (
            self.target_idxs,
            target_names,
            target_n_actives,
            target_ids,
        )

    def filter_endpoints(
        self,
        target_idxs: List,
        target_names: List,
        target_n_actives: List,
        n_actives_thr: str,
    ) -> Tuple[List, List, List]:
        """Filter Endpoints
        Args:
            - target_idxs(List): target indexes
            - target_names(List): target names
            - target_n_actives(List): number of actives
            - n_actives_thr(int): nº of actives threshold
        Return:
            - target_idxs_filtered(List): target indexes
            - target_names_filtered(List): target names
            - target_n_actives_filtered(List): number of actives
        """
        # filter based on nº of actives
        target_idxs_filtered = []
        target_names_filtered = []
        target_n_actives_filtered = []

        for target_idx, target_name, target_n_active in zip(
            target_idxs, target_names, target_n_actives
        ):
            if target_n_active >= n_actives_thr:
                target_idxs_filtered.append(target_idx)
                target_names_filtered.append(target_name)
                target_n_actives_filtered.append(target_n_active)

        return target_idxs_filtered, target_names_filtered, target_n_actives_filtered

    def get_model_performance(self, target_idxs) -> Tuple[List, List, List]:
        """Get Model Performance
        Args:
            - target_idxs(List): target indexes
        Return:
            - f1_scores(List): F1 scores
            - auprc_scores(List): AUPRC scores
        """
        # define model performance path
        model_performance_path = os.path.join(
            self.data_dir, "model_performance.csv"
        )

        # load model performance
        df_model_performance = pd.read_csv(model_performance_path)

        # query performance for descriptor of interest
        QUERY = f"descriptor == '{self.descriptor}'"
        df_query = df_model_performance.query(QUERY)

        #! ADD STD AS WELL AS MEAN ! ! !
        # get model performances
        df_target_idxs = df_query["target_idx"].to_list()
        df_f1_scores = df_query["F1"].to_list()
        df_auprc_scores = df_query["AUPRC"].to_list()

        # map idxs to metric
        idx_2_f1 = {idx: f1 for idx, f1 in zip(df_target_idxs, df_f1_scores)}
        idx_2_auprc = {
            idx: auprc for idx, auprc in zip(df_target_idxs, df_auprc_scores)
        }

        f1_scores = list()
        auprc_scores = list()
        for target_idx in target_idxs:
            f1_scores.append(idx_2_f1.get(target_idx))
            auprc_scores.append(idx_2_auprc.get(target_idx))

        return np.array(f1_scores), np.array(auprc_scores)

    def filter_models(
        self,
        target_idxs: List,
        f1_scores: List,
        auprc_scores: List,
        f1_thr: float,
        auprc_thr: float,
    ) -> List:
        """Filter Models
        Args:
            - target_idxs(List): target indexes
            - f1_scores(List): F1 scores
            - auprc_scores(List): AUPRC scores
            - f1_thr(float): F1 threshold
            - auprc_thr(float): AUPRC threshold
        Return:
            - target_idxs_filtered(List): target indexes
        """
        target_idxs_filtered = []
        f1_scores_filtered = []
        auprc_scores_filtered = []

        for target_idx, f1_score, auprc_score in zip(
            target_idxs, f1_scores, auprc_scores
        ):
            if (f1_score > f1_thr) and (auprc_score > auprc_thr):
                target_idxs_filtered.append(target_idx)
                f1_scores_filtered.append(f1_score)
                auprc_scores_filtered.append(auprc_score)

        return (
            np.array(target_idxs_filtered),
            np.array(f1_scores_filtered),
            np.array(auprc_scores_filtered),
        )

    def preload_models(self, target_idxs):
        models = {}
        for target_idx in target_idxs:
            model_path = os.path.join(
                self.data_dir,
                f"models.descriptor_{self.descriptor}",
                f"search_{target_idx}.joblib",
            )
            models[target_idx] = joblib.load(model_path)

        return models

    def load_model_and_predict(self, target_idx, models):
        # Retrieve the preloaded model instead of loading from disk
        grid_search = models[target_idx]
        X_features = self.compound_signatures
        y_pred = grid_search.predict_proba(X_features)[
            :, 1
        ]  # [:, 1] extracts the probabilities for the positive class
        return y_pred

    def predict_all(self) -> Tuple[np.array, pd.DataFrame]:
        """Predict All
        Args:

        Return:
            - y_preds_matrix(np.array): prediction matrix
            - data_df_short(pd.DataFrame): dataframe with compound smiles and targets
        """

        #! THINK
        #! SHOULD RESPECT THE ORDER OF THE SIGNATURES - IF IT FAILS IT SHOULD BE NAN ?
        # signaturize smiles
        (
            compound_signatures,
            compound_applicability,
            non_failed_smiles,
            mask_passed_smiles,
        ) = self.signaturize_smiles()

        # report nº of failed compounds
        print(
            f"Number of failed compounds: {len(self.smiles) - len(non_failed_smiles)}"
        )

        # get endpoints
        target_idxs, target_names, target_n_actives, target_ids = self.get_endpoints()
        print(f"Number of endpoints: {len(target_idxs)}")
        target_idxs, target_names, target_n_actives = self.filter_endpoints(
            target_idxs,
            target_names,
            target_n_actives,
            n_actives_thr=self.n_actives_thr,
        )
        print(
            f"Number of endpoints after filtering > {self.n_actives_thr}: {len(target_idxs)}"
        )

        # map idxs to names & nº actives
        idx_2_name = dict(zip(target_idxs, target_names))
        idx_2_n_actives = dict(zip(target_idxs, target_n_actives))

        # get model performance
        f1_scores, auprc_scores = self.get_model_performance(target_idxs)
        target_idxs, f1_scores, auprc_scores = self.filter_models(
            target_idxs,
            f1_scores,
            auprc_scores,
            f1_thr=self.f1_thr,
            auprc_thr=self.auprc_thr,
        )
        print(
            f"Number of endpoints after filtering f1 > {self.f1_thr}: {len(target_idxs)}"
        )

        self.compound_signatures = compound_signatures

        # Preload models
        models = self.preload_models(target_idxs)
        y_preds = list()

        #! RETURN IN CORRECT ORDER
        # Dictionary to hold results
        results = {}

        with ThreadPoolExecutor(max_workers=8) as executor:
            # Submit all tasks to the executor and map futures to their respective indices
            future_to_index = {
                executor.submit(self.load_model_and_predict, idx, models): idx
                for idx in target_idxs
            }

            # Use tqdm to show progress as tasks complete
            for future in tqdm(
                as_completed(future_to_index),
                total=len(future_to_index),
                desc="Predicting",
            ):
                idx = future_to_index[
                    future
                ]  # Get the index associated with the future
                results[idx] = future.result()  # Store result in the dictionary

        # Reorder results based on the indices in target_idxs
        y_preds = [results[idx] for idx in target_idxs]

        # Prediction Matrix
        y_preds_matrix = np.array(y_preds).T.astype(np.float16)
        target_names_filtered = np.array([idx_2_name[idx] for idx in target_idxs])
        target_n_actives_filtered = np.array(
            [idx_2_n_actives[idx] for idx in target_idxs]
        )

        # Save as h5 file
        with h5py.File("y_preds_matrix.h5", "w") as hf:
            hf.create_dataset("y_preds_matrix", data=y_preds_matrix)
            # Convert target names to fixed-length ASCII strings
            target_names_fixed = np.array(
                [name.encode("utf-8") for name in target_names_filtered], dtype="S"
            )
            hf.create_dataset("target_names", data=target_names_fixed)
            hf.create_dataset("target_n_actives", data=target_n_actives_filtered)
            # Convert SMILES strings similarly
            smiles_fixed = np.array(
                [smile.encode("utf-8") for smile in non_failed_smiles], dtype="S"
            )
            hf.create_dataset("smiles", data=smiles_fixed)

            # Convert F1 and AUPRC scores to float16
            hf.create_dataset("f1_scores", data=f1_scores.astype(np.float16))
            hf.create_dataset("auprc_scores", data=auprc_scores.astype(np.float16))

        data_df_short = list()
        for i in range(y_preds_matrix.shape[0]):
            # get which are the active targets for each compound
            mask_hits = (y_preds_matrix[i] > self.bin_thr).astype(bool)
            target_hits = target_names_filtered[mask_hits]
            target_n_actives_hits = target_n_actives_filtered[mask_hits]
            f1_scores_hits = f1_scores[mask_hits]
            auprc_scores_hits = auprc_scores[mask_hits]

            # Hits string
            data_df_short.append(
                {
                    "smiles": non_failed_smiles[i],
                    "n_hits": np.sum(mask_hits),
                    "targets": " ; ".join(target_hits),
                }
            )

        data_df_short = pd.DataFrame(data_df_short)

        # Save as csv file
        if self.save_csv:
            pass

        #! POSSIBLY ADD TSNE PLOTS
        #! TO DO THIS WE WOULD NEED THE COMPOUND SIGNATURES FOR THAT SPACE

        return non_failed_smiles, mask_passed_smiles, y_preds_matrix, data_df_short
