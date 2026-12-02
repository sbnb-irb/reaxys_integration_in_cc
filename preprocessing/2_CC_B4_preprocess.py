import pickle
import os
import sys
import argparse
import numpy as np
import networkx as nx
import collections
import h5py
import math
import pickle
import logging
cc_package = # Path to the Chemical Checker package
sys.path.append(cc_package)   # allow package import
os.environ['CC_CONFIG'] = # You need to install the Chemical Checker and point to you config file
from chemicalchecker.util import logged
from chemicalchecker.database import Dataset
from chemicalchecker.util import psql
from chemicalchecker.database import Molrepo
from chemicalchecker.core.preprocess import Preprocess

# Variables
dataset_code = 'B4.001'
chembl_dbname = # Name of the ChEMBL database in your local PostgreSQL server 
graph_file = "graph.gpickle"
features_file = "features.h5"
class_prot_file = "class_prot.pickl"
class_path_file = "class_path.pickl"
class_name_file = "class_name.pickl"
class_prot_cutoff_file = "prot_cutoff.pickl"
entry_point_full = "proteins"
entry_point_class = "classes"
aux_files_path = # Path to auxiliary files, in this case, the BindingDB file

cuts = {
    'kinase': -math.log10(30e-9),
    'gpcr': -math.log10(100e-9),
    'nuclear': -math.log10(100e-9),
    'ionchannel': -math.log10(10e-6),
    'other': -math.log10(1e-6)
}

def parse_chembl(ACTS=None):

    if ACTS is None:
        ACTS = collections.defaultdict(list)

    # Read molrepo file from the CC database and create a dictionary from chemblID to InChIKEY and from InChIKEY to InChI
    chemblid_inchikey = {}
    inchikey_inchi = {}
    molrepos = Molrepo.get_by_molrepo_name('chembl')
    for molrepo in molrepos:
        if not molrepo.inchikey:
            continue
        chemblid_inchikey[molrepo.src_id] = molrepo.inchikey
        inchikey_inchi[molrepo.inchikey] = molrepo.inchi

    # Query ChEMBL
    # We connect to a local ChEMBL database through our CC code and config
    # Keep binding measurements of compounds against single proteins, with potency of at least 10 µM (pChEMBL >= 5)
    R = psql.qstring('''
    SELECT md.chembl_id, cseq.accession, act.pchembl_value

    FROM molecule_dictionary md, activities act, assays ass, component_sequences cseq, target_components t, target_dictionary td

    WHERE

    act.molregno = md.molregno AND
    act.assay_id = ass.assay_id AND
    act.standard_relation = '=' AND
    act.standard_flag = 1 AND
    ass.assay_type = 'B' AND
    ass.tid = t.tid AND
    ass.tid = td.tid AND
    td.target_type = 'SINGLE PROTEIN' AND
    t.component_id = cseq.component_id AND
    cseq.accession IS NOT NULL AND
    act.pchembl_value >= 5''', chembl_dbname)
    
    for r in R:
        chemblid = r[0]
        if chemblid not in chemblid_inchikey:
            continue
        ACTS[(chemblid_inchikey[chemblid], r[1])] += [r[2]] # (InChIKEY, uniprotID) as key, pChEMBL as value

    return ACTS


def parse_bindingdb(ACTS=None, bindingdb_file=None):

    if ACTS is None:
        ACTS = collections.defaultdict(list)

    def pchemblize(act): # from nM to pChEMBL
        try:
            act = act / 1e9
            return -math.log10(act)
        except:
            return None

    def activity(ki, ic50, kd, ec50): 
        # get the minimum of the available activities (max binding) and convert to pChEMBL
        def to_float(s):
            s = s.replace("<", "")
            if s == '' or ">" in s or ">" in s:
                return []
            else:
                return [float(s)]
        acts = []
        acts += to_float(ki)
        acts += to_float(ic50)
        acts += to_float(kd)
        acts += to_float(ec50)
        if acts:
            pchembl = pchemblize(np.min(acts))
            if pchembl is None or pchembl < 5:
                return None
            return pchembl
        return None

    # Read molrepo file from the CC database and create a dictionary from chemblID to InChIKEY and from InChIKEY to InChI
    bdlig_inchikey = {}
    inchikey_inchi = {}
    molrepos = Molrepo.get_by_molrepo_name("bindingdb")
    for molrepo in molrepos:
        if not molrepo.inchikey:
            continue
        bdlig_inchikey[molrepo.src_id] = molrepo.inchikey
        inchikey_inchi[molrepo.inchikey] = molrepo.inchi

    # Read header of BindingDB
    f = open(bindingdb_file, "r")

    header = f.readline()
    header = header.rstrip("\n").split("\t")
    bdlig_idx = header.index("Ligand InChI Key")
    smiles_idx = header.index("Ligand SMILES")
    ki_idx = header.index("Ki (nM)")
    ic50_idx = header.index("IC50 (nM)")
    kd_idx = header.index("Kd (nM)")
    ec50_idx = header.index("EC50 (nM)")
    uniprot_ac_idx = header.index(
        "UniProt (SwissProt) Primary ID of Target Chain")
    nchains_idx = header.index(
        "Number of Protein Chains in Target (>1 implies a multichain complex)")

    f.close()

    # Now get the activity.

    f = open(bindingdb_file, "r")
    f.readline()
    for l in f:
        # keep only records protein chain info, and with a single protein chain
        l = l.rstrip("\n").split("\t")
        if len(l) < nchains_idx:
            continue
        if l[nchains_idx] == '':
            continue
        nchains = int(l[nchains_idx])
        if nchains != 1:
            continue
        # Keep records with a valid InChIKEY
        bdlig = l[bdlig_idx]
        if bdlig not in bdlig_inchikey:
            continue
        inchikey = bdlig_inchikey[bdlig]
        # Get the activity and convert to pChEMBL
        ki = l[ki_idx]
        ic50 = l[ic50_idx]
        kd = l[kd_idx]
        ec50 = l[ec50_idx]
        act = activity(ki, ic50, kd, ec50)
        # Keep records with a valid uniprotID
        if not act:
            continue
        uniprot_ac = l[uniprot_ac_idx]
        if not uniprot_ac:
            continue
        for p in uniprot_ac.split(","):
            ACTS[(inchikey, p)] += [act] # Save info in the ACTS dictionary, with (InChIKEY, uniprotID) as key and pChEMBL as value
    f.close()

    return ACTS

def create_class_prot(): 
    # Get table from ChEMBL with protein classes and parent classes
    R = psql.qstring(
        "SELECT protein_class_id, parent_id, pref_name FROM protein_classification", chembl_dbname)
    
    # If the classes are equal to any of these, save the class ID
    kinase_idx = [r[0] for r in R if r[2] == 'Kinase']
    gpcr_idx = [r[0] for r in R if r[2] == 'Family A G protein-coupled receptor'
                or r[2] == 'Family B G protein-coupled receptor'
                or r[2] == 'Family C G protein-coupled receptor'
                or r[2] == 'Frizzled family G protein-coupled receptor'
                or r[2] == 'Taste family G protein-coupled receptor']
    nuclear_idx = [r[0] for r in R if r[2] == 'Nuclear receptor']
    ionchannel_idx = [r[0] for r in R if r[2] == 'Ion channel']
    
    # Create a graph to propagate classes (using the parents in the table)
    G = nx.DiGraph()

    for r in R:
        if r[1] is not None:
            G.add_edge(r[1], r[0])  # The tree
    
    # If the parent of the class is in the categories defined, add the class ID to the list of IDs from this category
    kinase_idx = set([x for w in kinase_idx for k, v in nx.dfs_successors(
        G, w).items() for x in v] + kinase_idx)
    gpcr_idx = set([x for w in gpcr_idx for k, v in nx.dfs_successors(
        G, w).items() for x in v] + gpcr_idx)
    nuclear_idx = set([x for w in nuclear_idx for k, v in nx.dfs_successors(
        G, w).items() for x in v] + nuclear_idx)
    ionchannel_idx = set([x for w in ionchannel_idx for k, v in nx.dfs_successors(
        G, w).items() for x in v] + ionchannel_idx)

    # Get table with uniprotID and classID
    R = psql.qstring("SELECT cs.accession, cc.protein_class_id FROM component_sequences cs, component_class cc WHERE cs.component_id = cc.component_id AND cs.accession IS NOT NULL", chembl_dbname)

    class_prot = collections.defaultdict(list)
    
    # class_prot is a dictionary from uniprotIDs to classID (1 uniprot can have several classIDs)
    for r in R:
        class_prot[r[0]] += [r[1]]

    # Assign activity cutoffs according to Pharos 
    # (cuts is a dictionary with the cutoffs for each class, defined at the beginning of this script)

    protein_cutoffs = collections.defaultdict(list)
    
    # For each uniprot, save the minimum cutoff according to the classes it belongs to
    for k, v in class_prot.items():
        for idx in v:
            if idx in ionchannel_idx:
                protein_cutoffs[k] += [cuts['ionchannel']]
            elif idx in nuclear_idx:
                protein_cutoffs[k] += [cuts['nuclear']]
            elif idx in gpcr_idx:
                protein_cutoffs[k] += [cuts['gpcr']]
            elif idx in kinase_idx:
                protein_cutoffs[k] += [cuts['kinase']]
            else:
                protein_cutoffs[k] += [cuts['other']]

    protein_cutoffs = dict((k, np.min(v))
                           for k, v in protein_cutoffs.items())

    # get ChEMBL table with classID, parents, and name of the classes
    R = psql.qstring(
        "SELECT protein_class_id, parent_id, pref_name FROM protein_classification", chembl_dbname)
    class_names = {r[0]: r[2] for r in R} # from classID to class name

    G = nx.DiGraph()

    # Propagate the childs to have same class than the parents
    for r in R:
        if r[1] is not None:
            G.add_edge(r[1], r[0])  # The tree

    classes = set([c for k, v in class_prot.items() for c in v]) # all the classIDs that appear in class_prot
    class_path = collections.defaultdict(set) # It will save how to get from the children class to the parent class
    for c in classes:
        path = set()
        for sp in nx.all_simple_paths(G, 0, c):
            path.update(sp)
        class_path[c] = path

    return class_prot, protein_cutoffs, class_path, G, class_names 
    # Output dictionaries:
    # class_prot: UniProt ID -> list of classIDs (one protein can have several classes)
    # protein_cutoffs: UniProt ID -> single cutoff, the minimum over the protein's classes
    # class_path: classID -> set of ALL its ancestor classes up to the root (0), itself included
    # G: directed graph of the ChEMBL protein classification tree (edges parent -> child)
    # class_names: classID -> class name


def process_activity_according_to_pharos(ACTS, class_prot, protein_cutoffs, class_path, G):
    
    # ACTS is a dictionary that contains (InChIKEY, uniprotID, InChI) as keys, and pChEMBL (when it is >=5) as values
    ACTS = dict((k, np.max(v)) for k, v in ACTS.items()) # one combination of protein-CPD can have several pChEMBLs, take the max

    classACTS = collections.defaultdict(list)
    prots = set()

    # For each triplet IK, uniprot, pchembl, if the pchembl is >= than the cutoff, assign 2. If it is a bit lower (up to cut-1), add 1
    # else, do not add anything
    # also, add each inchikey with the class(es) of its target, not only with the target
    for k, v in ACTS.items():
        if protein_cutoffs is not None:
            if k[1] in protein_cutoffs:
                cut = protein_cutoffs[k[1]]
            else:
                cut = cuts['other']
            if v < cut:
                if v < (cut - 1):
                    continue
                V = 1
            else:
                V = 2
        else:
            V = v
        classACTS[k] += [V]
        if k[1] not in class_prot:
            continue
        prots.add(k[1])
        for c in class_prot[k[1]]:
            for p in class_path[c]:
                classACTS[(k[0], "Class:%d" % p)] += [V]

    classACTS = dict((k, np.max(v)) for k, v in classACTS.items())
    # The inchikeys, uniprots with pChembl too low are not kept in the final classACTS dict
    return classACTS, prots


def main(output,ACTS_file,ACTS_file_no_binding=None):    
    # Load input variables        
    output = output
    ACTS_file = ACTS_file # generated in previous step (1_Rx_raw_data_preprocessing.py) ACTS_dict_direct_binding_info.p
    ACTS_file_no_binding = ACTS_file_no_binding # generated in previous step (1_Rx_raw_data_preprocessing.py) ACTS_dict_indirect_binding_info.p
    method ='fit'
    features = None
    models_path = os.path.join(output, 'models')
    h5_output_file = os.path.join(output, 'B4_preprocessed.h5')
    
    CHECK_FOLDER = os.path.isdir(models_path)
    # If folder doesn't exist, then create it.
    if not CHECK_FOLDER:
        os.makedirs(models_path)
        print("created folder : ", models_path)
    else:
        print(models_path, "folder already exists.")
    
    # Load Rx direct binding ACTS file
    with open(ACTS_file,'rb') as f:
        ACTS = pickle.load(f)
    
    # Parse ChEMBL and BindingDB 
    print(" Parsing ChEMBL")

    ACTS = parse_chembl(ACTS) # Parse ChEMBL, starting from the ACTS dict generated in the previous step (1_Rx_raw_data_preprocessing.py)

    print(" Parsing BindingDB")
    
    bindingdb_file = os.path.join(
            aux_files_path, "BindingDB_All.tsv") # Download it from BindingDB

    ACTS = parse_bindingdb(ACTS, bindingdb_file) # Parse BindingDB, starting from the ACTS dict containing Rx binding and ChEMBL info
    
    # # save dict for C3-C5 preprocessing
    # with open(os.path.join(output, 'ACTS_reaxysbinding_chembl_bindingdb.p'),'wb') as f:
    #     pickle.dump(ACTS,f)
    
    if ACTS_file_no_binding: # info coming from datapoints not directly measuring binding but reporting CPD-target pairs
        print(' Adding reaxys data with no binding info')
        # Add info from reaxys with no binding data, only for records that do not have binding info
        with open(ACTS_file_no_binding,'rb') as f:
            ACTS_no_binding = pickle.load(f)

        index_ACTS = set(ACTS.keys())
        index_ACTS_no_binding = set(ACTS_no_binding.keys())
        desired_keys = index_ACTS_no_binding.difference(index_ACTS)
        ACTS_no_binding_subset = {key:ACTS_no_binding[key] for key in desired_keys}
        ACTS.update(ACTS_no_binding_subset)

        del ACTS_no_binding
        del ACTS_no_binding_subset

        # # save dict for C3-C5 preprocessing
        # with open(os.path.join(output, 'ACTS_reaxysfull_chembl_bindingdb.p'),'wb') as f:
        #     pickle.dump(ACTS,f)
            
    
    # Get protein_cutoffs, class_prot, class_path and G
    print(' Getting protein_cutoffs, class_prot and G')
    class_prot, protein_cutoffs, class_path, G, class_names = create_class_prot()

    nx.write_gpickle(G, os.path.join(models_path, graph_file))

    with open(os.path.join(models_path, class_prot_file), 'wb') as fh:
        pickle.dump(class_prot, fh)
    with open(os.path.join(models_path, class_path_file), 'wb') as fh:
        pickle.dump(class_path, fh)
    with open(os.path.join(models_path, class_name_file), 'wb') as fh:
        pickle.dump(class_names, fh)

    # Process according to pharos
    print(' Process activity accroding to pharos')
    ACTS, prots = process_activity_according_to_pharos(
                ACTS, class_prot, protein_cutoffs, class_path, G)

    inchikey_raw = collections.defaultdict(list)
    for k, v in ACTS.items():
        inchikey_raw[k[0]] += [(k[1], v)]
        
    # save in CC format
    Preprocess.save_output(output_file=os.path.join(output, h5_output_file), inchikey_raw=inchikey_raw, method=method, models_path=models_path, discrete=True, features=features)
    
    print(' Done!')

if __name__ == '__main__':
    task_id = sys.argv[1]  # <TASK_ID>
    filename = sys.argv[2]
    # Load parameters
    input_pickle = pickle.load(open(filename, 'rb')) # pickle file containing the input parameters for the task (output and ACTS_files)
    output = input_pickle[task_id][0][0]
    ACTS_file = input_pickle[task_id][0][1] # generated in previous step
    try:
        ACTS_file_no_binding = input_pickle[task_id][0][2]
    except:
        ACTS_file_no_binding = None
    if ACTS_file_no_binding == 'None':
        ACTS_file_no_binding = None
    
    main(output,ACTS_file,ACTS_file_no_binding)
