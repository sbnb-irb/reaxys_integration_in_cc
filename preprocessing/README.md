# Preprocessing

This folder turns raw Reaxys Medicinal Chemistry (RMC) data into the compound–target dictionaries used to build the CC+Reaxys B4 space.

1. `1_Rx_raw_data_preprocessing.py` builds `(InChIKey, UniProt ID) -> [pChEMBL, ...]` dictionaries from the raw Reaxys export.
2. `2_CC_B4_preprocess.py` turns those dictionaries into the B4 input for the Chemical Checker pipeline, adding also ChEMBL and BindingDB information.

The raw Reaxys data is proprietary and is not distributed here. This page documents how it was extracted so the pipeline can be reproduced by anyone with access to an RMC database.

## Input data

| Query | Content |
|---|---|
| `Query 1` | Every datapoint with a target and a compound whose assay type (`aftype`) contains a binding-related term |
| `Query 2` | Every datapoint with a target and a compound, regardless of assay type |

### Query 1: Raw data with direct binding information

```sql
select rmc.datapoint.did, rmc.datapoint.assay, rmc.target.tid, rmc.fact.rxid, rmc.datapoint.vtype,
       rmc.target.tuniprot, rmc.target.subspecie, rmc.fact.inchi,
       rmc.datapoint.paureus, rmc.datapoint.value, rmc.datapoint.unit,
       rmc.datapoint.exact, rmc.datapoint.pauorig, rmc.datapoint.mdose, rmc.datapoint.text,
       rmc.assay.aftype
from rmc.datapoint
inner join rmc.target
on rmc.datapoint.target = rmc.target.tid
inner join rmc.fact
on rmc.datapoint.substance = rmc.fact.rxid
inner join rmc.assay
on rmc.datapoint.assay = rmc.assay.aid
where rmc.assay.aftype ilike '%binding%'
or rmc.assay.aftype ilike '%interaction%'
or rmc.assay.aftype ilike '%inhibition%'
or rmc.assay.aftype ilike '%association%'
or rmc.assay.aftype ilike '%affinity%';
```

### Query 2: Raw data with any CPD-target pair annotation (no direct binding info)

```sql
select rmc.datapoint.did, rmc.datapoint.assay, rmc.target.tid, rmc.fact.rxid, rmc.datapoint.vtype,
       rmc.target.tuniprot, rmc.target.subspecie, rmc.fact.inchi,
       rmc.datapoint.paureus, rmc.datapoint.value, rmc.datapoint.unit,
       rmc.datapoint.exact, rmc.datapoint.pauorig, rmc.datapoint.mdose, rmc.datapoint.text,
       rmc.assay.aftype
from rmc.datapoint
inner join rmc.target
on rmc.datapoint.target = rmc.target.tid
inner join rmc.fact
on rmc.datapoint.substance = rmc.fact.rxid
left join rmc.assay
on rmc.datapoint.assay = rmc.assay.aid;
```

### Column meanings

| Column | Source table | Meaning |
|---|---|---|
| `did` | datapoint | Datapoint ID |
| `assay` | datapoint | Assay ID (joins to `rmc.assay.aid`) |
| `tid`, `tuniprot`, `subspecie` | target | Target ID, UniProt ID(s), species |
| `rxid`, `inchi` | fact | Reaxys substance ID, InChIKey |
| `vtype`, `value`, `unit` | datapoint | Measured activity type, value and unit |
| `paureus` | datapoint | Normalised potency, comparable to pChEMBL |
| `exact`, `pauorig`, `mdose`, `text` | datapoint | Qualitative activity, original potency, dose and free-text annotations |
| `aftype` | assay | Assay type |

## How to run these queries in Python and save the outputs as CSV files

```python
def getConnection():
    conn = psql.connect(dbname=dbase, user=user, password=password, host=host)
    return conn

conn = getConnection()
with conn.cursor() as cur:
    cur.execute(query)  # query is a string with the SQL query
    results = cur.fetchall()
    colnames = [desc[0] for desc in cur.description]
conn.close()

df = pd.DataFrame(results, columns=colnames)
df.to_csv(output, index=False)
```

## 1. Reaxys raw data preprocessing

The file `1_Rx_raw_data_preprocessing.py` takes the raw information from queries 1 and 2 and:

* For datapoints from binding assay types: takes direct binding values if present and transforms them to pChEMBL (PAUREUS), or takes qualitative binding annotations and saves the interaction as a high pChEMBL.
* For datapoints from other assay types (indirect binding info): takes all CPD-target annotations and filters out those for which we already have direct binding information. For the rest, considers them directly as binders, and saves the interaction as a high pChEMBL.

## 2. Chemical Checker B4 preprocessing

The file `2_CC_B4_preprocess.py` takes the preprocessed files generated in *step 1* and processes and transforms them into the CC input format. Also parses the information coming from ChEMBL and BindingDB. In brief, it categorizes pChEMBL annotations according to Pharos (0: no binding, 1: weak binding, 2: strong binding) and annotates protein classes additionally to individual proteins.
