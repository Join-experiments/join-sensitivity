# Join sensitivity experiments

## Check the results

From the extracted directory, run the following command with Python 3.11.

~~~sh
python -B verify.py --group paper
~~~

This uses only the standard library. It checks the 162 calibration settings, the supplier plans, Tables 2 and 3, and the median gains for triangles and squares. It uses the original timing samples.

To run all 27 checks, install the dependencies in a virtual environment. The checks run offline and take several minutes. Leave Python assertions enabled.

~~~sh
python -m pip install -r requirements.txt
python -B verify.py
~~~

Use `--group scores` for the numerical comparisons, `--group path` or `--group cycles` for the solvers, and `--group proofs` for finite tests of the arguments.

## Where to find the data

All paths below are relative to `artifact/`.

| Result | Files |
|---|---|
| Figure 3 and Table 2 | `calibration.csv`, `extra/scale10.csv`, `extra/horizons.py` |
| Table 3 | `extra/pathbench.json`, `paired.py` |
| Three additional networks | `extra/diagnostic.csv` |
| Supplier lists and keys | `capacity.csv`, `keys/certificates.csv`, `extra/scale10.csv` |
| Triangle and square bounds | `cycle_scores.csv`, `triangle_corrections.csv` |
| Cycle timings | `cycle_timings.json`, `shortcut.csv`, `direct.csv` |

The path experiments use 18 workloads at nine discounts. The 18 scale-10 cases and 30 additional network cases are separate. The supplier and keyed comparisons apply different edit rules to the same eight order projections.

## Repeat the experiments

Run these commands from the directory containing `verify.py`. Use a fresh `run` directory to keep new measurements separate. The public data come from [Stanford SNAP](https://snap.stanford.edu/data/) and [MovieLens 100K](https://grouplens.org/datasets/movielens/100k/). Follow the data providers’ terms, including the [MovieLens citation and use conditions](https://files.grouplens.org/datasets/movielens/ml-100k-README.txt).

### Paths

The loader downloads Email-Eu-core, Facebook, GrQc, Gnutella08, HepTh and MovieLens 100K to `data`. The order experiments use DuckDB’s [TPC-H extension](https://duckdb.org/docs/stable/core_extensions/tpch).

~~~sh
mkdir run
python -B artifact/workloads.py data
python -c "import duckdb; duckdb.connect().install_extension('tpch')"
python -B artifact/public_profiles.py --data data --out run/public_profiles.json
python -B artifact/orders.py --out run/orders.json
python -B artifact/calibrate.py --profiles run
python -B artifact/extra/pathbench.py --data data --out run/pathbench.json
~~~

For Table 3 each method runs once to warm up and three times for measurement. Times depend on the machine. Peak working set is recorded on Windows.

For the additional network cases, put the original `Wiki-Vote.txt.gz`, `ca-AstroPh.txt.gz` and `soc-Epinions1.txt.gz` files from SNAP in `data`. Run `python -B artifact/extra/diagnostic.py --data data --out run/diagnostic.csv`.

### Orders and keys

Allow several GiB of free disk space for scale 10. The database filenames must be new.

~~~sh
python -B artifact/keys/regenerate.py --out run/metrics.json
python -B artifact/keys/certify.py --metrics run/metrics.json
python -B artifact/extra/generate.py run/probe.duckdb --sf 0.1 --chunks 2
python -B artifact/extra/scale.py run/probe.duckdb --out run/probe.json
python -B artifact/extra/generate.py run/ten.duckdb --sf 10 --chunks 20
python -B artifact/extra/scale.py run/ten.duckdb --out run/scale10.json
python -B artifact/extra/score_scale.py --folder run
~~~

### Cycles

Use the same `data` directory and TPC-H extension as for the paths.

~~~sh
python -B artifact/cycle_counts.py --data data --reps 5 --out run/cycle_counts.json
python -B artifact/domestic.py --out run/domestic.json --compare run/cycle_counts.json
python -B artifact/cycle_scores.py --data run/cycle_counts.json --timings run/cycle_timings.json --benchmark --reps 9 --out run/cycle_scores.csv
python -B artifact/degree_shortcut.py --data data --folder run --out run/shortcut.csv
python -B artifact/direct.py --data data --folder run --out run/direct.csv
~~~

### Figures

~~~sh
python -m pip install reportlab==4.4.9
python -B artifact/draw.py
python -B artifact/extra/anchors.py
python -B artifact/extra/horizons.py --draw
~~~
