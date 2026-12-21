# False alarms and rankings of error-rate drift detectors under autocorrelated errors

Code and result files for the article by Dzul Firdaus and Emelia Akashah Patah Akhir (draft, December 2026).

[![DOI](https://zenodo.org/badge/github/1504377384.svg)](https://doi.org/10.5281/zenodo.25469745)

Archived on Zenodo: https://doi.org/10.5281/zenodo.25469745 (this DOI always points to the latest version).

## Check the headline numbers
    pip install numpy pandas scipy
    python code/check_headline_numbers.py
This recomputes every number of the abstract and the main values of E1 to E4 and Online Resource 1. Values come from `raw/` where possible. The change test, the positive control, the horizon test and the E3 scores are read from tables in `results/`.

## Contents
- `code/Engine_E1_to_E4.java`: detectors, arms, learners and drift injection. Main class `E`. Runs on one thread unless started with `-Dthreads=N`.
- `code/PositiveControl.java`: E4 positive control. Uses the engine.
- `code/reference_charts.c`: Bernoulli and Markov CUSUM charts (Mousavi and Reynolds 2009).
- `code/run1.sh`, `run2.sh`, `run3.sh`: commands used. `run3.sh` reruns HDDM-W with isolated copies, because the MOA class keeps static state. These are records of the commands. See "Known gaps".
- `code/OperatingCurves.java`: alarms and detections over candidate thresholds in E2, for the comparison at exactly equal false alarm rates.
- `code/block_matched_threshold.py`: Algorithm 1 of the article as a function for any detector, with a small example.
- `code/OvershootDiagnostic.java`, `code/InsectsAlarms.java`: the diagnostic of Arm C and the check of the INSECTS streams.
- `results/Further_changes_protocol.txt`: rules for the further kinds of change, the diagnostic and INSECTS, written before they were run.
- `code/block_permutation_test.py`: the change test of Section 4.6, standalone.
- `results/E1_horizon_test_protocol.txt`: the horizon test as written before the new sequences were generated, with one amendment.
- `code/analysis_cells_in_order.py`: every analysis cell in the order it was run. A record, not a one-click script.
- `code/generate_sequences.py`: writes the simulated sequences of E1 and E2 and the lists that the Java engine reads (`python code/generate_sequences.py OUTPUT_FOLDER`, 37 s on an Apple Silicon Mac, about 600 MB). See "Tested versions and run times" for how its output compares with `code/params.csv`.
- `code/check_threshold_search.py`: checks on the saved E2 operating curves that bisection finds the same threshold as an exhaustive search.
- `code/compare_rerun.py`: compares a rerun of the Java engine with the saved rows in `raw/`.
- `code/figures.py`: figures of the article. Edit the path at the top.
- `raw/`: one row per stream for E1 and E2, and the E2 operating curves. `results/`: tables behind the article.
- `results/E2_equal_rate_tau_by_kappa.csv` and `results/E2_monte_carlo_error.csv`: agreement at exactly equal rates by condition (Fig. 4b) and resampling intervals for the arm summaries of E2. Both were computed from saved results; the check script recomputes them.

## Protocols
Rules written before the runs they describe: `results/Further_changes_protocol.txt` and `results/E1_horizon_test_protocol.txt`.

## To rerun from the start
1. Get the MOA jar from CapyMOA 0.15.1: `pip install --no-deps capymoa==0.15.1`, then copy `capymoa/jar/moa.jar` from the installed package. It is not included here.
2. Save `code/Engine_E1_to_E4.java` as `E.java` and compile it with OpenJDK 21: `javac -cp moa.jar E.java`. On a Mac with Homebrew, Java may be installed but not found. Then run `export PATH="$(brew --prefix openjdk@21)/bin:$PATH"` first.
3. Generate the simulated sequences: `python code/generate_sequences.py seq`. Run the engine from inside `seq`, because the lists use relative paths. The commands are in `code/run1.sh` to `run3.sh`. Create the output folder `o/` first. Example, from the repository folder:
   ```
   (cd seq && grep MK_p0.2_k4 list1.txt > one1.txt && java -Xmx5g -cp ../moa.jar:.. E e1 one1.txt ../e1_rerun.csv)
   python code/compare_rerun.py e1 e1_rerun.csv
   ```
   HDDM-W needs one thread, because its MOA class shares static state between threads. The engine therefore uses one thread by default. The original runs used two threads, and separate copies of the HDDM-W class. `-Dthreads=2` is faster, but then the HDDM-W rows are wrong and change from run to run.
4. Download the public streams listed in Table 3 of the article. They are not included, because several have no clear licence. INSECTS came from two public GitHub copies: `durga256/OnlineLearning_ML` (abrupt balanced, SHA-256 e4819251b250...) and `w4k2/stream-datasets` (abrupt imbalanced, cut at 20 MB, two merged classes).

## Tested versions and run times
Tested on macOS (Apple Silicon) with Python 3.14.6, numpy 2.5.5, pandas 3.1.2 and scipy 1.18.1, in a new virtual environment, by an automated script:
- `code/check_headline_numbers.py` took 24 s. Its output was identical to `EXPECTED_check_output.txt`. That file was made by the same code, so this shows that the script runs the same elsewhere. It does not show that the numbers are right.
- `code/generate_sequences.py` took 37 s. Its parameter table is not exactly equal to `code/params.csv`. In 2 of 78 rows (both long memory, E1, variance ratio 19) one error in 10,000,000 differs, which changes the observed variance ratio by at most 0.00013. Some solved parameters differ by less than 1e-15. Rounding differences between computers are the likely cause, but this was not confirmed.
The main Java runs took about five hours in total on two CPU cores, as stated in the article.

## Known gaps
- `run2.sh` called a Java class `F` in two commands. It was used for a side check of HDDM-W on two streams, which is not reported in the article. The class is not in this repository, so the two commands are now commented out.
- `run3.sh` used a folder `h` with separate copies of HDDM-W, which is also not in this repository. One thread replaces it. All 52 E1 and 26 E2 conditions were rerun this way by the AI assistant on 20 December 2026, for every detector, on macOS (Apple Silicon). All 468,000 E2 rows were identical to `raw/e2_streams.csv.gz`. In E1, 124,798 of 124,800 rows were identical to `raw/e1_sequences.csv.gz`; two rows of `LM_p0.05_k19` differ by one alarm. The published engine also does not have the `-Donly` filter that `run3.sh` uses, so it runs every detector. E3 and E4 were not rerun.
- Only the INSECTS copies have a recorded source here. The download addresses and checksums of the other public streams are not listed, so a later download may differ from the copy used.
- The simulated sequence files were not compared byte for byte with the original run, because the originals were not kept.
- The code was written and run with the AI assistant Claude (Anthropic). The authors have not yet checked it by hand.

## Licence
- Python, C and shell files, and the small input files in `code/`: MIT, see `LICENSE`.
- Java files (`code/*.java`): GPL-3.0, see `LICENSE-GPL-3.0`. They call classes of MOA, which is distributed under GPL-3.0.
- Everything in `results/` and `raw/`: CC BY 4.0, see `LICENSE-DATA`.
