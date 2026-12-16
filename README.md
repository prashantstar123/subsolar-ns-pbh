# Neutron stars or primordial black holes? What the strain data of a sub-solar candidate can decide

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25244638.svg)](https://doi.org/10.5281/zenodo.25244638)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**Prashant Thakur**, Department of Physics, Yonsei University, Seoul 03722, South Korea

Code, configuration files, equation-of-state table and result files of the paper

> P. Thakur, *Neutron stars or primordial black holes? What the strain data of a sub-solar candidate can decide* (2026), submitted to arXiv.

[Zenodo archive](https://doi.org/10.5281/zenodo.25244638) | [How to cite](#how-to-cite)

## Abstract

A compact binary lighter than the Sun would point to a new formation channel: its components could be primordial black holes (PBHs) or sub-solar neutron stars (NSs). Tides separate the two, but candidates are found near the detection threshold, in a single realisation of detector noise. We compare NS and PBH binaries by their Bayes factor $\mathcal{B}$, with the NS hypothesis drawn from a nuclear equation-of-state posterior, at an optimal network signal-to-noise ratio of 9 and for components between 0.3 and 1.0 $M_\odot$. In data without noise every signal up to a chirp mass of 0.425 $M_\odot$ receives a strong verdict for the true hypothesis. In Gaussian noise $\ln\mathcal{B}$ falls on average and the verdict depends on the realisation, but none of 80 realisations gives a strong verdict for the wrong hypothesis. On the candidate SSM200308 all four verdicts are inconclusive. $\ln\mathcal{B}$ favours PBHs with spins up to 0.9 by about 7, but a consistency test of the evidences leaves the hypotheses unresolved. In a noise test no realisation with a valid result reaches such a preference, but 18 of 50 have no valid result, which leaves its $p$ value between 0.02 and 0.37. We publish the complete analysis of the candidate S251112cm before its strain data are released.

<p align="center"><img src="results/figure1_decision_map.png" width="760" alt="Figure 1 of the paper: Bayes factors of the decision map against the source-frame chirp mass"></p>

**Figure 1 of the paper.** Bayes factors of Table IV against the source-frame chirp mass. Each point is $\ln\mathcal{B}$ of the true hypothesis over the other one in zero-noise data at an optimal network SNR of 9. Both hypotheses allow $|\chi_i|\le0.05$. The shaded bars show the 16th to 84th percentile range of $\ln\mathcal{B}$ over the Gaussian-noise realisations of Table V for the median-EOS NS signal and the PBH signal. The dashed line marks $\ln\mathcal{B}=3$.

## S251112cm: the analysis fixed before its data release

The analysis of the sub-solar-mass candidate S251112cm was fixed, and made public in this repository and on Zenodo on
15 December 2026, before the release of its strain data, planned for 16 December 2026. The archived version is tagged
`v1.0`. `s251112cm/run_s251112cm.sh` runs it step by step, as described in
[The S251112cm analysis](#the-s251112cm-analysis-appendix-of-the-paper).

## Contents

The package contains the four analyses of the paper, the final result files, and the programs that turn the runs into
the paper's tables and figures:

| folder | what it holds |
|---|---|
| `s251112cm/` | the analysis of the sub-solar candidate S251112cm, fixed in advance of its data release, as runnable code (the appendix of the paper) |
| `ssm200308/` | the main analysis of the event SSM200308 in the public O3b data: the runs, their checks and the decision program that gives the verdicts |
| `noise_test/` | the noise test of SSM200308: how often detector noise turns a slowly spinning PBH signal into a preference for high spins as strong as the observed one |
| `simulations/` | the simulation programs of the decision map (Table IV) and of the noise maps (Table V) |
| `tables/` | the equation-of-state table read by all analyses |
| `results/` | the final result files: the values of Tables IV and V, Figures 1, 2 and 3, the coverage test, the restricted prior, the SSM200308 verdicts, the noise test, the dynamical-tide comparison, the quadrupole check of the decision map, and the configuration file of every run |
| `paper_tables_figures/` | the programs that write Tables IV and V and draw Figures 1 and 2 from the final result file, and Figure 3 from the final count of the noise test |
| `analysis_programs/` | the programs that made the final result file from the runs: the result collector, the reweighting check, the coverage test, the restricted prior, the dynamical-tide comparison and the quadrupole check of the simulations |

Every program starts with a description of what it does. `SHA256SUMS` lists the sha256 of every file of the package
(check with `sha256sum -c SHA256SUMS`). `PROVENANCE.tsv` gives, for every program and data file, the sha256 of the
file that ran, and `CODE_EQUIVALENCE.md` states how each public program differs from the program that ran (description
rewritten, comments removed, paths shortened, programs and files given plain names, messages reworded; the executable
code is unchanged apart from the listed edits).

## Software

The results were computed with Python 3.11.15 and

| package | version |
|---|---|
| bilby | 2.8.1 |
| dynesty | 3.1.0 |
| LALSuite | 7.26.15 (LAL 7.7.1, LALSimulation 6.2.1) |
| numpy | 2.2.6 |
| scipy | 1.13.1 |
| astropy | 8.0.1 |
| bilby_cython | 0.5.4 |
| numba | 0.66.0 (fast likelihood of the noise test) |
| dill | 0.4.1 |
| gwpy | 4.0.1 (noise spectra) |
| h5py | 3.16.0 |

`requirements.txt` lists the complete environment. A new environment can be made with
`python3.11 -m venv env && env/bin/pip install -r requirements.txt`.

Every run writes `<label>_config.json` beside its result: the settings, the sha256 of every input file and of the
program itself, and the software versions. A run is never resumed with another configuration. The decision programs
accept only runs made by the programs of this package: the sha256 of each program they rely on is written into them
(the checksum of a program, of the equation-of-state table and of every small input file is checked before use).

## Preparation

All commands are run from the package folder. The public inputs go into `data/`:

1. Strain data of SSM200308 from GWOSC, the open data archive of the LIGO, Virgo and KAGRA detectors (gwosc.org), O3b, 4 kHz:

| file | folder | sha256 |
|---|---|---|
| `H-H1_GWOSC_O3b_4KHZ_R1-1267724288-4096.hdf5` | `data/ssm200308/raw/` | `2485d3bc888708168fdeb2553829d35266d71a3df7fa6632859c55dad726fb2c` |
| `L-L1_GWOSC_O3b_4KHZ_R1-1267724288-4096.hdf5` | `data/ssm200308/raw/` | `7ee50ac98488467cf36167515b398bb6819057d842177ac47a69c03c04111e12` |
| `V-V1_GWOSC_O3b_4KHZ_R1-1267724288-4096.hdf5` | `data/ssm200308/raw/` | `b6238afdd7d305a5385e65a71a627cee8d3ef02ce3d997023c4751e55c6fbcbb` |
| `H-H1_GWOSC_O3b_4KHZ_R1-1267720192-4096.hdf5` | `data/ssm200308/raw_offsource/` | `de4754a7f018a8a6cdfc1e7ea457bee77778d814a1512bb950043ba0683874fe` |
| `H-H1_GWOSC_O3b_4KHZ_R1-1267728384-4096.hdf5` | `data/ssm200308/raw_offsource/` | `ab2a881e832077572a4e856eacc0ace19de95c8cf9149c78beba9110c2824d70` |
| `L-L1_GWOSC_O3b_4KHZ_R1-1267720192-4096.hdf5` | `data/ssm200308/raw_offsource/` | `aecb25f27d4eb64aeb30db72c91457035d271ad9c5aef38e169e3cd105cecc5a` |
| `L-L1_GWOSC_O3b_4KHZ_R1-1267728384-4096.hdf5` | `data/ssm200308/raw_offsource/` | `ae00cde2fdffa2b79f9fcbd28c816401d0222ee959b9db221ceaed3672603c72` |
| `V-V1_GWOSC_O3b_4KHZ_R1-1267720192-4096.hdf5` | `data/ssm200308/raw_offsource/` | `428ef4cdb43bef6b3d486f94896de7e980dd542e17c27fb886343b6ce29c1d4a` |
| `V-V1_GWOSC_O3b_4KHZ_R1-1267728384-4096.hdf5` | `data/ssm200308/raw_offsource/` | `d5eabfbdc1a351d07add7863d2258f2ac2a6054c852c02ac2f88c203ee3f9077` |

2. Calibration-uncertainty envelopes of O3 (public LIGO document T2100313-v3, files `LIGO_O3_cal_uncertainty.tgz` and
   `Virgo_O3_cal_uncertainty.tgz`), placed as

| file | sha256 |
|---|---|
| `data/calibration/extract_ligo/H1/2020-07-31_O3_LHO_GPSTime_1267727272_C01_RelativeResponseUncertainty_FinalResults.txt` | `f48b82cd5d8eb3e3adb6fa861e5e2b905f915a7f6b209f2b025795996ba39954` |
| `data/calibration/extract_ligo/L1/2020-07-23_O3_LLO_GPSTime_1267725140_C01_RelativeResponseUncertainty_FinalResults.txt` | `c789f08ce52e3136c8c352c26bdbe653b6ffd841a688baa0ed192ff637eeaec5` |
| `data/calibration/extract_virgo/V1/V_O3b_calibrationUncertaintyEnvelope_magnitude5percent_phase35milliradians10microseconds.txt` | `dfe5d74f6ffa153f71780a071f96ce51edd65f057dba125142c1ae55ae071db9` |

3. Noise spectra of SSM200308 (median of half-overlapping 128-s segments of about 3.4 h of data around the event):
   `python ssm200308/make_psd.py data/psd/psd_128s H1` (and L1, V1). The expected sha256 of the three spectra are
   `7d9d2e9aa1b9f71af54370bfa1cdbc102dd91db35a692aebf8c63a33428a5e4a` (H1), `0f9dd9110d020ffe4cab71966bf5f7774095b74dcdae9bf9f708d1aeacfead4c`
   (L1) and `4a0e61c1370e6b9bae88c46382e3d58e806e8d6ff086331f1875cb7fa250020e` (V1); the decision program refuses runs
   made with other spectra. For the noise test, the spectra of the nine real-noise windows:
   `python noise_test/make_window_psd.py data/psd H1` (and L1, V1), which writes `data/psd/window_psd/<window start>/`;
   `noise_test/SHA256SUMS_window_psd.txt` lists the expected sha256 of all of them.
4. The aLIGO O4 noise curve of the simulations is the one distributed with bilby; the Virgo O4 curve is in
   `simulations/noise_curves/` (LIGO document T2000012-v2).
5. The data of S251112cm become public at GWOSC on 16 December 2026; `s251112cm/run_s251112cm.sh` names the files it
   needs (every GWOSC file within 12 h of the event).

## The S251112cm analysis (appendix of the paper)

`s251112cm/run_s251112cm.sh` runs the analysis fixed in advance, step by step: scan, select, measure, window,
stage2, edge, dcheck, checks, decide, and, only when its conditions are met, rerun, validate and noisetest. With
`RAWDIRS` set and no known step it prints its usage. It prints every command and runs it only with `RUN=1`; work and
output folders are `./work` and `./out` unless `WORK` and `OUT` are set:

```
RAWDIRS=DIR_OF_THE_GWOSC_FILES RUN=1 bash s251112cm/run_s251112cm.sh scan
```

The NS runs use `tables/lambda_table_nucleonic_stdcrust.npz` unless `EP_TABLE` names another path. The steps call
`s251112cm/event_protocol.py` (data preparation, the runs and the decision rules), `segment_duration.py`,
`post_checks.py` (the checks of every result) and `final_decision.py` (the verdict); the combined evidences come from
`evidence_combine.py` and the nested-prior identity from `nested_identity.py`, whose sha256 are written into the
programs that load them. `kappa_ht_ratio.json` is the ratio table of the quadrupole check and
`full_grid_reweighting_note.md` explains how the full-grid check reweights the posterior samples.

## The SSM200308 main analysis

1. The runs. Each hypothesis is run with the sampler seeds 20261207 and 20261208, on the gated data (glitch gates
   `SSM_GATES='H1:514.0;L1:174.0,632.7'`) and on the ungated data (no `SSM_GATES`), with 1000 live points:

   ```
   SSM_DATA_DIR=data/ssm200308/raw SSM_PSD_DIR=data/psd/psd_128s SSM_CAL_DIR=data/calibration \
   SSM_TABLE=tables/lambda_table_nucleonic_stdcrust.npz SSM_CODE_DIR=ssm200308 SSM_OUTDIR=runs/ssm/pbhlow_gat_a \
   SSM_GATES='H1:514.0;L1:174.0,632.7' SSM_SEED=20261207 python ssm200308/ssm200308_pe.py - - - PBHlow 1000 NPOOL
   ```

   Hypotheses: `PBHlow` (black hole, spins up to 0.05); `PBH` with `SSM_CHI_PBH=0.9`; `NS` (spins up to 0.7, the
   tides from the table). One further run, `NS` with `SSM_CHI_NS=0.05` on the gated data (seed 20261207), is the
   nested partner used to check the sampler. A last argument `test` runs the start-up checks without sampling, and
   `id` prints the run identity and stops.
2. The checks of each run: `ssm200308/ssm_side_checks.py` (spin-induced quadrupole, the five changes of the end of
   the NS signal, Earth rotation, the prior restricted to a network SNR of at least 6) and
   `ssm200308/ssm_like_checks.py` (the L1 spectrum rescaled per band, and the comparison of the multibanded
   likelihood with the likelihood on the full frequency grid). Each check rebuilds the run's own likelihood
   (`rebuild_run.py`, which runs `ssm200308_pe.py` up to its test block) and checks its identity first. A check that
   cannot be done by reweighting is done by runs of `ssm200308/ssm200308_pe_changed.py`, which repeats a run with
   one change built in (`SSM_CHANGE`; the inputs of two changes are `kappa_ht_ratio.json` and the band factors
   `l1scale_factors_gated.json` and `l1scale_factors_ungated.json`).
3. The verdicts: `python -I ssm200308/ssm_decide.py RESULT_JSON [RESULT_JSON ...] --checks SIDE_CHECKS_JSON --checks
   LIKE_CHECKS_JSON` prints, for every comparison of the paper's table of hypotheses, the combined evidences, the
   Bayes factor with its error, the result of every check and the verdict. It refuses runs of other programs, other
   spectra or another table. `python -I ssm200308/ssm_decide.py selftest` runs its full self-test (about three hours).

## The noise test of SSM200308

`noise_test/NOISE_TEST_DESIGN.md` is the design of the test, fixed before its first result. A signal of the PBH
hypothesis with spins up to 0.05, at the point given in `noise_test/injection_point.json`, is added to 50 Gaussian
noise realisations and to the nine real-noise windows of `noise_test/rn_windows.json`; each realisation and the event
are analysed with the two PBH spin priors (250 live points) by `noise_test/ssm200308_noise_test.py`, whose
likelihood is computed by `fastlike.py` and checked at start-up against bilby's by `fastlike_check.py`. The
statistic is the difference of the two log evidences.
`python -I noise_test/nt_count.py count --final --wide WIDE_DIR --narrow NARROW_DIR --jobs FILE` collects the finished
runs, applies the walk test, the repeat rule and the rule for unresolved realisations of the design, and prints the
counts and the p-value (k+1)/51 for the four combinations of the event's runs (`retry-list` instead of `count --final`
lists the runs that need a repeat, without reading any evidence). The settings of each run (realisation,
window, seed) are given by `SSM_NT_*` environment variables, described at the top of the program; the window spectra
are found with `SSM_NT_RN_PSD_ROOT=data/psd/window_psd`, `SSM_NT_RN_PSD_KEY=window_psd` and
`SSM_NT_PSD_SUMS=noise_test/SHA256SUMS_window_psd.txt`.

## The simulations

`simulations/subsolar_injection.py` injects one NS or PBH signal into simulated data of H1, L1 and Virgo (O4 noise
curves) and recovers it with one hypothesis. It is run with the package folder as `GWSS_ROOT`, for example

```
GWSS_ROOT=$PWD GWSS_TABLE=lambda_table_nucleonic_stdcrust.npz GWSS_NSAMAX=0.05 \
    python simulations/subsolar_injection.py OUTDIR 0.4 0.3 0.0 9 NS 1000 NPOOL NS
```

(arguments: output folder, the two masses, spin, SNR, injected signal, live points, parallel processes, recovery
hypothesis; the description at the top of the program lists every `GWSS_*` setting). bilby writes the distance
look-up table of each run into its output folder. The sampler seed is derived from the run label unless
`GWSS_SAMPLER_SEED` is set. A last argument `id` prints the run identity and stops.

`simulations/subsolar_injection_relative_binning.py` is the same program with bilby's relative-binning likelihood. It
made the runs of the noise maps (Table V and Figure 2), each in one realisation of Gaussian noise or without noise:

```
GWSS_ROOT=$PWD GWSS_TABLE=lambda_table_nucleonic_stdcrust.npz GWSS_NSAMAX=0.05 GWSS_LIKELIHOOD=RB \
    GWSS_RB_EPSILON=0.005 GWSS_RB_FIDUCIAL_RULE=injmatched_fitmismatched_v1 GWSS_NOISE_SEED=1 \
    python simulations/subsolar_injection_relative_binning.py OUTDIR 0.5 0.3 0.0 9 NS 1000 NPOOL NS
```

`simulations/subsolar_injection_earlier.py` and `simulations/subsolar_injection_earlier_input_check.py` are earlier
forms of the simulation program with the same physics (the second one only adds a check of its arguments); their runs
enter the decision map only if they passed the walk survey of the earlier runs (`analysis_programs/inputs/`). The dynamical-tide runs use `subsolar_injection.py` with
`GWSS_INJ_DT=simulations/inputs/median_eos_fmode.json` (the f-mode frequency of the median EOS).

The exact arguments and `GWSS_*` settings of every run of the paper are in its configuration file,
`results/run_configs/simulations/<run label>_config.json` (under `identity/argv` and `identity/gwss`); the
configuration files of the SSM200308 runs, the noise-test runs and the dynamical-tide runs are in the neighbouring
folders of `results/run_configs/`.

## The result files

| file in `results/` | what it is |
|---|---|
| `tidy_final.json` | the final result file: every selected run with its evidences, the values of Table IV and Table V with their errors, the coverage lists and the restricted-prior column; written by `analysis_programs/collect_results.py` |
| `tidy_final.csv`, `tidy_final_runs.csv` | the same in table form; one line per row of the tables, and one line per run |
| `TABLE_IV_final.tex`, `TABLE_IV_final.md` | Table IV (the decision map), as in the paper and with full precision |
| `TABLE_V_final.tex`, `TABLE_V_final.md`, `TABLE_V_final.json` | Table V (the noise maps) |
| `figure1_decision_map.pdf`, `.png` | Figure 1 |
| `figure2_noise_maps.pdf`, `.png` | Figure 2 |
| `figure3_noise_test.pdf`, `.png` | Figure 3 (the noise test of SSM200308), drawn from `noise_test_count.json` |
| `restricted_prior_decision_map.json` | the restricted prior (network SNR of at least 6, 7 and 8) for the runs of the decision map |
| `restricted_prior_lines_noise_maps/posterior_lines.jsonl`, `restricted_prior_lines_multibanded_repeat/posterior_lines.jsonl` | the restricted prior of every noise-map run, one line per run |
| `restricted_prior_table5.json`, `counts_margins.txt`, `validate_final_inputs.json` | the restricted-prior column of Table V, its counts and margins, and the check of its inputs |
| `coverage_decision_map.json`, `coverage_noise_maps_realisations.json`, `list_*.txt` | the coverage test and its input lists |
| `decision_output.txt`, `results_used.txt`, `inputs_sha256.txt` | the SSM200308 verdicts from the 26 runs, with the runs and checksums they used |
| `side_checks_merged_x26.json`, `like_checks_merged_x26.json` | the checks of the 26 SSM200308 runs |
| `noise_test_count.out`, `noise_test_count.json`, `TIME_FILTER.tsv` | the noise test: the count, the p value and the runs that finished within the computing time fixed in advance |
| `dynamical_tide_comparison.out` | the dynamical-tide comparison |
| `kappa_check/` | the quadrupole check of the decision map: rescaling kappa to the Hartle-Thorne values changes ln B by at most 0.035 +- 0.017 and changes no verdict. `kappa_table4_summary.json` and `kappa_table4_cells.csv` give the change for each of the 66 comparisons of Table IV with an NS run, `kappa_selection.json` the runs checked, and `reused_outputs/` (42 runs, 10 Dec) and `new_outputs/` (24 runs, 15 Dec) the output of each run (`.json`: change of ln Z, its error and the effective sample size; `.npz`: the likelihood values at the 200 reweighted samples) |
| `run_configs/` | the configuration file of every run behind these results |

The posterior samples of the runs are not part of the package because of their size. In the result files, the folder
of a run is given as `runs/<run folder>/<file>`; other paths are shortened to their last two parts. The computers on
which runs were made are named by neutral labels (workstation 1 and 2, cluster computers A to D).

Run labels, which name the configuration and output files of the runs (for example
`fast_NSinj_NSrec_m0.4_0.3_chi0.0_snr9.0_nsamax0.05_ext_fs4096_fmax2048_dp10_1000_idraw1665_v14_8d8dedbc257a`), are
identifiers: they are kept exactly as the runs wrote them, short code marks and the hash of the run settings included,
so that every result stays linked to its configuration file.

## Tables IV and V and Figures 1, 2 and 3 from the result files

From the `results/` folder (the programs need numpy, scipy and matplotlib of `requirements.txt`):

```
cd results
python ../paper_tables_figures/table4_decision_map.py tidy_final.json OUT/TABLE_IV
python ../paper_tables_figures/table5_noise_maps.py tidy_final.json OUT/TABLE_V ../paper_tables_figures/design_record.json
python ../paper_tables_figures/figure1_decision_map.py tidy_final.json OUT/figure1 ../paper_tables_figures/design_record.json
python ../paper_tables_figures/figure2_noise_maps.py tidy_final.json OUT/figure2 ../paper_tables_figures/design_record.json
python ../paper_tables_figures/figure3_noise_test.py noise_test_count.json OUT/figure3
```

(`OUT` is any new folder.) These commands give the LaTeX of Tables IV and V byte for byte as in `results/`, the same
numbers in `TABLE_V_final.json`, and Figures 1, 2 and 3 pixel for pixel as in `results/`.

## The programs that made the result file

`analysis_programs/` holds the programs that read the finished runs and wrote the result files:
`collect_results.py` (the result collector, with `evidence_combine.py`), `rb_reweight_check.py` and
`rb_pointwise_check.py` (the reweighting check of each relative-binning run against the multibanded likelihood),
`coverage_test.py` (the coverage test), `restricted_prior_driver_noise_maps.py`, `restricted_prior_lines_noise_maps.py`,
`restricted_prior_reweight_noise_maps.py`, `restricted_prior_validate_inputs.py`, `restricted_prior_table5.py` and
`restricted_prior_counts_margins.py` (the restricted-prior column of Table V), `restricted_prior_driver_decision_map.py`,
`restricted_prior_collect_decision_map.py`, `restricted_prior_lines_decision_map.py`, `restricted_prior_reweight_decision_map.py` and
`collect_results_for_restricted_prior.py` (the restricted prior of the decision-map runs), `dynamical_tide_comparison.py` (the dynamical-tide
comparison), and the programs of the spin-induced quadrupole check of the decision map (`results/kappa_check/`):
`kappa_check_select.py` selects the 66 runs of Table IV with an NS recovery, `kappa_check_batch.py` runs
`kappa_check_one_run.py` with `rebuild_simulation_run.py` for 24 of them, and `kappa_check_collect.py` writes the summary
and the cell table. The other 42 runs keep their outputs of 10 Dec, made by `kappa_check_batch_reused_outputs.py` with
`kappa_check_one_run_reused_outputs.py` and `rebuild_simulation_run_reused_outputs.py` from the same run files; `kappa_check_one_run.py` differs from them only in how it rebuilds a
run, and run again on two of these 42 runs it gave bit-identical results. `final_build_tables_figures.sh` gives the
order of the final build; the two figure programs it names are earlier forms of the programs of `paper_tables_figures/`
and are not part of the package (Figures 1 and 2 in `results/` are drawn by the programs of `paper_tables_figures/`).
`analysis_programs/inputs/` holds the walk survey of the earlier simulation runs, in two sets (A and B, one for each
computer that made them, each with the list of the runs that failed it), and `multibanded_replacement.json`, the record
of the one multibanded run that replaces a relative-binning run in Table V. These programs read
the run folders of the paper, which are not part of the package;
the sha256 written into them are those of the files that ran (listed in `PROVENANCE.tsv`), and their folder names
start with `ANALYSIS_ROOT/`, the analysis folder.

## Reruns and the runs of the paper

The programs in `s251112cm/`, `ssm200308/`, `noise_test/` and `simulations/subsolar_injection.py` are the programs
that made the paper's runs, with their descriptions rewritten, comments removed, file names and stored labels renamed,
and machine paths replaced by paths inside this package. Because names and labels changed, a rerun has a new run
identity, new file names and, where the seed is derived from the label, a new default seed; with the same explicit
seeds (`SSM_SEED`, `GWSS_SAMPLER_SEED`) the sampler starts from the paper's seed on the same data, and the evidences
are expected to agree with the published ones within their quoted errors. The other programs have plain names that say
what they do; inside them, and in the result files, programs are named by these names. The configuration files of the
paper's runs are kept as they were written, with the checksums of the programs that ran; `PROVENANCE.tsv` gives the
sha256 of the file that ran for every program of the package.

## Which program gives which result of the paper

| result in the paper | program and output |
|---|---|
| Tables I, II and III (hypotheses, settings, priors) | the settings coded in the programs of the analyses (the descriptions at the top of each program give them) |
| Decision map (Table IV, Figure 1) | runs of `simulations/subsolar_injection.py` (and of its earlier versions), collected by `analysis_programs/collect_results.py` into `results/tidy_final.json`; table by `paper_tables_figures/table4_decision_map.py`, figure by `figure1_decision_map.py` |
| Restricted prior at SNR 6, 7 and 8 (decision map) | `analysis_programs/restricted_prior_driver_decision_map.py` and `restricted_prior_collect_decision_map.py`; `results/restricted_prior_decision_map.json` |
| Quadrupole (kappa) check of the decision map | `analysis_programs/kappa_check_select.py`, `kappa_check_batch.py` with `kappa_check_one_run.py` (42 runs: `kappa_check_batch_reused_outputs.py` with `kappa_check_one_run_reused_outputs.py`), `kappa_check_collect.py`; `results/kappa_check/kappa_table4_summary.json` |
| Noise maps (Table V, Figure 2) | runs of `simulations/subsolar_injection_relative_binning.py`, checked by `rb_reweight_check.py` and collected by `collect_results.py`; restricted column by `restricted_prior_table5.py`; table by `table5_noise_maps.py`, figure by `figure2_noise_maps.py` |
| Coverage test | `analysis_programs/coverage_test.py` on `results/list_*.txt`; `results/coverage_*.json` |
| Dynamical tide | runs of `simulations/subsolar_injection.py` with `GWSS_INJ_DT`; `analysis_programs/dynamical_tide_comparison.py`; `results/dynamical_tide_comparison.out` |
| SSM200308 verdicts and Bayes factors | runs of `ssm200308/ssm200308_pe.py`, checks of `ssm_side_checks.py` and `ssm_like_checks.py`, verdicts printed by `ssm200308/ssm_decide.py`; `results/decision_output.txt` |
| SSM200308 noise test (p value) | runs of `noise_test/ssm200308_noise_test.py`, counted by `noise_test/nt_count.py`; `results/noise_test_count.out` |
| SSM200308 noise test (Figure 3) | `paper_tables_figures/figure3_noise_test.py` on `results/noise_test_count.json`; `results/figure3_noise_test.pdf` |
| S251112cm analysis (appendix) | `s251112cm/run_s251112cm.sh`; the verdict is written by `s251112cm/final_decision.py` in the step decide |

## The equation-of-state table

`tables/lambda_table_nucleonic_stdcrust.npz` holds the mass grid `M` (591 points, 0.07-2.40 Msun), the tidal
deformability `Lambda` and the radius `R_km` of each of the 1852 nucleonic equations of state with a standard crust
on that grid (NaN outside its mass range), the draw number `draw`, the maximum mass `mmax`, the lowest supported mass
`mlow` and the row of the unsorted table `source_row`; the rows are sorted by Lambda(0.5 Msun). `eos_indexed.py`
reads it. The programs check its sha256 (`7d6fb0d6b385a0ea3a2373e40e9e239448b038ef5789ca43674017c066b8a342`).

## How to cite

If you use this code or these results, please cite the paper and, for the code, its Zenodo record
(also in `CITATION.bib` and `CITATION.cff`). The entry of the paper is added here when arXiv announces it.

```bibtex
@software{Thakur2026subsolarCode,
  author    = "Thakur, Prashant",
  title     = "{Code and results for: Neutron stars or primordial black holes? What the strain data of a sub-solar candidate can decide}",
  version   = "1.0",
  publisher = "Zenodo",
  doi       = "10.5281/zenodo.25244638",
  url       = "https://doi.org/10.5281/zenodo.25244638",
  year      = "2026"
}
```

## License

MIT License, see the LICENSE file.
