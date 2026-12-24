#!/bin/bash
# Runs the analysis plan of the sub-solar candidate S251112cm, fixed in advance, one step at a time.
# It calls event_protocol.py, segment_duration.py, post_checks.py and final_decision.py from its own folder.
# Usage: RAWDIRS=DIR[:DIR...] [RUN=1] [EP_TABLE=TABLE] [EP_CAL=o4|envelope:DIR] [NPOOL=N] [WINDOWS_ONLY="K ..."] bash run_s251112cm.sh STEP
#   RAWDIRS    folders with the GWOSC strain files of H1, L1 and V1 within 12 h of the event (required)
#   RUN=1      run the commands; without it every command is only printed, so that a step can be run by hand
#   PY, WORK, OUT   Python interpreter (default python), work and result folders (default ./work and ./out)
#   EP_TABLE   equation-of-state table of the NS hypotheses: tables/lambda_table_nucleonic_stdcrust.npz
#   EP_CAL     calibration prior fitted in every run: o4 (the O4 envelope per detector, default) or envelope:DIR
#              (the released envelopes, nearest file per detector; EP_ENVELOPES=DET=FILE[,DET=FILE] names files)
#   S2TAG      s2 (default) or s2w (the second stage with the doubled window, when the edge step asks for it)
#   NPOOL      number of worker processes of one fit: an integer from 1 to 99 (default 8); at most 99, and keep it below a fifth of the live points (the search has 500), because bilby adapts the walk length after every walk and that is stable only then. It is part of the name of a fit: a step that is run again, or that is put together from several machines, needs the same number. Different steps may use different numbers.
#   WINDOWS_ONLY   only for the steps scan and validate: the numbers of the search windows (the second column of stage1_windows.txt) separated by blanks, for example 1 or "3 4"; the other windows
#              are left out (their prepare and their fits); empty or not set: all windows. A number that is no window, and any other step, is an error (exit status 1)
# Steps, in this order (each prints its commands; with RUN=1 it also runs them):
#   scan       stage 1a: the chirp-mass range 0.1-0.9 Msun is split into windows; in each, two seeds of
#              BH |chi| <= 0.9 and NS |chi| <= 0.5 with 500 live points
#   select     the windows whose best run lies within 1 of the best log-likelihood ratio, per hypothesis
#   measure    stage 1b: two runs of each hypothesis with 1000 live points in every selected window
#   window     the stage-2 chirp-mass window: per hypothesis the median +-2 % (or ten times the 90 % half-width
#              if larger), the union of both hypotheses, never outside 0.1-0.9 Msun
#   stage2     segment length, data, spectra and gates, the distance bound D_max, then two seeds each of
#              NS |chi| <= 0.05, BH |chi| <= 0.05, NS |chi| <= 0.5 and BH |chi| <= 0.9, with and without glitch gates
#   dcheck     the same hypotheses at 2 x D_max, one seed each, reported beside the main result
#   edge       share of chirp-mass samples near the window edges of the second-stage results (above 1 %: stage2 again with S2TAG=s2w)
#   checks     post_checks.py on every second-stage result: restricted prior, gate check, Earth rotation, full-grid
#              likelihood, rescaled spectra, band end at 1024 Hz; for NS also quadrupole and signal-end changes
#   decide     stage-1 reference, combined evidences, Bayes factors and verdicts (event_protocol.py decide and
#              final_decision.py); a refusal (exit status 2) means no verdict
#   rerun      CHANGE=<check> repeats the runs with the change of a check whose reweighting is not valid (RHYP
#              selects the NS hypothesis, GSET the gate settings); then checks and decide again
#   validate   black-hole and NS signals at the best-fit points of the runs that the final decision counts, added to off-source data and passed
#              through the first stage, which must select a window that holds the injected chirp mass; needs the final decision (step decide)
#   noisetest  only after a spin preference: the best-fit low-spin black-hole signal without noise, in 99 Gaussian realisations and in every usable
#              real-noise window, with the gate setting that counts (the gated runs if both count); failed runs repeated once; the p-value of the observed
#              statistic of the final decision (step decide). On a batch system let every noise run go to its end, so that no run is counted as not finished
# Fixed settings: trigger time of S251112cm, 1000 live points, the seeds set in the script; 8 parallel processes per fit unless NPOOL is set.
# Extra seeds and replacement runs, when needed, are printed by the steps (at most four runs per hypothesis).
# A run that fails the walk test is repeated with its seed + 100, then with its seed + 200, before the next step (the noise test repeats a failed run once).
# Outputs: WORK/<tag>/ holds segment.json, gates.json, cat2_gates.json and the spectra; WORK holds the step outputs
# and the check logs; OUT holds the bilby results with <label>_config.json and the walk records (keep them together).
# The verdict counts only if it is the same with and without the glitch gates (when the segment has any).
# A search can be spread over several machines: each machine has its own work and output folders and takes one or more windows of the step scan (WINDOWS_ONLY), all with the same NPOOL.
# When every machine has finished, the files of all work folders and of all output folders are put together into one work folder and one output folder.
# Then the step is run once more without WINDOWS_ONLY by a runner that skips prepared windows and finished fits. The script alone stops at the first window that is already prepared.
# The step validate is spread in the same way; while WINDOWS_ONLY is set it leaves out the scan of the validation and valcheck, which need the fits of all windows, and the run without WINDOWS_ONLY makes them.
# Example, from the package folder:
#   RAWDIRS=strain EP_TABLE=tables/lambda_table_nucleonic_stdcrust.npz RUN=1 bash s251112cm/run_s251112cm.sh scan
# Called without a known step, the script prints this text.
set -euo pipefail
H=$(cd "$(dirname "$0")" && pwd); PY=${PY:-python}; PCF=$H/post_checks.py; EP="$PY -I $H/event_protocol.py"; FD="$PY -I $H/final_decision.py"; PC="$PY -I $PCF"
W=${WORK:-$PWD/work}; O=${OUT:-$PWD/out}; NPOOL=${NPOOL:-8}; NL=1000
[[ "$NPOOL" =~ ^[1-9][0-9]?$ ]] && [ "$NPOOL" -le 99 ] || { echo "NPOOL must be an integer from 1 to 99 (the number of worker processes of one fit; keep it below a fifth of the live points, 100 for the search with 500, because bilby adapts the walk length after every walk and that is stable only then), it is '$NPOOL'" >&2; exit 1; }
WO=${WINDOWS_ONLY:-}
case "$WO" in *[!0-9\ ]*) echo "WINDOWS_ONLY must hold window numbers separated by blanks (digits and blanks only), it is '$WO'" >&2; exit 1;; esac
[ -z "$WO" ] || [ -n "${WO// /}" ] || { echo "WINDOWS_ONLY holds no window number, it is '$WO'" >&2; exit 1; }
if [ -n "$WO" ]; then case "${1:-}" in scan|validate) ;; *) echo "WINDOWS_ONLY is set ('$WO'): it is for the steps scan and validate only, not for '${1:-}'" >&2; exit 1;; esac; fi
T=1446995943.362357
NUC=${EP_TABLE:-$H/../tables/lambda_table_nucleonic_stdcrust.npz}
SCAN_SEEDS="1001 1011"; NLS=500; M_SEEDS="1002 1003"; M_EXTRA="1004 1005"; M_EXTRA2="1007 1008"; S2_SEEDS="2001 2002"; S2_EXTRA="2003 2004"
S2_REPL="2007 2008 2009 2010"
HYPS=("NS 0.05 $NUC" "BH 0.05" "NS 0.5 $NUC" "BH 0.9")
S1HYPS=("BH 0.9" "NS 0.5 $NUC")
: "${RAWDIRS:?set RAWDIRS}"
CALSPEC=${EP_CAL:-o4}; case "$CALSPEC" in envelope:*|o4) ;; *) echo "EP_CAL must be envelope:DIR or o4"; exit 1;; esac
CALENV="EP_CAL=$CALSPEC${EP_ENVELOPES:+ EP_ENVELOPES=$EP_ENVELOPES}"
WALKNOTE="# a run that fails the walk test is repeated with its seed + 100, then with its seed + 200, before the next step"
run() { echo "$*"; if [ "${RUN:-0}" = 1 ]; then eval "$@"; fi; }
T2=${S2TAG:-s2}; case $T2 in s2) CK=checks; EDGEF=$W/edge.txt;; s2w) CK=checks_s2w; EDGEF=$W/edge_s2w.txt;; *) echo "S2TAG must be s2 or s2w"; exit 1;; esac
gset() { if [ -f $W/$T2/gates.json ]; then $PY -c "import json,sys; g = json.load(open(sys.argv[1])); print('1 0' if any(g.values()) else '0')" $W/$T2/gates.json; else echo '1 0'; fi; }
# validate and noisetest use the runs that the final decision counts (Sec. II G): the runs without gates if the segment has no gate or the final decision discards the gated runs, else the gated runs
gcount() { [ "$(gset)" = "1 0" ] || { echo ungated; return 0; }
  { [ -f $W/${T2}_final_decision.txt ] && grep '^DECISION_JSON ' $W/${T2}_final_decision.txt | cut -d' ' -f2- | $PY -c "import json,sys; print('ungated' if json.load(sys.stdin)['gated_runs_discarded'] else 'gated')"; } 2>/dev/null || echo gated; }
# the observed spin statistic ln B_s of the final decision for the gate setting $1 and the PBH |chi| <= 0.05 hypothesis (none if it has no such line)
obsval() { [ -f $W/${T2}_final_decision.txt ] || { echo '<observed ln B_s>'; return 0; }
  grep '^SPINSTAT_JSON ' $W/${T2}_final_decision.txt | cut -d' ' -f2- | $PY -c "import json,math,sys; v = [json.loads(l) for l in sys.stdin if l.strip()]; v = [x for x in v if x['gate_setting'] == sys.argv[1] and '_BH_chi0.05' in x['low_spin']]; x = v[0].get('ln_b') if len(v) == 1 and isinstance(v[0], dict) else None; print(repr(float(x)) if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(float(x)) else 'none')" $1 || true; }
# with RUN=1 the two steps need the final decision of the step decide (a refusal has no DECISION_JSON line)
fdneed() { [ "${RUN:-0}" = 1 ] || return 0
  if [ -f $W/${T2}_final_decision.txt ] && grep '^DECISION_JSON ' $W/${T2}_final_decision.txt | cut -d' ' -f2- | $PY -c "import json,sys; sys.exit(0 if isinstance(json.load(sys.stdin)['gated_runs_discarded'], bool) else 1)" 2>/dev/null; then return 0; fi
  echo "ERROR: $W/${T2}_final_decision.txt is missing or holds no DECISION_JSON line (no final decision); run the decide step first" >&2; exit 2; }
window() { if [ $T2 = s2w ]; then J=$(grep '^EDGE_JSON ' $W/edge.txt | cut -d' ' -f2-); LO=$($PY -c "import json,sys; print(max(0.1, json.loads(sys.argv[1])['EP_MC_LO_WIDE']))" "$J"); HI=$($PY -c "import json,sys; print(min(0.9, json.loads(sys.argv[1])['EP_MC_HI_WIDE']))" "$J"); return; fi
  J=$(grep '^WINDOW_JSON ' $W/stage1_window.txt | cut -d' ' -f2-); LO=$($PY -c "import json,sys; print(max(0.1, json.loads(sys.argv[1])['EP_MC_LO']))" "$J"); HI=$($PY -c "import json,sys; print(min(0.9, json.loads(sys.argv[1])['EP_MC_HI']))" "$J"); }
dmaxv() { if [ -f $W/${T2}_dmax.txt ]; then grep '^DMAX_JSON ' $W/${T2}_dmax.txt | cut -d' ' -f2- | $PY -c "import json,sys; print('%g' % json.load(sys.stdin)['${1:-D_max}'])"; else echo "<D_max of $W/${T2}_dmax.txt>"; fi; }
# WINDOWS_ONLY (steps scan and validate): wsel K is true if window K is to be run (always when WINDOWS_ONLY is empty); wcheck stops with exit status 1 if a named number is no window of stage1_windows.txt
wsel() { if [ -z "$WO" ]; then return 0; fi; case " $WO " in *" $1 "*) return 0;; esac; return 1; }
wcheck() { local n; if [ -z "$WO" ]; then return 0; fi
  [ -f $W/stage1_windows.txt ] || { echo "WINDOWS_ONLY needs $W/stage1_windows.txt (made by the step scan) to check the window numbers" >&2; exit 1; }
  for n in $WO; do
    awk -v n="$n" '$1 == "WINDOW" && ($2 "") == (n "") { f = 1 } END { exit !f }' $W/stage1_windows.txt || { echo "WINDOWS_ONLY: $n is no window of $W/stage1_windows.txt (its windows: $(awk '$1 == "WINDOW" { printf "%s ", $2 }' $W/stage1_windows.txt))" >&2; exit 1; }
  done; }
case "${1:-}" in
  scan)
    $EP windows 0.1 0.9 40 | tee $W/stage1_windows.txt
    wcheck
    while read -r tag k lo hi D; do
      wsel "$k" || continue
      run "$EP prepare $RAWDIRS $W $T $D 40 s1w$k"
      for s in $SCAN_SEEDS; do for h in "${S1HYPS[@]}"; do set -- $h; run "$CALENV EP_MC_LO=$lo EP_MC_HI=$hi $EP pe $RAWDIRS $W s1w$k $O $1 $2 $NLS $NPOOL $s ${3:-}"; done; done
    done < $W/stage1_windows.txt
    echo "$WALKNOTE";;
  select)
    run "EP_WINDOWS=$W/stage1_windows.txt $EP scan \$(ls $O/s1w*_BH_chi0.9*_nl${NLS}_id*_result.json $O/s1w*_NS_chi0.5*_nl${NLS}_id*_result.json) | tee $W/stage1_scan.txt";;
  measure)
    for sel in $(grep '^SCAN_JSON ' $W/stage1_scan.txt | cut -d' ' -f2- | $PY -c "import json,sys; print(' '.join(x['EP_MC_LO'] + ':' + x['EP_MC_HI'] for x in json.load(sys.stdin)['selected']))"); do
      lo=${sel%:*}; hi=${sel#*:}; k=$(awk -v l=$lo '$3 == l {print $2}' $W/stage1_windows.txt)
      for s in $M_SEEDS; do for h in "${S1HYPS[@]}"; do set -- $h; run "$CALENV EP_MC_LO=$lo EP_MC_HI=$hi $EP pe $RAWDIRS $W s1w$k $O $1 $2 $NL $NPOOL $s ${3:-}"; done; done
    done
    echo "# if the window step asks for it, run the extra seeds $M_EXTRA in the same way and repeat the window step; if it asks again, $M_EXTRA2;"
    echo "# if the runs still disagree after that, the window is formed from all usable runs and the disagreement is reported"
    echo "$WALKNOTE";;
  window)
    run "EP_SELECTED=$W/stage1_scan.txt $EP window \$(ls $O/s1w*_BH_chi0.9*_nl${NL}_id*_result.json $O/s1w*_NS_chi0.5*_nl${NL}_id*_result.json) | tee $W/stage1_window.txt";;
  stage2)
    window; SEG=$($PY -I $H/segment_duration.py $LO 25 4096 | grep '^SEGMENT_JSON ' | cut -d' ' -f2-)
    D=$($PY -c "import json,sys; print(json.loads(sys.argv[1])['duration'])" "$SEG"); FL=$($PY -c "import json,sys; print(json.loads(sys.argv[1])['f_low'])" "$SEG")
    echo "# stage-2 window $LO-$HI, duration $D s from $FL Hz"
    run "$EP prepare $RAWDIRS $W $T $D $FL $T2"
    run "$EP dmax $W $T2 $HI | tee $W/${T2}_dmax.txt"
    [ "${RUN:-0}" = 1 ] || echo "# the settings below are those of $T2/gates.json after the prepare command: '1 0' with gates, '0' without; D_max from ${T2}_dmax.txt"
    DM=$(dmaxv D_max)
    for g in $(gset); do for s in $S2_SEEDS; do for h in "${HYPS[@]}"; do set -- $h
      run "$CALENV EP_GATES=$g EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP pe $RAWDIRS $W $T2 $O $1 $2 $NL $NPOOL $s ${3:-}"
    done; done; done
    echo "# every run leaves <label>_walk_attempts/, <label>_walk_record.npz and <label>_walk_summary.json beside its result in $O: keep them with the result (the final decision recomputes the walk gate from them)"
    echo "# the analysis plan (fixed): the repeats of a hypothesis are consistent if the chi-square of their ln Z about the error-weighted mean (K-1 degrees of freedom) has p >= 0.01; a hypothesis whose repeats"
    echo "# are not consistent, or with a run whose largest log-likelihood is more than 1 below the best repeat while the best repeat has at least 10 % of its posterior weight above it, and both hypotheses"
    echo "# of a marginal verdict, get the extra seeds $S2_EXTRA ONCE (same EP_DMAX), to four runs per hypothesis; never more. If the verdict is still marginal it is reported as marginal; a hypothesis"
    echo "# still unresolved makes every verdict that uses it inconclusive. A PBH |chi| <= 0.9 run more than 1 below the stage-1 reference is replaced by a run with a new seed ($S2_REPL, at most twice);"
    echo "# with fewer than two valid runs the outcome is inconclusive (the final decision)."
    echo "$WALKNOTE"
    echo "# After extra seeds, replacements or repeats, run the edge step and then the checks step again (the checks step checks only the new results)";;
  dcheck)
    window; DC=$(dmaxv D_check)
    for g in $(gset); do for h in "${HYPS[@]}"; do set -- $h; s=${S2_SEEDS%% *}
      run "$CALENV EP_GATES=$g EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DC $EP pe $RAWDIRS $W $T2 $O $1 $2 $NL $NPOOL $s ${3:-}"
    done; done
    echo "$WALKNOTE";;
  edge)
    window; DM=$(dmaxv D_max)
    run "EP_MC_LO=$LO EP_MC_HI=$HI $EP edge \$(ls $O/${T2}_*_result.json | grep -v _dmax$(dmaxv D_check)_ | grep -v _chg- | grep -v -E '_nt(gauss_s[0-9]+|real_t[0-9]+|zero)_') | tee $EDGEF"
    if [ $T2 = s2 ]; then echo "# if EDGE_JSON says widen: run the steps stage2, edge, dcheck, checks and decide again with S2TAG=s2w (window doubled, tag s2w); that second stage is used"; fi;;
  checks)
    [ -f "$PCF" ] || { echo "ERROR: the post-check program $PCF is missing"; exit 1; }
    window; DM=$(dmaxv D_max); DC=$(dmaxv D_check)
    echo "# the calibration uncertainty is fitted in every run ($CALENV, the same for every step); each post check rebuilds the run with it, and the run identity proves the same envelopes"
    echo "# EP_CAL=envelope:DIR when the O4c envelopes are released with the data (nearest file per detector; LIGO R_true/R_model and Virgo hrec/htrue conventions; EP_ENVELOPES=DET=FILE"
    echo "# for files without a GPS number), otherwise o4 (the O4 fallback envelope per detector).: every check below, for the results at D_max AND at 2 x D_max (each decision reads the logs of"
    echo "# its own results): restricted (sensitivity column); gatecheck (glitch-gate loss, the analysis plan); rotation (the analysis plan samples); mbfull (the full-grid check of the multibanded likelihood and its"
    echo "# full-grid reweighting correction over all posterior samples, the analysis plan); specscale (spectra rescaled per band, the analysis plan); endsig_fmax1024 (band cut at 1024 Hz); for NS results also"
    echo "# kappa (its quadrupole line), endsig_cut0.8, endsig_cut1.2, endsig_taper0.10 and endsig_tidal6pn; runs repeated with a change get their full-grid check. Each check writes"
    echo "# post_<result>_<check>.json and .log; a check whose outputs are complete and current is skipped, so this step can be repeated after seeds are added"
    echo "# the logs of this step hold the share of the squared SNR inside the glitch gates (gatecheck) and the value for the rotation of the Earth (rotation)"
    if [ "${RUN:-0}" = 1 ]; then FL=$( { ls $O/${T2}_*_dmax${DM}_mc*_result.json $O/${T2}_*_dmax${DC}_mc*_result.json 2>/dev/null || true; } | grep -v -E '_nt(gauss_s[0-9]+|real_t[0-9]+|zero)_' || true)
    else FL="$O/${T2}_<label>_dmax${DM}_<...>_result.json $O/${T2}_<label>_dmax${DC}_<...>_result.json"; fi
    for f in $FL; do
      b=$(basename "$f" _result.json)
      case "$f" in
        *_chg-*) CL="mbfull";;
        *_NS_chi*) CL="restricted gatecheck rotation mbfull specscale endsig_fmax1024 kappa endsig_cut0.8 endsig_cut1.2 endsig_taper0.10 endsig_tidal6pn";;
        *) CL="restricted gatecheck rotation mbfull specscale endsig_fmax1024";;
      esac
      for c in $CL; do run "$CALENV $PC $c $f --rawdirs $RAWDIRS --work $W --table $NUC --out $W/post_${b}_$c --if-needed"; done
    done;;
  decide)
    window; DM=$(dmaxv D_max); DC=$(dmaxv D_check)
    for g in $(gset); do
      run "$CALENV EP_GATES=$g EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP check $W $T2 $RAWDIRS \$(ls $O/s1w*_BH_chi0.9*_nl${NL}_id*_result.json) | tee $W/${T2}_reference_gates$g.txt"
    done
    REF1=$([ -f $W/${T2}_reference_gates1.txt ] && grep '^CHECK_JSON ' $W/${T2}_reference_gates1.txt | cut -d' ' -f2- | $PY -c "import json,sys; print(json.load(sys.stdin)['stage2_BH0.9_lnL_at_stage1_ml_sample'])" || true)
    REF0=$([ -f $W/${T2}_reference_gates0.txt ] && grep '^CHECK_JSON ' $W/${T2}_reference_gates0.txt | cut -d' ' -f2- | $PY -c "import json,sys; print(json.load(sys.stdin)['stage2_BH0.9_lnL_at_stage1_ml_sample'])" || true)
    MAIN="ls $O/${T2}_*_dmax${DM}_*_result.json | grep -v -E '_nt(gauss_s[0-9]+|real_t[0-9]+|zero)_'"
    if [ "$(gset)" = "1 0" ]; then run "$EP decide EP_REF=$REF1 \$($MAIN | grep -v _chg- | grep -v _nogates_) | tee $W/${T2}_decision_gated.txt"; fi
    run "$EP decide EP_REF=$REF0 \$($MAIN | grep -v _chg- | grep _nogates_) | tee $W/${T2}_decision_ungated.txt"
    run "$FD EP_REF1=$REF1 EP_REF0=$REF0 EP_GATESFILE=$W/$T2/gates.json \$(ls $W/post_${T2}_*_dmax${DM}_*.log) -- \$($MAIN) | tee $W/${T2}_final_decision.txt"
    run "$FD --single-runs EP_GATESFILE=$W/$T2/gates.json \$(ls $W/post_${T2}_*_dmax${DC}_*.log) -- \$(ls $O/${T2}_*_dmax${DC}_*_result.json) | tee $W/${T2}_final_decision_dcheck.txt || true"
    echo "# a refusal (exit 2) of either decision path means no verdict: report the refusal and its reason";;
  rerun)
    : "${CHANGE:?set CHANGE=quadrupole|endsig_cut0.8|endsig_cut1.2|endsig_taper0.10|endsig_tidal6pn|endsig_fmax1024|specscale (and RHYP=\"NS 0.05\" or \"NS 0.5\" for an NS-only change)}"
    window; DM=$(dmaxv D_max)
    case $CHANGE in
      specscale|endsig_fmax1024) RH=("${HYPS[@]}");;
      quadrupole|endsig_cut0.8|endsig_cut1.2|endsig_taper0.10|endsig_tidal6pn) RH=("${RHYP:-NS 0.05} $NUC");;
      *) echo "ERROR: unknown CHANGE $CHANGE"; exit 1;;
    esac
    for g in ${GSET:-$(gset)}; do for s in $S2_SEEDS; do for h in "${RH[@]}"; do set -- $h
      run "$CALENV EP_CHANGE=$CHANGE EP_GATES=$g EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP pe $RAWDIRS $W $T2 $O $1 $2 $NL $NPOOL $s ${3:-}"
    done; done; done
    echo "$WALKNOTE"
    echo "# then run the checks step (it adds the full-grid check of these runs) and the decide step";;
  validate)
    wcheck
    echo "# the injection points are the maximum-likelihood points of the low-spin black-hole and NS fits (the candidate's own loudness); each signal is added to the data before the gates,"
    echo "# in the first clean off-source window that holds the longest first-stage segment; the first stage must select a window containing the injected chirp mass (valcheck)"
    fdneed; window; DM=$(dmaxv D_max)
    NG=$(gcount); VSELECT="grep -v _nogates_"; EPG=1
    if [ "$NG" = ungated ]; then VSELECT="grep _nogates_"; if [ "$(gset)" = "1 0" ]; then EPG=0; fi; fi
    DETS=$([ -f $W/$T2/segment.json ] && $PY -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['used']))" $W/$T2/segment.json || echo '<detectors>')
    SEGX=$([ -f $W/$T2/segment.json ] && $PY -c "import json,sys; s = json.load(open(sys.argv[1])); print('%d,%d' % (s['start'], s['start'] + s['dur']))" $W/$T2/segment.json || echo '<start,end>')
    DL1=$([ -f $W/stage1_windows.txt ] && awk '$1 == "WINDOW" {print $5}' $W/stage1_windows.txt | sort -n | tail -1 || echo '<longest first-stage duration>')
    run "$EP ntwindows $RAWDIRS $T $DL1 $DETS | tee $W/val_windows.txt"
    T0=$([ -f $W/val_windows.txt ] && awk '$1 == "NTWINDOW" {print $2; exit}' $W/val_windows.txt || echo '<t0>')
    TV=$(case "$T0$DL1" in *'<'*) echo '<t0 + D - 2 + fraction of T>';; *) awk -v a=$T0 -v b=$DL1 -v t=$T 'BEGIN{printf "%.6f", a + b - 2 + (t - int(t))}';; esac)
    for M in BH NS; do
      VP=$W/${T2}_val_mlpoint_$M.json
      run "$CALENV EP_MLPOINT_MODEL=$M EP_GATES=$EPG EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP mlpoint $RAWDIRS $W $T2 $VP \$(ls $O/${T2}_epf*_${M}_chi0.05*_dmax${DM}_mc*_result.json | grep -v _chg- | $VSELECT)"
      while read -r tag k lo hi D; do
        wsel "$k" || continue
        run "EP_PSD_EXCLUDE=$SEGX EP_INJ_PARAMS=$VP $EP prepare $RAWDIRS $W $TV $D 40 v${M}w$k"
        for s in $SCAN_SEEDS; do for h in "${S1HYPS[@]}"; do set -- $h; run "$CALENV EP_INJ_PARAMS=$VP EP_MC_LO=$lo EP_MC_HI=$hi $EP pe $RAWDIRS $W v${M}w$k $O $1 $2 $NLS $NPOOL $s ${3:-}"; done; done
      done < <([ -f $W/stage1_windows.txt ] && grep '^WINDOW ' $W/stage1_windows.txt || echo 'WINDOW <k> <lo> <hi> <D>')
      if [ -n "$WO" ]; then echo "# WINDOWS_ONLY is set ($WO): the scan of the validation and valcheck of the $M signal are left out, they need the fits of all windows; run the step again without WINDOWS_ONLY when every window has its fits"
      else
        run "EP_WINDOWS=$W/stage1_windows.txt $EP scan \$(ls $O/v${M}w*_inj${M}_*_nl${NLS}_id*_result.json) | tee $W/val_${M}_scan.txt"
        run "$EP valcheck $W/val_${M}_scan.txt $VP | tee $W/val_${M}_check.txt"
      fi
    done;;
  noisetest)
    echo "# only if OUTCOME reports a spin preference: the fixed injection point, the signal without noise, 99 Gaussian realisations, every usable real window, the statistic of Sec. II F"
    echo "# the runs of the gate setting that counts are used (the gated runs if both count); on a batch system let every noise run go to its end, so that no run is counted as not finished"
    fdneed; window; DM=$(dmaxv D_max); NTP=$W/${T2}_nt_mlpoint.json; S1=${S2_SEEDS%% *}
    NG=$(gcount); NTSELECT="grep -v _nogates_"; EPG=1
    if [ "$NG" = ungated ]; then NTSELECT="grep _nogates_"; if [ "$(gset)" = "1 0" ]; then EPG=0; fi; fi
    NTFILT="$PY -c 'import json,os,sys; w,e=sys.argv[1:3]; g=lambda f: os.path.join(w,os.path.basename(f).split(\"_nt\",1)[0],\"gates.json\"); [print(f) for f in sys.stdin.read().splitlines() if (\"_nogates_\" not in os.path.basename(f))==(e==\"1\" and os.path.exists(g(f)) and any(json.load(open(g(f))).values()))]' $W $EPG"
    D=$([ -f $W/$T2/segment.json ] && $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['dur'])" $W/$T2/segment.json || echo '<D>')
    FLW=$([ -f $W/$T2/segment.json ] && $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['flo'])" $W/$T2/segment.json || echo '<FLO>')
    DETS=$([ -f $W/$T2/segment.json ] && $PY -c "import json,sys; print(','.join(json.load(open(sys.argv[1]))['used']))" $W/$T2/segment.json || echo '<detectors>')
    SEGX=$([ -f $W/$T2/segment.json ] && $PY -c "import json,sys; s = json.load(open(sys.argv[1])); print('%d,%d' % (s['start'], s['start'] + s['dur']))" $W/$T2/segment.json || echo '<start,end>')
    OBS=$(obsval $NG)
    if [ "${RUN:-0}" = 1 ] && ! [[ "$OBS" =~ ^[-+]?[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$ ]]; then echo "ERROR: no numeric observed spin statistic of the $NG runs in $W/${T2}_final_decision.txt" >&2; exit 2; fi
    run "$CALENV EP_GATES=$EPG EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP mlpoint $RAWDIRS $W $T2 $NTP \$(ls $O/${T2}_epf*_BH_chi0.05*_dmax${DM}_mc*_result.json | grep -v _chg- | $NTSELECT)"
    for c in 0.9 0.05; do run "$CALENV EP_NT_MODE=zero EP_NT_PARAMS=$NTP EP_GATES=$EPG EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP pe $RAWDIRS $W $T2 $O BH $c $NL $NPOOL $S1"; done
    for s in $(seq 1 99); do for c in 0.9 0.05; do
      run "$CALENV EP_NT_MODE=gauss EP_NT_SEED=$s EP_NT_PARAMS=$NTP EP_GATES=$EPG EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP pe $RAWDIRS $W $T2 $O BH $c $NL $NPOOL $S1"
    done; done
    run "$EP ntwindows $RAWDIRS $T $D $DETS | tee $W/${T2}_ntwindows.txt"
    for t0 in $([ -f $W/${T2}_ntwindows.txt ] && awk '$1 == "NTWINDOW" {print $2}' $W/${T2}_ntwindows.txt || echo '<t0>'); do
      ET=$(case "$t0$D" in *'<'*) echo '<t0 + D - 2 + fraction of T>';; *) awk -v a=$t0 -v b=$D -v t=$T 'BEGIN{printf "%.6f", a + b - 2 + (t - int(t))}';; esac)
      run "EP_PSD_EXCLUDE=$SEGX EP_NT_MODE=real EP_NT_PARAMS=$NTP $EP prepare $RAWDIRS $W $ET $D $FLW ntw$t0"
      for c in 0.9 0.05; do run "$CALENV EP_NT_MODE=real EP_NT_PARAMS=$NTP EP_GATES=$EPG EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP pe $RAWDIRS $W ntw$t0 $O BH $c $NL $NPOOL $S1"; done
    done
    run "$EP ntrepeats \$(ls $O/*_nt*_epf*_result.json | $NTFILT) | tee $W/${T2}_ntrepeats.txt"
    while read -r _ key kind r c s; do
      if [ "$kind" = gauss ]; then run "$CALENV EP_NT_MODE=gauss EP_NT_SEED=$r EP_NT_PARAMS=$NTP EP_GATES=$EPG EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP pe $RAWDIRS $W $T2 $O BH $c $NL $NPOOL $s"
      elif [ "$kind" = zero ]; then run "$CALENV EP_NT_MODE=zero EP_NT_PARAMS=$NTP EP_GATES=$EPG EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP pe $RAWDIRS $W $T2 $O BH $c $NL $NPOOL $s"
      elif [ "$kind" = real ]; then run "$CALENV EP_NT_MODE=real EP_NT_PARAMS=$NTP EP_GATES=$EPG EP_MC_LO=$LO EP_MC_HI=$HI EP_DMAX=$DM $EP pe $RAWDIRS $W ntw$r $O BH $c $NL $NPOOL $s"
      else echo "ERROR: unknown NTREPEAT kind '$kind' in $W/${T2}_ntrepeats.txt" >&2; exit 2; fi
    done < <([ -f $W/${T2}_ntrepeats.txt ] && grep '^NTREPEAT ' $W/${T2}_ntrepeats.txt || true)
    run "$EP ntstat $OBS \$(ls $O/*_nt*_epf*_result.json | $NTFILT)"
    echo "# report c of the 99 Gaussian realisations and the m unresolved ones (counted both ways): p_MC from (c+1)/100 to (c+m+1)/100, quoted at its largest end, the one-sided 95 % upper limit with c+m exceedances, and the real windows separately; no Gaussian sigma, no 'minus 2' threshold";;
  *) sed -n 2,49p "$0"; exit 1;;
esac
