#!/bin/bash
# Final build of Table IV, Table V and Figures 1 and 2 from the finished runs, in the order used for the paper:
# collector run 1, the restricted-prior column (validation, by-run summary, counts), collector run 2, the two tables and the two figures.
# Paths are those of the analysis folder (ANALYSIS_ROOT); every program is pinned by the sha256 of the file that ran (work list AS_RUN_SHA256.txt).
set -u
R=ANALYSIS_ROOT/analysis
RR=$R; E=$RR/work; C=$RR/codes/collector; RC=$RR/codes/restricted
PY=python3.11
B=$E/final_build_20261215_v3
DESIGN=$RR/figures/design_record.json
T1=$RR/figures/table4_decision_map.py
T4REF=$E/table_build_20261215/t4_v16rb
RBV3=$R/restricted_prior_lines_noise_maps
T4SUM=$R/restricted_inputs_t4_v1/summary_20261215_112606/restricted_prior_decision_map.json
CM=$E/checks/byrun_tests_20261215_v1/rbv3_C0_B_C/restricted_prior_counts_margins.py
SDLIST=$E/checks/dryrun_092653/sim_dirs.txt
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg NUMPY_MADVISE_HUGEPAGE=0
for v in $(env | grep -o '^\(GWSS\|SSM\|BILBY\)_[A-Za-z0-9_]*'); do unset "$v"; done

[ -e "$B" ] && { echo "REFUSED: $B exists (new folder only)"; exit 2; }
if systemctl --user is-active --quiet gwss_q_B_mbrep_v1_20261215; then echo "REFUSED: the repeat's queue is still active"; exit 2; fi
mkdir -p "$B"/run1 "$B"/run2 "$B"/byrun "$B"/tables "$B"/figures "$B"/ssm "$B"/nt "$B"/logs
LOG=$B/BUILD_LOG.txt
say() { echo "$(date '+%F %T') $*" | tee -a "$LOG"; }
gate() {   # wait for load1 <= 18 and MemAvailable >= 12 GiB (at most 30 min), then go
  local t0=$(date +%s)
  while true; do
    local l=$(cut -d' ' -f1 /proc/loadavg); local m=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    if awk -v l="$l" -v m="$m" 'BEGIN{exit !(l <= 18 && m >= 12)}'; then say "gate ok (load1 $l, MemAvailable $m GiB): $1"; return 0; fi
    [ $(( $(date +%s) - t0 )) -gt 1800 ] && { say "STOP: gate not met for 30 min before $1"; exit 4; }
    sleep 30
  done
}
run() {   # run one heavy step in a MemoryHigh=4G scope at nice 19; $1 = name, rest = command
  local name=$1; shift; gate "$name"
  systemd-run --user --scope -q -p MemoryHigh=4G nice -n 19 "$@" > "$B/logs/$name.out" 2>&1
  local rc=$?
  say "$name rc $rc"; return $rc
}

say "FINAL BUILD START (folder $B)"
while read -r sha f; do
  got=$(sha256sum "$f" | cut -d' ' -f1)
  [ "$got" = "$sha" ] || { say "STOP: $f has sha256 $got, pinned $sha"; exit 5; }
  echo "$sha  $f" >> "$B/PINNED_INPUTS.sha256"
done <<EOF
8f42c4e98536ca0f0cbab0c1b2ab285a9a17d250cbe18c85f327de98292f800f $C/collect_results.py
376c51dce928dc18e710cfbab992be3622309242b56dd70253da8e5161e3b5f9 $C/paper_design.py
44c4750abe37a6a9cd10429d097c2dae73cbecb3b80946c4dddd1b9a89e33c0c $C/table5_noise_maps.py
5004d98456aa1c5a8142ee69f051b081c46ff39bcd1b5a2e6f2048dd4a17fd7b $C/figure2_noise_maps_earlier.py
1c210e27897f8aa0a96942c63a5c064d26adc04b29c746f7996d0fe39b284dc7 $C/figure1_decision_map_earlier.py
80c924622e22f8c95e685bb670aa80d4f6e624720beb683d87c608b2fc94af10 $RC/restricted_prior_table5.py
ad5c2f351793bfdebb71426ceb5e3f11b5a6c32d85260ab1c6a3a5b7f2652c91 $RC/restricted_prior_lines_noise_maps.py
292326e590ff2d82e304c2c4e1c30532ae7b4c76042e464507789c3ced426752 $RC/restricted_prior_validate_inputs.py
62849da39d831f3cfa7a57431bc213217df81b641e5c8568989c194488ca4e85 $T1
f72c26c64dc254224cf2e43007ef0a67e1dc935005223e882dda03045087297e $DESIGN
c97ebefbbd2d63fb6d12d60620c2915dde6fb4f1e10ccded55450c3d8011becb $E/multibanded_repeat/multibanded_replacement.json
d8b61b5fabe739c4d6bc46c57433d5240f116cfb5b0f9a99e7c8075720ccd503 $CM
EOF
sha256sum "$SDLIST" "$T4SUM" "$RBV3/posterior_lines.jsonl" >> "$B/PINNED_INPUTS.sha256"
SD=$(tr '\n' ' ' < "$SDLIST")
COMMON=(--sim-dir $SD --ssm-dir "$B/ssm" --nt-dir "$B/nt" --rb-reweight-dir "$E/rb_reference_check/out" --expected-seeds 1-4,17-20 --nt-gauss-seeds 1-50)

"$PY" -I -B "$RC/restricted_prior_table5.py" empty "$B/run1/restricted_empty.json" > "$B/logs/empty.out" 2>&1; rc=$?
say "empty rc $rc"; [ $rc -eq 0 ] || exit 10
cd "$RR" || exit 11
run collector_run1 "$PY" -I "$C/collect_results.py" "$B/run1/tidy_run1.json" "${COMMON[@]}" --restricted "$B/run1/restricted_empty.json"; rc=$?
[ $rc -eq 0 ] || [ $rc -eq 3 ] || { say "STOP: collector run 1 rc $rc"; exit 12; }
[ -s "$B/run1/tidy_run1.json" ] || { say "STOP: no tidy file from run 1"; exit 12; }
grep -E "^Table IV|RB REFERENCE CHECK|TABLE V REPLACEMENT|Table V row 0.5\+0.3 PBH" "$B/logs/collector_run1.out" | cut -c1-300 | tee -a "$LOG"

USED=$("$PY" -I -c "
import json,sys; T=json.load(open(sys.argv[1])); reps=(T.get('noise_maps_rb') or {}).get('replacements') or []
u=[r for r in reps if r.get('used') is True]; print('used' if u else 'not used'); print(json.dumps(reps)[:600], file=sys.stderr)" "$B/run1/tidy_run1.json" 2>>"$LOG")
say "repeat 656dcec0d9cb: $USED (collector run 1)"
LINES=("$RBV3/posterior_lines.jsonl"); VAL=(--rb-dir "$RBV3")
if [ "$USED" = "used" ]; then
  RD=$(ls -d "$R"/runs_main/out/*_id656dcec0d9cb | head -1)
  mkdir -p "$B/mbrep"
  ( export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; run mbrep_post_v5 "$PY" -I -B "$RC/restricted_prior_lines_noise_maps.py" "$RD" "$R/runs_main/root" "$B/mbrep/posterior_lines.jsonl" ); rc=$?
  [ $rc -eq 0 ] || { say "STOP: the repeat's own posterior line failed (rc $rc)"; exit 20; }
  "$PY" -I -c "
import json,sys; L=[json.loads(x) for x in open(sys.argv[1]) if x.strip()]
assert len(L)==1, len(L); l=L[0]
assert l['run_id']=='656dcec0d9cb' and l['check_ok'] is True and l['snr_likelihood']=='MBGravitationalWaveTransient' and l['weight_likelihood']=='MBGravitationalWaveTransient', l
print('repeat line ok: check_max_absdiff %.2e, n_used %d' % (l['check_max_absdiff'], l['n_used']))" "$B/mbrep/posterior_lines.jsonl" >> "$LOG" 2>&1 || { say "STOP: the repeat's line is not as required"; exit 21; }
  LINES+=("$B/mbrep/posterior_lines.jsonl"); VAL+=(--rb-dir "$B/mbrep")
fi

"$PY" -I "$RC/restricted_prior_validate_inputs.py" "${VAL[@]}" --t4-summary "$T4SUM" --out "$B/validate_final_inputs.json" > "$B/logs/validate.out" 2>&1; rc=$?
say "restricted_prior_validate_inputs rc $rc"; tail -n 12 "$B/logs/validate.out" >> "$LOG"; [ $rc -eq 0 ] || exit 30

run builder_v3 "$PY" -I -B "$RC/restricted_prior_table5.py" --collector-out "$B/run1/tidy_run1.json" --lines "${LINES[@]}" --priors "$RBV3/priors" --outdir "$B/byrun"; rc=$?
[ $rc -eq 0 ] || { say "STOP: builder v3 rc $rc"; exit 40; }
SUM=$B/byrun/restricted_prior_table5.json; [ -s "$SUM" ] || { say "STOP: no by-run summary"; exit 41; }
"$PY" -I -c "
import json,sys; d=json.load(open(sys.argv[1])); rows=d['rows']
bad=[(r['pair'],r['signal'],r.get('byrun',{}).get('selected_runs_check')) for r in rows if not str(r.get('byrun',{}).get('selected_runs_check','')).startswith('agrees')]
print('by-run rows %d; selected_runs check agrees in every row: %s' % (len(rows), not bad)); [print('NOT AGREES', b) for b in bad]
sys.exit(1 if bad or len(rows) != 10 else 0)" "$SUM" >> "$LOG" 2>&1 || { say "STOP: a by-run row is absent or does not agree"; exit 43; }
if [ "$USED" = "used" ]; then grep -q "designated multibanded replacement used: run 656dcec0d9cb" "$B/logs/builder_v3.out" && say "builder: replacement used line present" || { say "STOP: the builder did not use the repeat"; exit 44; }; NEXP=80; else NEXP=74; fi
"$PY" -I -B "$CM" "$SUM" > "$B/byrun/counts_margins.txt" 2>&1; rc=$?; say "counts_margins rc $rc"; cat "$B/byrun/counts_margins.txt" >> "$LOG"; [ $rc -eq 0 ] || exit 42
grep -q "^counted realisations $NEXP;" "$B/byrun/counts_margins.txt" && say "counted realisations $NEXP as required" || { say "STOP: counted realisations not $NEXP"; exit 45; }

run collector_run2 "$PY" -I "$C/collect_results.py" "$B/run2/tidy_final.json" "${COMMON[@]}" --restricted "$SUM"; rc=$?
[ $rc -eq 0 ] || [ $rc -eq 3 ] || { say "STOP: collector run 2 rc $rc"; exit 50; }
grep -E "^Table IV|RB REFERENCE CHECK|TABLE V REPLACEMENT|Table V row 0.5\+0.3 PBH|restricted" "$B/logs/collector_run2.out" | head -8 | cut -c1-300 | tee -a "$LOG"
"$PY" -I -c "
import json,sys,hashlib
T=json.load(open(sys.argv[1])); S=sys.argv[2]; RBV3=sys.argv[3]; inp=T['inputs']
sha=hashlib.sha256(open(S,'rb').read()).hexdigest(); d=json.load(open(S))
ok1 = inp.get('restricted_summary') == S and inp.get('restricted_summary_sha256') == sha
cs=d.get('code_sha256',{}); ok2 = cs.get('restricted_prior_table5.py','').startswith('80c92462') and cs.get('restricted_prior_lines_noise_maps.py','').startswith('ad5c2f35')
lines=list((d.get('inputs') or {}).get('lines') or {}); ok3 = any(l.startswith(RBV3) for l in lines)
rows=T['noise_maps']; tb=[(r['pair'],r['signal'],r.get('restricted_problem')) for r in rows if r.get('n_counted',0)>=2 and (r.get('restricted') is None or r.get('restricted_problem'))]
print('tidy records this summary (path+sha256): %s; summary from builder v3 + noisemap v5: %s; lines from %s: %s; lines files: %s' % (ok1, ok2, RBV3, ok3, lines))
print('noise-map rows %d; rows with >= 2 realisations whose restricted value does not tie back: %s' % (len(rows), tb or 'none'))
sys.exit(0 if ok1 and ok2 and ok3 and not tb and len(rows)==10 else 1)" "$B/run2/tidy_final.json" "$SUM" "$RBV3" >> "$LOG" 2>&1 || { say "STOP: provenance or tie-back check of the final tidy file failed"; exit 51; }
say "provenance and tie-back of the restricted column: ok"

cd "$B/tables" || exit 60
"$PY" -I -B "$T1" "$B/run2/tidy_final.json" "$B/tables/TABLE_IV_final" > "$B/logs/table_IV.out" 2>&1; rc=$?; say "Table IV rc $rc"; [ $rc -eq 0 ] || exit 61
cmp -s "$B/tables/TABLE_IV_final.tex" "$T4REF/TABLE_IV_v16rb_20261215.tex" && say "Table IV .tex byte-identical to the 12:15 build" || { say "STOP: Table IV .tex differs from the 12:15 build"; exit 62; }
cmp -s <(tail -n +2 "$B/tables/TABLE_IV_final.md") <(tail -n +2 "$T4REF/TABLE_IV_v16rb_20261215.md") && say "Table IV .md identical to the 12:15 build from line 2 on" || { say "STOP: Table IV .md differs from the 12:15 build"; exit 62; }
"$PY" -I -B "$C/table5_noise_maps.py" "$B/run2/tidy_final.json" "$B/tables/TABLE_V_final" "$DESIGN" > "$B/logs/table_V.out" 2>&1; rc=$?; say "Table V rc $rc"; [ $rc -eq 0 ] || exit 63
cd "$B/figures" || exit 64
"$PY" -I -B "$C/figure2_noise_maps_earlier.py" "$B/run2/tidy_final.json" "$B/figures/fig_noise_final" "$DESIGN" > "$B/logs/fig_noise.out" 2>&1; rc=$?; say "noise-map figure rc $rc"; [ $rc -eq 0 ] || exit 65
"$PY" -I -B "$C/figure1_decision_map_earlier.py" "$B/run2/tidy_final.json" "$B/figures/fig_decision_map_final" "$DESIGN" > "$B/logs/fig_decision_map.out" 2>&1; rc=$?; say "decision-map figure rc $rc"; [ $rc -eq 0 ] || exit 66

( cd "$B" && find run1 run2 byrun tables figures mbrep validate_final_inputs.json -type f 2>/dev/null | sort | xargs sha256sum ) > "$B/OUTPUTS.sha256"
say "FINAL BUILD END rc 0 ($(wc -l < "$B/OUTPUTS.sha256") output files listed in OUTPUTS.sha256)"
exit 0
