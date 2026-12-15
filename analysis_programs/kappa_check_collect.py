"""Quadrupole (kappa) check of the decision map, step 3: collects the 66 outputs (42 reused from 10 Dec, 24 computed on 15 Dec) into one line
per Table IV comparison: the change of ln B (sign +1 for ln B(NS/PBH), -1 for the PBH-signal comparisons stored as ln B(PBH/NS)), its error,
the effective sample size, the validity (rebuilt likelihood equal to the stored one, factor-2 check passed, effective sample size at least 100)
and the verdict class before and after (strong if ln B lies beyond +3 or -3 by more than twice its error, marginal if +3 or -3 lies within twice
the error, inconclusive otherwise). Writes kappa_table4_cells.csv and kappa_table4_summary.json (never overwritten).
Usage: python -I -B kappa_check_collect.py SELECTION_JSON NEWDIR OUTDIR
"""
import sys, os, json, csv, math, hashlib
def sha(p): return hashlib.sha256(open(p, 'rb').read()).hexdigest()
def vclass(lnb, err):
    if lnb - 2*err > 3: return 'strong NS'
    if lnb + 2*err < -3: return 'strong PBH'
    if abs(lnb - 3) <= 2*err or abs(lnb + 3) <= 2*err: return 'marginal'
    return 'inconclusive'
def word(lnb):
    a = abs(lnb); w = 'bare mention' if a < 1 else 'positive' if a < 3 else 'strong' if a < 5 else 'very strong'
    return w + (' (NS)' if lnb > 0 else ' (PBH)')
sel_p, newdir, outdir = sys.argv[1], sys.argv[2], sys.argv[3]
S = json.load(open(sel_p)); rows = []; problems = []
for r in S['runs']:
    if r['decision'] == 'REUSE':
        p = r['old_output']
        if sha(p) != r['old_output_sha256']: problems.append('%s: 10 Dec output changed since selection' % r['run_id'])
        src = 'reused 10 Dec (kappa_check_one_run_reused_outputs)'
    else:
        p = os.path.join(newdir, 'kappa_' + r['label'] + '.json'); src = 'computed 15 Dec (kappa_check_one_run)'
    if not os.path.exists(p): problems.append('%s: output missing %s' % (r['run_id'], p)); J = None
    else:
        J = json.load(open(p))
        if J['run_id'] != r['run_id'] or J['result_sha256'] != r['result_sha256']: problems.append('%s: output %s belongs to another run or result' % (r['run_id'], p)); J = None
    for c in r['comparisons']:
        row = dict(pair=c['pair'], injection=c['inj'], injected_eos_row=c['inj_row'], recovery_numerator=c['rec'], recovery_denominator=c['rec_den'], orientation='ln B(%s/%s)' % (c['rec'], c['rec_den']),
                   sign=c['sign'], lnB=c['lnB'], lnB_err=c['err'], ns_run_id=r['run_id'], ns_code=r['code'], ns_result_sha256=r['result_sha256'], source=src, output=p)
        if J is None:
            row.update(valid=False, validity='missing'); rows.append(row); continue
        o = J['output']; d = c['sign']*o['delta_ln_z']; de = o['delta_ln_z_err']; ok_rb = o['fit_minus_stored_max_abs'] < 1e-6; ok_s2 = o['scale2_check']['lnl'] != o['scale2_check']['lnl_scale2']; ok_ess = o['ess'] >= 100
        valid = ok_rb and ok_s2 and ok_ess
        lnb2 = c['lnB'] + d; err2 = math.hypot(c['err'], de); sg = c['sign']
        b_ns, b2_ns = sg*c['lnB'], sg*lnb2
        row.update(delta_lnZ_NS=o['delta_ln_z'], delta_lnB=d, delta_lnB_err=de, ess=o['ess'], nsamples=o['nkappa'], share_lambda_above_1e8=o['share_lambda_above_1e8'],
                   fit_minus_stored_max_abs=o['fit_minus_stored_max_abs'], scale2_ok=ok_s2, valid=valid,
                   validity='valid' if valid else 'NOT valid (%s)' % ', '.join(x for x, ok in (('rebuild check', ok_rb), ('scale-2 check', ok_s2), ('ESS < 100', ok_ess)) if not ok),
                   lnB_reweighted=lnb2, lnB_reweighted_err=err2, class_before=vclass(b_ns, c['err']), class_after=vclass(b2_ns, err2), class_after_same_err=vclass(b2_ns, c['err']),
                   wording_before=word(b_ns), wording_after=word(b2_ns), lnB_2dp_before='%.2f' % c['lnB'], lnB_2dp_after='%.2f' % lnb2,
                   dlnl_mean=o['dlnl_mean'], dlnl_sd=o['dlnl_sd'], dlnl_min=o['dlnl_min'], dlnl_max=o['dlnl_max'], ratio_file_sha256=o['ratio_file_sha256'], tool=J['script'], tool_sha256=J['script_sha256'])
        rows.append(row)
order = {'median': 0, 'pct5': 1, 'pct95': 2, 'ext': 3, 'pct50': 4, '-': 5}
rows.sort(key=lambda x: (float(x['pair'].split('+')[0]), float(x['pair'].split('+')[1]), order.get(x['injected_eos_row'], 9), x['recovery_numerator']))
os.makedirs(outdir, exist_ok=True)
keys = ['pair', 'injection', 'injected_eos_row', 'recovery_numerator', 'recovery_denominator', 'orientation', 'lnB', 'lnB_err', 'delta_lnB', 'delta_lnB_err', 'ess', 'valid', 'validity',
        'lnB_reweighted', 'lnB_reweighted_err', 'class_before', 'class_after', 'class_after_same_err', 'wording_before', 'wording_after', 'lnB_2dp_before', 'lnB_2dp_after',
        'share_lambda_above_1e8', 'fit_minus_stored_max_abs', 'nsamples', 'delta_lnZ_NS', 'sign', 'dlnl_mean', 'dlnl_sd', 'dlnl_min', 'dlnl_max', 'ns_run_id', 'ns_code', 'ns_result_sha256', 'source', 'output',
        'ratio_file_sha256', 'tool', 'tool_sha256', 'scale2_ok']
with open(os.path.join(outdir, 'kappa_table4_cells.csv'), 'x', newline='') as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore'); w.writeheader(); [w.writerow(x) for x in rows]
ok = [x for x in rows if x.get('valid')]; have = [x for x in rows if 'delta_lnB' in x]
big = max(have, key=lambda x: abs(x['delta_lnB'])) if have else None
bigz = max(have, key=lambda x: abs(x['delta_lnB'])/x['lnB_err']) if have else None
summ = dict(tool='kappa_check_collect.py', tool_sha256=sha(os.path.abspath(__file__)), selection=os.path.abspath(sel_p), selection_sha256=sha(sel_p), n_cells=len(rows), n_valid=len(ok),
            n_invalid=len(rows) - len(ok), invalid=[(x['pair'], x['injected_eos_row'], x['recovery_numerator'], x.get('validity')) for x in rows if not x.get('valid')], problems=problems,
            n_reused=sum(x['source'].startswith('reused') for x in rows), n_computed=sum(x['source'].startswith('computed') for x in rows),
            max_abs_delta_lnB=dict(value=big['delta_lnB'], err=big['delta_lnB_err'], cell=[big['pair'], big['injected_eos_row'], big['recovery_numerator']], ess=big['ess']) if big else None,
            max_abs_delta_over_lnB_err=dict(value=abs(bigz['delta_lnB'])/bigz['lnB_err'], cell=[bigz['pair'], bigz['injected_eos_row'], bigz['recovery_numerator']]) if bigz else None,
            min_ess=min(x['ess'] for x in have) if have else None, max_share_lambda_above_1e8=max(x['share_lambda_above_1e8'] for x in have) if have else None,
            class_changes=[(x['pair'], x['injected_eos_row'], x['recovery_numerator'], x['class_before'], x['class_after'], x['class_after_same_err']) for x in have if x['class_before'] != x['class_after'] or x['class_before'] != x['class_after_same_err']],
            wording_changes=[(x['pair'], x['injected_eos_row'], x['recovery_numerator'], x['wording_before'], x['wording_after']) for x in have if x['wording_before'] != x['wording_after']],
            rounded_value_changes=[(x['pair'], x['injected_eos_row'], x['recovery_numerator'], x['lnB_2dp_before'], x['lnB_2dp_after']) for x in have if x['lnB_2dp_before'] != x['lnB_2dp_after']],
            rows=rows)
with open(os.path.join(outdir, 'kappa_table4_summary.json'), 'x') as f: json.dump(summ, f, indent=1, default=float)
print('cells %d, valid %d, invalid %d, problems %d; reused %d, computed %d' % (len(rows), len(ok), len(rows) - len(ok), len(problems), summ['n_reused'], summ['n_computed']))
if big: print('largest |Delta ln B| = %.4f +- %.4f at %s (ESS %.0f); largest |Delta|/err = %.3f at %s; min ESS %.1f; max share Lambda > 1e8 %.3f'
              % (abs(big['delta_lnB']), big['delta_lnB_err'], summ['max_abs_delta_lnB']['cell'], big['ess'], summ['max_abs_delta_over_lnB_err']['value'], summ['max_abs_delta_over_lnB_err']['cell'], summ['min_ess'], summ['max_share_lambda_above_1e8']))
print('class changes: %s' % (summ['class_changes'] or 'none')); print('wording changes: %s' % (summ['wording_changes'] or 'none')); print('rounded (2 dp) changes: %d' % len(summ['rounded_value_changes']))
for p in problems: print('PROBLEM', p)
