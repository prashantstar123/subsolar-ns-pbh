"""Final verdict of the S251112cm plan from the second-stage results and the logs of their post checks.

Run by run_s251112cm.sh (step decide). All evidence numbers come from evidence_combine.py through event_protocol.py,
with all its input checks; a refusal stops the program with exit status 2 and no verdict. The walk test of every run is
recomputed from the walk records beside its result, and a run that fails it is left out.
Per hypothesis: the combined ln Z of its runs (two seeds, at most four). A hypothesis is unresolved if its repeats are
not consistent (chi-square test, p < 0.01), if a run's largest log-likelihood lies more than 1 below the best run while
the best run has at least 10 % of its posterior weight above it, or if the nested-prior identity test of
nested_identity.py flags it; every verdict that uses it is then inconclusive, as with fewer than two valid runs.
Pair verdicts: strong if ln B +- 2 errors lies beyond +-3, marginal if that interval contains +3 or -3, otherwise
inconclusive. The outcome is set by the decisive pair NS (|chi| <= 0.05) against BH (|chi| <= 0.05) and by the spin
test: if BH (|chi| <= 0.9) is strong against both low-spin hypotheses, neither describes the data and the noise test
follows.
Checks, read from the logs of post_checks.py: spectrum rescaling, Earth rotation, quadrupole, the signal-end changes,
the BH spin prior restricted to 0.05 by reweighting, and the full-grid comparison of the multibanded likelihood (at
least 200 points; a run that fails it is corrected by its full-grid reweighting). A missing or not valid check makes
the verdict inconclusive, unless runs repeated with that change replace the reweighting. When valid checks change the
class of a verdict, the weakest verdict is reported if all favour the same side, otherwise the verdict is
inconclusive. The verdict must hold with and without the glitch gates; if the gates remove more than 1 % of the
signal's squared SNR, only the runs without gates count. With EP_REF1 and EP_REF0 (the stage-1 references with and
without the gates), a BH |chi| <= 0.9 run more than 1 below its reference is not valid.
Usage: python final_decision.py [--single-runs] [EP_REF1=<v>] [EP_REF0=<v>] [EP_GATESFILE=<gates.json>]
       [CHECK_LOG ... --] RESULT_JSON [RESULT_JSON ...]
  --single-runs   only for the check at 2 x D_max (one seed per hypothesis; refused together with EP_REF1/EP_REF0)
  EP_GATESFILE    the gates.json of the second-stage segment (required with the references)
  --fixture-mode, --walk-gate-test, --checks-gate-test   test modes on saved fixtures; every output line says so
Prints one line per hypothesis and pair, the OUTCOME line and DECISION_JSON.
"""
import sys, os, re, json, math, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import event_protocol as EP
NI_FILE, NI_SHA256 = 'nested_identity.py', '02cb2a361d5f3a8604b92d733e395c386ed489fcf8bc0e578a6eec37e240c233'
def _ni():
    import importlib.util
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), NI_FILE)
    if not os.path.exists(p) or EP._sha256(p) != NI_SHA256: EP.refuse('%s is missing or does not have the pinned sha256 %s' % (p, NI_SHA256))
    spec = importlib.util.spec_from_file_location('nested_identity', p); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
_FLAGS = ('--fixture-mode', '--single-runs', '--walk-gate-test', '--checks-gate-test')
a = sys.argv[1:]; FIXTURE = '--fixture-mode' in a; SINGLE = '--single-runs' in a; WGTEST = '--walk-gate-test' in a; CHTEST = '--checks-gate-test' in a; a = [x for x in a if x not in _FLAGS]; FX = ' [FIXTURE MODE]' if FIXTURE else ''
GF = [x for x in a if x.startswith('EP_GATESFILE=')]; a = [x for x in a if not x.startswith('EP_GATESFILE=')]
if len(GF) > 1: EP.refuse('EP_GATESFILE given more than once')
GATESFILE = GF[0].split('=', 1)[1] if GF else None; GATES = None
if GATESFILE is not None:
    try: GATES = {k: v for k, v in json.load(open(GATESFILE)).items() if v}
    except (OSError, ValueError, AttributeError) as e: EP.refuse('gate list %s cannot be read (%s)' % (GATESFILE, e))
REFS, REFMODE = {}, False
for x in [y for y in a if y.startswith('EP_REF1=') or y.startswith('EP_REF0=')]:
    REFMODE = True; a.remove(x); val = x.split('=', 1)[1].strip()
    try: REFS[x.startswith('EP_REF1=')] = float(val) if val else None
    except ValueError: EP.refuse('%s is not a number' % x)
if '--' in a: k = a.index('--'); logs, files = a[:k], a[k + 1:]
else: logs, files = [], a
NUM = r'([-+]?(?:inf|nan|[0-9]+(?:\.[0-9]*)?(?:[eE][-+]?[0-9]+)?|\.[0-9]+(?:[eE][-+]?[0-9]+)?))'
RE_BIND = re.compile(r' \| run (\S+) result sha256 ([0-9a-f]{64})\s*$')
RE_SPEC = re.compile(r'RESULT specscale (\S+): .*delta ln Z = %s \+- %s, ess %s, largest weight %s, halves %s -> (VALID|NOT VALID)' % ((NUM,) * 5))
RE_ROT = re.compile(r'RESULT rotation (\S+): .*\| Delta ln Z = ln E\[exp\(dlnL\)\] = %s \+- %s \| grid doubled %s \(change %s\) \| ess %s, largest weight %s, halves %s -> (VALID|NOT VALID)' % ((NUM,) * 7))
RE_QUAD = re.compile(r'RESULT quadrupole (\S+): .*delta ln Z = %s \+- %s, ess %s, largest weight %s, halves %s -> (VALID|NOT VALID)' % ((NUM,) * 5))
RE_MB = re.compile(r'RESULT mbfull (\S+): n (\d+), largest \|dlnL\| %s, mean \|dlnL\| %s, mean dlnL %s -> (PASS|FAIL)' % ((NUM,) * 3))
RE_FG = re.compile(r'RESULT fullgrid (\S+): n (\d+) \| delta ln Z = %s \+- %s, ess %s, largest weight %s, halves %s -> (VALID|NOT VALID)' % ((NUM,) * 5))
RE_GL = re.compile(r'RESULT gate check network (\S+): .*\| glitch-gate loss of the signal %s' % NUM)
RE_RES = re.compile(r'RESULT restricted (\S+): rho_th 6: posterior fraction \S+, prior fraction \S+ \((\d+) of (\d+)\) -> ln Z_res - ln Z = %s' % NUM)
RE_KAP = re.compile(r'RESULT kappa (\S+): .* Delta ln Z = %s \+- %s' % (NUM, NUM))
RE_ES = re.compile(r'RESULT (endsig_cut0\.8|endsig_cut1\.2|endsig_taper0\.10|endsig_tidal6pn|endsig_fmax1024) (\S+): n (\d+) \| delta ln Z = %s \+- %s, ess %s, largest weight %s, halves %s -> (VALID|NOT VALID)' % ((NUM,) * 5))
RE_ROTMB = re.compile(r'RESULT rotation_mb (\S+): n (\d+) \| delta ln Z = %s \+- %s, ess %s, largest weight %s, halves %s, grid doubling change %s -> (VALID|NOT VALID)' % ((NUM,) * 6))
RE_RESNC = re.compile(r'RESULT restricted (\S+): rho_th 6: .* -> ln Z_res - ln Z = not computable')
CHECKS = ('specscale', 'rotation', 'rotation_mb', 'quadrupole', 'mbfull', 'fullgrid', 'gateloss', 'endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn', 'endsig_fmax1024')
ENT = {c: {} for c in CHECKS + ('restricted', 'kappa')}; CONF = {c: set() for c in ENT}; ENTSRC = {}
def _fl(s):
    try: return float(s)
    except (TypeError, ValueError): return float('nan')
def _put(c, lab, e):
    if lab not in ENT[c]: ENT[c][lab] = e
    elif json.dumps(ENT[c][lab], sort_keys=True) != json.dumps(e, sort_keys=True): CONF[c].add(lab)
for lg in logs:
    for l in open(lg, errors='replace'):
        l = l.rstrip('\n'); mb = RE_BIND.search(l); bd = dict(run=mb.group(1), sha256=mb.group(2)) if mb else dict(run=None, sha256=None)
        m = RE_SPEC.match(l)
        if m: _put('specscale', m.group(1), dict(delta=_fl(m.group(2)), err=_fl(m.group(3)), ess=_fl(m.group(4)), wmax=_fl(m.group(5)), halves=_fl(m.group(6)), declared=m.group(7),
                                                exact_zero=(': no band to rescale -> ' in l), **bd)); continue
        m = RE_ROT.match(l)
        if m: _put('rotation', m.group(1), dict(central=_fl(m.group(2)), err=_fl(m.group(3)), delta=_fl(m.group(4)), change=_fl(m.group(5)), ess=_fl(m.group(6)), wmax=_fl(m.group(7)),
                                               halves=_fl(m.group(8)), declared=m.group(9), **bd)); continue
        m = RE_QUAD.match(l)
        if m: _put('quadrupole', m.group(1), dict(delta=_fl(m.group(2)), err=_fl(m.group(3)), ess=_fl(m.group(4)), wmax=_fl(m.group(5)), halves=_fl(m.group(6)), declared=m.group(7), **bd)); continue
        m = RE_MB.match(l)
        if m: _put('mbfull', m.group(1), dict(n=int(m.group(2)), largest=_fl(m.group(3)), mean=_fl(m.group(4)), mean_signed=_fl(m.group(5)), declared=m.group(6), **bd)); ENTSRC[('mbfull', m.group(1))] = lg; continue
        m = RE_FG.match(l)
        if m: _put('fullgrid', m.group(1), dict(n=int(m.group(2)), delta=_fl(m.group(3)), err=_fl(m.group(4)), ess=_fl(m.group(5)), wmax=_fl(m.group(6)), halves=_fl(m.group(7)), declared=m.group(8), **bd)); continue
        m = RE_GL.match(l)
        if m: _put('gateloss', m.group(1), dict(loss=_fl(m.group(2)), **bd)); continue
        m = RE_ROTMB.match(l)
        if m: _put('rotation_mb', m.group(1), dict(n=int(m.group(2)), delta=_fl(m.group(3)), err=_fl(m.group(4)), ess=_fl(m.group(5)), wmax=_fl(m.group(6)), halves=_fl(m.group(7)), change=_fl(m.group(8)), central=_fl(m.group(3)), declared=m.group(9), **bd)); continue
        m = RE_ES.match(l)
        if m: _put(m.group(1), m.group(2), dict(n=int(m.group(3)), delta=_fl(m.group(4)), err=_fl(m.group(5)), ess=_fl(m.group(6)), wmax=_fl(m.group(7)), halves=_fl(m.group(8)), declared=m.group(9), **bd)); continue
        m = RE_RES.match(l)
        if m: vv_ = _fl(m.group(4)); _put('restricted', m.group(1), dict(value=(vv_ if math.isfinite(vv_) else None), not_computable=not math.isfinite(vv_))); continue
        m = RE_RESNC.match(l)
        if m: _put('restricted', m.group(1), dict(value=None, not_computable=True)); continue
        m = RE_KAP.match(l)
        if m: _put('kappa', m.group(1), dict(value=_fl(m.group(2)))); continue
RES = {k: v['value'] for k, v in ENT['restricted'].items() if k not in CONF['restricted'] and v['value'] is not None}
RESNC = {k for k, v in ENT['restricted'].items() if k not in CONF['restricted'] and v.get('not_computable')}
KAP = {k: v['value'] for k, v in ENT['kappa'].items() if k not in CONF['kappa']}
if REFMODE and SINGLE: EP.refuse('--single-runs is for the check at twice the distance bound only, never with the stage-1 references')
if REFMODE and GATESFILE is None: EP.refuse('EP_GATESFILE=<path of gates.json of the second-stage segment> is required with the stage-1 references')
H, info = EP.load_results(files, FIXTURE); EC = EP._ec()
def _walk_gate(x):
    lim = EP.MAXMCMC
    if x.get('config'):
        try: lim = (json.load(open(x['config'])).get('identity') or {})['settings']['maxmcmc']
        except (OSError, ValueError, KeyError, TypeError) as e: return False, 'walk limit of the run configuration cannot be read (%s)' % e
    return EP.validate_walk_record(os.path.dirname(os.path.abspath(x['path'])), str(x['label']), lim, result_sha256=x['sha256'])
if not FIXTURE or WGTEST:
    for k in list(H):
        keep = []
        for x in H[k]:
            ok_w, why_w = _walk_gate(x)
            if ok_w: keep.append(x)
            else: print('EXCLUDED %s: walk gate failed (%s)%s' % (x['label'], why_w, FX))
        if keep: H[k] = keep
        else: del H[k]; info.pop(k, None); print('%s: no run passes the walk gate%s' % (k, FX))
if GATES is not None and not FIXTURE:
    for k, v in H.items():
        for x in v:
            tg = (json.load(open(x['config'])).get('identity') or {}).get('settings', {}).get('transient_gates')
            want = GATES if info[k]['gated'] else None
            if (tg or None) != (want or None): EP.refuse('%s: gate list of the run %s differs from the gate list %s of %s' % (x['file'], tg, want, GATESFILE))
NTR = [k for k in info if re.search(r'_nt(gauss_s\d+|real_t\d+|zero)$', str(info[k]['tag']).rsplit('_epf', 1)[0])]
if NTR: EP.refuse('noise-test results do not enter the final decision: %s' % ', '.join(NTR[:3]))
if not FIXTURE:
    for key, d in info.items():
        if d['model'] == 'NS' and d['table'] != EP.TABLE_NUC.replace('lambda_table_', '').replace('.npz', ''): EP.refuse('NS hypothesis %s does not use the nucleonic table' % key)
HC = {k: H.pop(k) for k in sorted(k for k in list(H) if info[k].get('change'))}
for k in HC:
    if info[k]['change'] not in EP.CHANGES: EP.refuse('%s: unknown change %r' % (k, info[k]['change']))
for k in [k for k in HC if EP.parse_label(str(HC[k][0]['label']))['base_key'] not in H]:
    print('%-100s runs repeated with a change of a hypothesis without counted runs as planned: not used%s' % (k, FX)); del HC[k]
REFFAIL, REFX = {}, {}
for key in sorted(H):
    if not (info[key]['model'] == 'BH' and info[key]['chi'] == 0.9): continue
    if not REFMODE: print('%-100s second-stage check not made (no stage-1 reference given: allowed only for the check at twice the distance bound and for fixtures)%s' % (key, FX)); continue
    ref = REFS.get(info[key]['gated'])
    if ref is None: REFFAIL[key] = 'stage-1 reference missing for this gate setting'; print('%-100s SECOND-STAGE CHECK FAILED: %s%s' % (key, REFFAIL[key], FX)); continue
    v = H[key]; good = [x for x in v if x['maxL'] >= ref - 1]; bad = [x for x in v if x['maxL'] < ref - 1]; REFX[key] = dict(reference=ref, valid=[str(x['label']) for x in good], below=[str(x['label']) for x in bad])
    if bad: print('%-100s runs below the stage-1 reference %.2f minus 1, left out: %s%s' % (key, ref, ', '.join(str(x['label']) for x in bad), FX))
    if len(good) < 2: REFFAIL[key] = 'fewer than two runs reach the stage-1 reference %.2f minus 1 (%d valid of %d)' % (ref, len(good), len(v)); print('%-100s SECOND-STAGE CHECK FAILED: %s%s' % (key, REFFAIL[key], FX))
    if good and bad: H[key] = good
if REFMODE:
    for g in sorted(set(info[x]['gated'] for x in H)):
        if not any(info[x]['model'] == 'BH' and info[x]['chi'] == 0.9 and info[x]['gated'] == g for x in H):
            gk = '%s analysis' % ('gated' if g else 'ungated'); REFFAIL[gk] = 'no PBH |chi| <= 0.9 second-stage result'; print('%-100s SECOND-STAGE CHECK FAILED: %s%s' % (gk, REFFAIL[gk], FX))
EP.check_max_runs(H, EP.refuse); EP.check_max_runs(HC, EP.refuse)
labs = [str(x['label']) for vv in H.values() for x in vv]; CLABS = [str(x['label']) for vv in HC.values() for x in vv]
BYLAB = {str(x['label']): x for vv in list(H.values()) + list(HC.values()) for x in vv}; KEYOF = {str(x['label']): k for k, vv in list(H.items()) + list(HC.items()) for x in vv}
NSL = {str(x['label']) for k, v in H.items() if info[k]['model'] == 'NS' for x in v}
GLABS = [str(x['label']) for k, v in H.items() if info[k]['gated'] for x in v]
HAVE_G = bool(GLABS)
def same(x, y): return all(info[x][q] == info[y][q] for q in ('tag', 'gated', 'mc', 'dmax'))
OUTK = {k for k in H if info[k]['model'] == 'BH' or (info[k]['chi'] == 0.05 and (info[k]['table'] or '').startswith('nuc'))}
SIDEBAD = {}
def side(k, why):
    if why not in SIDEBAD.setdefault(k, []): SIDEBAD[k].append(why)
def required(c):
    return (not FIXTURE) or CHTEST or bool(ENT[c])
def _bound(lab, e):
    if e.get('run') is None and e.get('sha256') is None: return (True, '') if FIXTURE else (False, 'the line does not name its run ID and result file')
    if e.get('run') != EP.parse_label(lab)['run_id'] or e.get('sha256') != BYLAB[lab]['sha256']:
        return False, 'the line belongs to another result (run %s, result sha256 %s...)' % (e.get('run'), str(e.get('sha256'))[:16])
    return True, ''
NMIN_FULL = 200
def _rw(c, e):
    d, er, n, w, h = e['delta'], e['err'], e['ess'], e['wmax'], e['halves']; why = []
    if not (math.isfinite(d) and math.isfinite(er) and er >= 0): why.append('correction %r +- %r is not finite with an error >= 0' % (d, er))
    zero = c == 'specscale' and e.get('exact_zero') and n == math.inf and d == 0 and er == 0 and w == 0 and h == 0
    if not (zero or (math.isfinite(n) and n >= 100)): why.append('effective size %r is not >= 100' % n)
    if not 0 <= w < 0.05: why.append('largest normalised weight %r is not in [0, 0.05)' % w)
    if not 0 <= h < 0.05: why.append('halves %r is not in [0, 0.05)' % h)
    if c in ('rotation', 'rotation_mb'):
        if not 0 <= e['change'] < 0.02: why.append('grid-doubling change %r is not in [0, 0.02)' % e['change'])
        if not e['central'] == d: why.append('the line gives two different corrections (%r and %r)' % (e['central'], d))
    if c == 'fullgrid' and not e['n'] >= NMIN_FULL: why.append('only %d points (at least %d)' % (e['n'], NMIN_FULL))
    ok = not why
    if ok != (e['declared'] == 'VALID'): why.append('contradictory status: the numbers %s, the line says %s' % ('pass' if ok else 'fail', e['declared']))
    return (ok and e['declared'] == 'VALID'), '; '.join(why)
def _gl(e):
    ok = math.isfinite(e['loss']) and -1 <= e['loss'] <= 1
    return ok, ('' if ok else 'glitch-gate loss %r is not a number in [-1, 1]' % e['loss'])
def entry(c, lab):
    if lab in CONF[c]: return 'conflict', 'entries that differ in the check logs', None
    e = ENT[c].get(lab)
    if e is None: return 'missing', 'no entry', None
    ok, why = _bound(lab, e)
    if not ok: return 'unbound', why, e
    ok, why = _gl(e) if c == 'gateloss' else _rw(c, e)
    return ('ok' if ok else 'invalid'), why, e
def mbstate(lab):
    if lab in CONF['mbfull']: return 'unusable', 'entries that differ in the check logs', None
    e = ENT['mbfull'].get(lab)
    if e is None: return 'unusable', 'no entry', None
    ok, why = _bound(lab, e)
    if not ok: return 'unusable', why, e
    if not e['n'] >= NMIN_FULL: return 'unusable', 'only %d points (at least %d)' % (e['n'], NMIN_FULL), e
    if not (math.isfinite(e['largest']) and math.isfinite(e['mean']) and e['largest'] >= 0 and e['mean'] >= 0): return 'unusable', 'a value is not a non-negative number', e
    ok = e['largest'] < 0.05 and e['mean'] < 0.01
    if ok != (e['declared'] == 'PASS'): return 'unusable', 'contradictory status: the numbers %s, the line says %s' % ('pass' if ok else 'fail', e['declared']), e
    return ('pass', '', e) if ok else ('fail', 'largest |dlnL| %r, mean |dlnL| %r' % (e['largest'], e['mean']), e)
def _adj(x, e):
    d, de = e['delta'], e.get('err', 0.0); out = dict(x, lnZ=x['lnZ'] + d, err=math.hypot(x['err'], de))
    if 'log_evidence' in x: out.update(log_evidence=x['log_evidence'] + d, log_evidence_err=math.hypot(x['log_evidence_err'], de))
    return out
GLS = {l: entry('gateloss', l) for l in labs}; GLV = {l: s[2]['loss'] for l, s in GLS.items() if s[0] == 'ok'}
GLO = {l: v for l, v in GLV.items() if KEYOF[l] in OUTK}
gl_max = max(GLO.values()) if GLO else None; DISCARD_G = bool(gl_max is not None and gl_max > 0.01 and HAVE_G)
GLMISS = [] if (DISCARD_G or not required('gateloss')) else [l for l in GLABS if GLS[l][0] != 'ok' and KEYOF[l] in OUTK]
if required('gateloss') and not DISCARD_G:
    for l in GLABS:
        if KEYOF[l] in OUTK: continue
        if GLS[l][0] != 'ok': side(KEYOF[l], 'glitch-gate loss of the signal missing or not usable (%s)' % GLS[l][1])
        elif GLV[l] > 0.01: side(KEYOF[l], 'the glitch gates remove %.4f of its signal (> 0.01): its verdict counts from its runs without glitch gates' % GLV[l])
ACTIVE = [l for l in labs if not (DISCARD_G and l in set(GLABS))]; ACT = set(ACTIVE)
AK = {KEYOF[l] for l in ACTIVE}
MBST = {l: mbstate(l) for l in ACTIVE + CLABS} if required('mbfull') else {}
FGC, MBUNUSABLE, MBFAIL_NC = {}, {}, {}
for l, (s_, why, e) in MBST.items():
    if s_ == 'unusable': MBUNUSABLE[l] = why
    elif s_ == 'fail':
        fs_, fwhy, fe = entry('fullgrid', l)
        if fs_ == 'ok': FGC[l] = fe
        else: MBFAIL_NC[l] = '%s; its full-grid reweighting correction is %s (%s)' % (why, {'missing': 'missing', 'conflict': 'conflicting', 'unbound': 'not tied to the result', 'invalid': 'not valid'}[fs_], fwhy)
for l in sorted(FGC): print('%s: the multibanded likelihood fails the full-grid comparison (%s); its evidence is corrected by the full-grid reweighting correction %+.4f +- %.4f%s' % (l, MBST[l][1], FGC[l]['delta'], FGC[l]['err'], FX))
H0 = {k: list(v) for k, v in H.items()}; H0BY = {str(x['label']): x for vv in H0.values() for x in vv}
if FGC:
    H = {k: [(_adj(x, FGC[str(x['label'])]) if str(x['label']) in FGC else x) for x in v] for k, v in H.items()}
    HC = {k: [(_adj(x, FGC[str(x['label'])]) if str(x['label']) in FGC else x) for x in v] for k, v in HC.items()}
    BYLAB = {str(x['label']): x for vv in list(H.values()) + list(HC.values()) for x in vv}
for l in sorted(MBFAIL_NC):
    print('%s: the multibanded likelihood fails the full-grid comparison: %s%s' % (l, MBFAIL_NC[l], FX))
    if l in ACT and KEYOF[l] not in OUTK: side(KEYOF[l], 'full-grid check failed and its correction is missing or not valid')
for l in sorted(MBUNUSABLE):
    print('%s: full-grid comparison not usable (%s)%s' % (l, MBUNUSABLE[l], FX))
    if l in ACT and KEYOF[l] not in OUTK: side(KEYOF[l], 'full-grid check not usable (%s)' % MBUNUSABLE[l])
MBF_OUT = sorted(l for l in MBFAIL_NC if l in ACT and KEYOF[l] in OUTK); MBU_OUT = sorted(l for l in MBUNUSABLE if l in ACT and KEYOF[l] in OUTK)
NI = _ni(); SPIN_PAIRS = ((('BH', 0.9), ('BH', 0.05)), (('NS', 0.5), ('NS', 0.05)))
def fg_post(label):
    lg_ = ENTSRC.get(('mbfull', label))
    if not lg_ or not str(lg_).endswith('.log'): return None, 'no full-grid check output beside its log'
    pre = str(lg_)[:-4]
    try: J_ = json.load(open(pre + '.json')); A_ = np.load(pre + '.npz')
    except (OSError, ValueError) as e_: return None, 'the full-grid check outputs cannot be read (%s)' % e_
    if J_.get('check') != 'mbfull' or J_.get('result_sha256') != BYLAB[label]['sha256']: return None, 'the full-grid check outputs belong to another result'
    d_ = np.asarray(A_['lnl_static'], float) - np.asarray(A_['lnl_mb'], float)
    try: c_ = json.load(open(BYLAB[label]['path']))['posterior']['content']; c1, c2 = np.asarray(c_['chi_1'], float), np.asarray(c_['chi_2'], float)
    except (OSError, ValueError, KeyError) as e_: return None, 'the posterior spins cannot be read (%s)' % e_
    if not (len(d_) == len(c1) == len(c2) and len(d_) >= NMIN_FULL and np.all(np.isfinite(d_))): return None, 'the full-grid differences do not match the posterior samples'
    if label in FGC and not abs((d_.max() + math.log(float(np.mean(np.exp(d_ - d_.max()))))) - FGC[label]['delta']) < 1e-6: return None, 'the full-grid differences do not give the correction used'
    return (d_, c1, c2), ''
def post_ratio(d_, r_, seed=9, nb=400):
    q = r_*np.exp(d_ - d_.max()); n_ = len(q)
    if not q.sum() > 0: return dict(ok=False, reason='no posterior weight inside the narrow spin range')
    lnm = float(d_.max() + math.log(float(q.mean()))); qn = q/q.sum(); ess = float(1/np.sum(qn**2)); wmax = float(qn.max()); i1 = (np.arange(n_) % 2) == 0
    halves = abs(math.log(max(float(q[i1].mean()), 1e-300)) - math.log(max(float(q[~i1].mean()), 1e-300)))
    rng_ = np.random.default_rng(seed); bs = [math.log(max(float(q[ix].mean()), 1e-300)) for ix in (rng_.integers(0, n_, n_) for _ in range(nb))]
    return dict(ok=True, lnm=lnm, boot=float(np.std(bs, ddof=1)), ess=ess, wmax=wmax, halves=halves)
def fgc_pair(p):
    cw, cn = FGC.get(p['wide_label']), FGC.get(p['narrow_label'])
    if cw is not None:
        fp, why = fg_post(p['wide_label'])
        if fp is None: return dict(p, evaluable=False, reason='the wide run is corrected to the full grid and its per-sample full-grid weights are not available (%s): the identity of this pair is withheld' % why)
        d_, c1, c2 = fp; st = post_ratio(d_, NI.ratio(dict(c1=c1, c2=c2), info[p['kw']]['chi'], info[p['kn']]['chi']))
        if not st['ok'] or not st['ess'] >= NI.ESS_MIN: return dict(p, evaluable=False, reason='the wide run is corrected to the full grid; its weighted posterior has effective size %s in the narrow range (< %g)' % (st.get('ess'), NI.ESS_MIN))
        xw, xn = H0BY[p['wide_label']], H0BY[p['narrow_label']]; dn, en = (cn['delta'], cn['err']) if cn else (0.0, 0.0)
        D = (xn['lnZ'] + dn) - xw['lnZ'] - st['lnm']; err = math.sqrt(xn['err']**2 + en**2 + xw['err']**2 + st['boot']**2)
        return dict(p, evaluable=True, D=D, err=err, pull=D/err, D_stored=p.get('D'), err_stored=p.get('err'), ln_identity=st['lnm'], ess_reweighted=st['ess'], method='posterior samples with their full-grid weights',
                    full_grid_correction_wide=cw['delta'], full_grid_correction_narrow=dn)
    if not p.get('evaluable') or (cw is None and cn is None): return p
    dw, ew = (cw['delta'], cw['err']) if cw else (0.0, 0.0); dn, en = (cn['delta'], cn['err']) if cn else (0.0, 0.0)
    D = p['D'] + dn - dw; err = math.sqrt(p['err']**2 + en**2 + ew**2)
    return dict(p, D=D, err=err, pull=D/err, D_stored=p['D'], err_stored=p['err'], full_grid_correction_wide=dw, full_grid_correction_narrow=dn)
IDP = []
for kw in sorted(H):
    for kn in sorted(H):
        if ((info[kw]['model'], info[kw]['chi']), (info[kn]['model'], info[kn]['chi'])) not in SPIN_PAIRS or not same(kw, kn) or info[kw]['table'] != info[kn]['table']: continue
        for rw in H[kw]:
            for rn in H[kn]:
                if rw['seed'] != rn['seed'] or str(rw['label']) not in ACT or str(rn['label']) not in ACT: continue
                try: p = NI.pair(rw['path'], rn['path'], info[kw]['chi'], info[kn]['chi'])
                except (KeyError, TypeError, ValueError, OSError) as e_: p = dict(evaluable=False, reason='the nested samples of a run cannot be read (%s)' % e_, wide=rw['path'], narrow=rn['path'])
                p.update(kw=kw, kn=kn, wide_label=str(rw['label']), narrow_label=str(rn['label'])); IDP.append(fgc_pair(p))
IDFLAG = {}; IDEV = [p for p in IDP if p.get('evaluable')]
if IDEV:
    IG = NI.gate(IDEV); FLG = set(IG['flagged'])
    for p in IDEV:
        if p['narrow'] in FLG:
            for k in (p['kw'], p['kn']): IDFLAG.setdefault(k, set()).add('nested-prior identity: pair %s / %s beyond the Sidak threshold %.2f (pull %+.2f)' % (p['wide_label'], p['narrow_label'], IG['sidak_threshold'], p['pull']))
    if not IG['aggregate_passed']:
        for p in IDEV:
            for k in (p['kw'], p['kn']): IDFLAG.setdefault(k, set()).add('nested-prior identity: aggregate condition(s) failed: %s' % ', '.join(c for c, ok in IG['conditions'].items() if not ok))
    IDENT = dict(testable=True, passed=IG['passed'], gate={k: v for k, v in IG.items()}, flagged_hypotheses=sorted(IDFLAG))
else: IDENT = dict(testable=False, passed=None, reason=('no nested pair present' if not IDP else 'no pair with enough wide-run weight in the narrow box'), flagged_hypotheses=[])
for p in IDP: print('IDENTITY %s / %s: %s%s' % (p['wide_label'], p['narrow_label'], ('D = %+.3f +- %.3f (pull %+.2f), ln E = %.3f, effective size %.0f' % (p['D'], p['err'], p['pull'], p['ln_identity'], p['ess_reweighted'])) if p.get('evaluable') else 'not evaluable: ' + str(p.get('reason')), FX))
print('IDENTITY GATE %s%s' % ((('passed (N %d)' % IG['N']) if IG['passed'] else 'FAILED: unresolved: ' + ', '.join(IDENT['flagged_hypotheses'])) if IDENT['testable'] else 'not testable (%s)' % IDENT['reason'], FX))
def status(HH):
    out = {}
    for key, v in sorted(HH.items()):
        c = EC.combine_records(v, allow_missing_config=EP.allow_cfg(v, FIXTURE), allow_missing_seed=False); st = EP.hypothesis_status_full(v, c); idf = sorted(IDFLAG.get(key, ()))
        out[key] = dict(lnZ=c['log_evidence'], err=c['error'], quoted=c['quoted'], flags=list(c['flags']), unres=bool(st['unresolved'] or idf), why=list(st['reasons']) + idf, n=len(v),
                        unres0=bool(st['unresolved_without_weight_condition'] or idf), why0=list(st['reasons_without_weight_condition']) + idf, extras=EP.extras_added(v))
    return out
S = status(H)
for key, v in sorted(H.items()):
    s = S[key]; lnZ = s['lnZ']; res = None; resnc = any(str(x['label']) in RESNC for x in v)
    fgk = any(str(x['label']) in FGC for x in v)
    if v and not resnc and not fgk and all(x['label'] in RES for x in v): res = EC.combine([x['lnZ'] + RES[x['label']] for x in v], [x['err'] for x in v])['log_evidence'] - lnZ
    kap = (EC.combine([x['lnZ'] + KAP[x['label']] for x in v], [x['err'] for x in v])['log_evidence'] - lnZ) if (v and not fgk and info[key]['model'] == 'NS' and all(x['label'] in KAP for x in v)) else None
    s.update(res=res, resnc=resnc, kap=kap)
    print('%-100s repeats %d  combined ln Z %.3f +- %.3f (quoted %s)  FLAGS: %s%s  restricted-prior shift %s%s%s' % (key, len(v), lnZ, s['err'], s['quoted'], '; '.join(s['flags']) if s['flags'] else 'none',
          ('  UNRESOLVED (%s): %s' % ('; '.join(s['why']), EP.UNRES_ACTION_DONE if s['extras'] else EP.UNRES_ACTION)) if s['unres'] else '', '%+.3f' % res if res is not None else ('not computable (no posterior sample above the threshold in a run)' if resnc else 'n/a'),
          ('  (%d run(s) corrected to the full grid)' % sum(str(x['label']) in FGC for x in v)) if any(str(x['label']) in FGC for x in v) else '', FX))
    if s['unres0'] and not s['unres']: print('    [information, enters no verdict: unresolved without the weight condition of Sec. II D: %s]%s' % ('; '.join(s['why0']), FX))
for k in sorted(HC): print('%-100s runs repeated with the change %s: %d (used only where the reweighting of that check is not valid)%s' % (k, info[k]['change'], len(HC[k]), FX))
LS = EP.light_report(H, info, FX)
for l_ in sorted(FGC):
    if isinstance(LS, dict) and l_ in LS: LS[l_] = dict(withheld='the run is corrected to the full grid; its posterior share would need the per-sample full-grid weights')
    print('light-star share of %s: WITHHELD (the run is corrected to the full grid; the share printed above is not valid for it)%s' % (l_, FX))
def unr(*ks): return ''.join(' | UNRESOLVED %s: %s' % (k, '; '.join(S[k]['why'])) for k in ks if k in S and S[k]['unres'])
def _rsens(x, y, rs): return ('%+.2f' % rs) if rs is not None else ('not computable' if (S.get(x, {}).get('resnc') or S.get(y, {}).get('resnc')) else 'n/a')
def pair(x, y, HH=None, SS=None):
    SS = S if SS is None else SS
    lb, e = EP.pair_bf(HH if HH is not None else H, x, y, FIXTURE); sb = [k for k in (x, y) if k in SIDEBAD]
    v = ('inconclusive (the second stage did not reach the best point of the first stage)' if (x in REFFAIL or y in REFFAIL) else
         'inconclusive (a check of %s is missing or not valid: %s)' % (' and '.join(sb), ' || '.join('; '.join(SIDEBAD[k]) for k in sb)) if sb else
         'inconclusive (fewer than two runs)' if (not SINGLE and min(SS[x]['n'], SS[y]['n']) < 2) else
         'inconclusive (unresolved hypothesis)' if (SS[x]['unres'] or SS[y]['unres']) else EP.classify(lb, e))
    if v == EP.MARGINAL_ADD and SS[x]['extras'] and SS[y]['extras']: v = EP.MARGINAL_FINAL
    rs = (lb + S[x]['res'] - S[y]['res']) if (x in S and y in S and S[x]['res'] is not None and S[y]['res'] is not None) else None
    return lb, e, v, rs
def compute_out(HH=None, quiet=False):
    SS = S if HH is None else status(HH); K = sorted(S) if HH is None else sorted(HH)
    OUT = {}
    for g in (True, False):
        gs = 'gated' if g else 'ungated'; dec, declb, decerr, spin = None, None, None, False
        for nk in [x for x in K if info[x]['model'] == 'NS' and info[x]['gated'] == g]:
            for bk in [x for x in K if info[x]['model'] == 'BH' and info[x]['chi'] == 0.05 and same(x, nk)]:
                lb, e, v, rs = pair(nk, bk, HH, SS); decisive = info[nk]['chi'] == 0.05 and (info[nk]['table'] or '').startswith('nuc')
                v = v.replace('the first', 'neutron stars').replace('the second', 'black holes')
                what = 'DECISIVE PAIR' if decisive else ('young neutron stars' if info[nk]['chi'] == 0.5 else 'EOS family ' + str(info[nk]['table']))
                if not quiet: print('[%s, %s] ln B(%s / %s) = %+.2f +- %.2f -> %s%s | restricted-prior sensitivity: %s | kappa sensitivity: %s%s%s' % (what, gs, nk, bk, lb, e, v, '' if decisive else ' (before the checks; see SIDE COMPARISON after them)', _rsens(nk, bk, rs),
                      '%+.3f' % S[nk]['kap'] if S[nk]['kap'] is not None else 'n/a', unr(nk, bk), FX))
                if decisive: dec, declb, decerr = v, lb, e
        for b9 in [x for x in K if info[x]['model'] == 'BH' and info[x]['chi'] == 0.9 and info[x]['gated'] == g]:
            low = [x for x in K if same(x, b9) and info[x]['chi'] == 0.05 and (info[x]['model'] == 'BH' or (info[x]['table'] or '').startswith('nuc'))]
            vals = [(x,) + pair(b9, x, HH, SS) for x in low]
            if not quiet:
                for x, lb, e, v, rs in vals: print('[spin test, %s] ln B(%s / %s) = %+.2f +- %.2f -> %s (before the checks; see SPIN COMPARISON after them) | restricted-prior sensitivity: %s%s%s' % (gs, b9, x, lb, e, v, _rsens(b9, x, rs), unr(b9, x), FX))
            spin = len(vals) == 2 and all(v.startswith('strong for the first') for x, lb, e, v, rs in vals)
        OUT[gs] = dict(decisive=dec, decisive_lnB=declb, decisive_err=decerr, spin=spin)
        if not quiet: print('  %s: decisive pair -> %s; spin test %s%s' % (gs, dec, 'FIRES' if spin else 'does not fire', FX))
    return OUT, SS
def sclass(v, lb):
    if v is None: return None
    if v.startswith('strong for '): return v.split(' (')[0]
    if v.startswith('marginal'): return 'marginal ' + ('+' if (lb or 0) > 0 else '-')
    return 'inconclusive'
def vdesc(o):
    v = o.get('decisive'); lb = o.get('decisive_lnB')
    return '%s%s' % (v, (' at ln B %+.2f' % lb) if (v or '').startswith('marginal') and lb is not None else '')
ENDSIG = ('endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn', 'endsig_fmax1024')
durs = {(json.load(open(x['config'])).get('identity') or {}).get('settings', {}).get('dur') for vv in H.values() for x in vv if x.get('config')}
LONG = any(d and float(d) > 1024 for d in durs); ZERO = dict(delta=0.0, err=0.0)
def cstate(cname):
    ns_only = cname in EP.NS_ONLY_CHANGES; out = {}
    for l in labs:
        if ns_only and l not in NSL: out[l] = ('ok', 'black holes: the change does not act (zero)', ZERO); continue
        if l not in ACT: out[l] = ('ok', 'discarded: enters no verdict', ZERO); continue
        if l in FGC and cname == 'rotation': out[l] = entry('rotation_mb', l); continue
        st_ = entry(cname, l)
        if l in FGC and st_[0] == 'ok' and not (st_[2]['delta'] == 0 and st_[2].get('err', 0) == 0):
            st_ = ('invalid', 'the run is corrected to the full grid and this check gives no value joint with that correction', st_[2])
        out[l] = st_
    return out
CST = {c: cstate(c) for c in ('specscale', 'rotation', 'quadrupole') + ENDSIG if (c != 'rotation' or LONG) and required(c)}
def pairs_of(K):
    out = []
    for g in (True, False):
        for nk in [x for x in K if info[x]['model'] == 'NS' and info[x]['gated'] == g]:
            for bk in [x for x in K if info[x]['model'] == 'BH' and info[x]['chi'] == 0.05 and same(x, nk)]:
                out.append((nk, bk, 'decisive' if (info[nk]['chi'] == 0.05 and (info[nk]['table'] or '').startswith('nuc')) else 'side'))
        for b9 in [x for x in K if info[x]['model'] == 'BH' and info[x]['chi'] == 0.9 and info[x]['gated'] == g]:
            for x in [x for x in K if same(x, b9) and info[x]['chi'] == 0.05 and (info[x]['model'] == 'BH' or (info[x]['table'] or '').startswith('nuc'))]: out.append((b9, x, 'spin'))
    return out
MISSING_G = dict(decisive=None, decisive_lnB=None, decisive_err=None, spin=False)
print(); OUT, _ = compute_out()
GSUB = None
if GATES is not None:
    if not GATES and HAVE_G: EP.refuse('results with glitch gates were given, but the gate list %s of the second-stage segment is empty' % GATESFILE)
    if GATES and not HAVE_G: GSUB = 'missing'; OUT['gated'] = dict(MISSING_G); print('  gated: the segment has glitch gates (%s) but no result with the gates was given -> inconclusive%s' % (GATESFILE, FX))
    if not GATES and 'ungated' in OUT: GSUB = 'copy'; OUT['gated'] = dict(OUT['ungated']); print('  gated: the gate list %s of the second-stage segment is empty; the analysis with the gates is the one without them -> %s%s' % (GATESFILE, OUT['gated']['decisive'], FX))
elif not HAVE_G and 'ungated' in OUT:
    GSUB = 'copy'; OUT['gated'] = dict(OUT['ungated']); print('  gated: no gate list given and no result with the gates; the analysis with the gates is taken to be the one without them -> %s%s' % (OUT['gated']['decisive'], FX))
if DISCARD_G and 'ungated' in OUT:
    GSUB = 'copy'; OUT['gated'] = dict(OUT['ungated']); print('  gated: the glitch gates remove %.4f of the signal\'s squared SNR (> 0.01): the verdict counts only from the runs without glitch gates -> %s; the %d run(s) with glitch gates enter no check%s' % (gl_max, OUT['gated']['decisive'], len(GLABS), FX))
elif GLMISS: print('  gated: the glitch-gate loss of the signal is missing or not usable for %d run(s) with glitch gates (%s) -> inconclusive%s' % (len(GLMISS), '; '.join('%s: %s' % (l, GLS[l][1]) for l in GLMISS[:4]), FX))
RSP = {}
for b9 in sorted(k for k in H if info[k]['model'] == 'BH' and info[k]['chi'] == 0.9):
    gs = 'gated' if info[b9]['gated'] else 'ungated'; runs = [x for x in H[b9] if str(x['label']) in ACT]
    if not runs: continue
    rows = []
    for x in runs:
        try: r_ = NI.restricted(x['path'], 0.9, 0.05)
        except (KeyError, TypeError, ValueError, OSError) as e_: r_ = dict(ok=False, reason='the nested samples cannot be read (%s)' % e_)
        c_ = FGC.get(str(x['label']))
        if c_ is not None:
            fp, why = fg_post(str(x['label']))
            if fp is None: r_ = dict(ok=False, reason='the run is corrected to the full grid and its per-sample full-grid weights are not available (%s): withheld' % why)
            else:
                d_, c1, c2 = fp; st = post_ratio(d_, NI.ratio(dict(c1=c1, c2=c2), 0.9, 0.05)); xw = H0BY[str(x['label'])]
                why2 = ([] if st['ok'] else [st['reason']]) + ([x_ for x_, cnd in (('effective size %.0f < 100' % st['ess'], not st['ess'] >= 100), ('largest normalised weight %.3f >= 0.05' % st['wmax'], not st['wmax'] < 0.05),
                                                                                  ('halves differ by %.3f >= 0.05' % st['halves'], not st['halves'] < 0.05)) if cnd] if st['ok'] else [])
                r_ = dict(ok=not why2, reason='; '.join(why2) if why2 else 'valid', ln_Z=(xw['lnZ'] + st['lnm']) if st['ok'] else None, err=math.hypot(xw['err'], st['boot']) if st['ok'] else None,
                          ess=st.get('ess'), max_weight=st.get('wmax'), halves_diff=st.get('halves'), method='posterior samples with their full-grid weights', full_grid_correction=c_['delta'])
        rows.append(dict(r_, label=str(x['label'])))
    bad = [r_ for r_ in rows if not r_['ok']]
    if bad: RSP[gs] = dict(valid=False, key=b9, rows=rows, reason='; '.join('%s: %s' % (r_['label'], r_['reason']) for r_ in bad)); continue
    cb = EC.combine([r_['ln_Z'] for r_ in rows], [r_['err'] for r_ in rows])
    if cb.get('chi2_p') is not None and cb['chi2_p'] < 0.01: RSP[gs] = dict(valid=False, key=b9, rows=rows, reason='the restricted values of the repeats are inconsistent (chi-square p %.2g < 0.01)' % cb['chi2_p']); continue
    RSP[gs] = dict(valid=True, key=b9, rows=rows, ln_Z=cb['log_evidence'], error=cb['error'])
for gs, x in sorted(RSP.items()):
    if not x['valid']: print('  restricted PBH-spin prior, %s (PBH |chi_i| <= 0.05 from the |chi_i| <= 0.9 runs): not valid by reweighting (%s); the PBH |chi_i| <= 0.05 runs are the runs with this prior: no change%s' % (gs, x['reason'], FX)); continue
    nk = next((k for k in S if info[k]['model'] == 'NS' and info[k]['chi'] == 0.05 and (info[k]['table'] or '').startswith('nuc') and same(k, x['key'])), None)
    if nk is None or OUT.get(gs, {}).get('decisive') is None: x['compared'] = False; continue
    lb = S[nk]['lnZ'] - x['ln_Z']; e = math.hypot(S[nk]['err'], x['error']); v = EP.classify(lb, e).replace('the first', 'neutron stars').replace('the second', 'black holes')
    x.update(compared=True, ln_B=lb, ln_B_error=e, verdict=v, changed=(sclass(v, lb) != sclass(OUT[gs]['decisive'], OUT[gs]['decisive_lnB'])))
    print('  restricted PBH-spin prior, %s: ln B(%s / PBH |chi_i| <= 0.05 by reweighting) = %+.2f +- %.2f -> %s | %s%s' % (gs, nk, lb, e, v, 'CHANGES the class of the decisive verdict' if x['changed'] else 'same class as the decisive verdict', FX))
def rep_runs(cname, k):
    if cname not in EP.CHANGES: return None, 'the %s change cannot be built into a run' % cname
    v = HC.get(k + '_chg-' + cname, [])
    if len(v) < 2: return None, '%d run(s) repeated with the change (at least two are needed)' % len(v)
    nofg = [str(x['label']) for x in v if not (MBST.get(str(x['label']), ('unusable',))[0] == 'pass' or str(x['label']) in FGC)] if required('mbfull') else []
    if nofg: return None, 'runs repeated with the change without a passed full-grid check: %s' % ', '.join(nofg)
    return v, ''
CHK = {}; SIDEV = {}; PAIRCHK = {}
def _cls(x, y, HH, SS):
    lb, e, v, rs = pair(x, y, HH, SS); n1, n2 = ('neutron stars', 'black holes') if info[x]['model'] == 'NS' else ('PBH |chi| <= 0.9', 'the low-spin hypothesis')
    vv = v.replace('the first', n1).replace('the second', n2); return lb, sclass(vv, lb), vv, e
BASEC = {(x, y): _cls(x, y, None, None) for x, y, kd in pairs_of(sorted(S))}
for cname, ST in CST.items():
    badk = {}
    for l in ACTIVE:
        if ST[l][0] != 'ok': badk.setdefault(KEYOF[l], []).append(l)
    HH = {k: [(_adj(H0BY[str(x['label'])] if (cname == 'rotation' and str(x['label']) in FGC) else x, ST[str(x['label'])][2]) if ST[str(x['label'])][0] == 'ok' else x) for x in v] for k, v in H.items()}
    miss, conf, bad, route, routed, unus = [], [], [], [], set(), {}
    for k, ls in sorted(badk.items()):
        mi = [l for l in ls if ST[l][0] in ('missing', 'unbound')]; co = [l for l in ls if ST[l][0] == 'conflict']; iv = [l for l in ls if ST[l][0] == 'invalid']
        if mi or co:
            unus[k] = 'missing or not tied to its result'
            if k in OUTK: miss += mi; conf += co
            continue
        rep, why = rep_runs(cname, k)
        if rep is None:
            unus[k] = 'not valid and not replaced by runs repeated with the change'
            if k in OUTK: bad.append('%s: %s; %s' % (k, ' || '.join('%s (%s)' % (l, ST[l][1]) for l in iv), why))
            continue
        HH[k] = rep; routed.add(k); route.append('%s: %d runs repeated with the change' % (k, len(rep)))
    NOISE = cname in EP.NOISE_CHANGES
    if NOISE:
        for g in sorted({info[k]['gated'] for k in routed if k in OUTK}):
            for k2 in sorted(k for k in H if k in OUTK and k in AK and info[k]['gated'] == g and k not in routed and k not in unus):
                rep, why = rep_runs(cname, k2)
                if rep is None:
                    unus[k2] = 'the change alters the noise evidence and this hypothesis is not repeated with it'
                    bad.append('%s: the %s change alters the noise evidence, so every hypothesis of the comparison must be repeated with it; %s' % (k2, cname, why)); continue
                HH[k2] = rep; routed.add(k2); route.append('%s: %d runs repeated with the change' % (k2, len(rep)))
    for k in list(HH):
        if k in unus: HH.pop(k)
    for x, y, kd in pairs_of(sorted(S)):
        if kd == 'decisive': continue
        if x in unus or y in unus: SIDEV.setdefault((x, y), []).append('the %s check is %s for %s' % (cname, unus.get(x) or unus.get(y), x if x in unus else y)); continue
        if x not in HH or y not in HH: continue
        HHp = {x: HH[x], y: HH[y]}
        if NOISE and ((x in routed) != (y in routed)):
            other = y if x in routed else x; rep, why = rep_runs(cname, other)
            if rep is None: SIDEV.setdefault((x, y), []).append('the %s check changes the data and only %s is repeated with it (%s)' % (cname, x if x in routed else y, why)); continue
            HHp[other] = rep
        lb2, c2, case2, e2 = _cls(x, y, HHp, status(HHp)); PAIRCHK.setdefault((x, y), []).append((cname, case2, lb2, c2, e2))
    sidek = sorted(k for k in unus if k not in OUTK)
    if miss or conf or bad:
        CHK[cname] = dict(valid=False, missing=miss, conflicting=conf, not_valid=bad, route=route, side_only=sidek)
        print('  check %s: %s%s' % (cname, ' || '.join(['missing or not tied to its result: %s' % ' || '.join('%s %s (%s)' % (l, ST[l][0], ST[l][1]) for l in miss[:4])] * bool(miss) + ['entries that differ: %s' % ', '.join(conf[:4])] * bool(conf)
                                               + ['not valid and not replaced by runs repeated with the change: %s' % ' || '.join(bad[:3])] * bool(bad)), FX)); continue
    O2, S2 = compute_out({k: v for k, v in HH.items() if k in OUTK}, quiet=True)
    if GSUB == 'copy' and 'ungated' in O2: O2['gated'] = dict(O2['ungated'])
    elif GSUB == 'missing': O2['gated'] = dict(MISSING_G)
    ch = [gs for gs in OUT if sclass(OUT[gs]['decisive'], OUT[gs].get('decisive_lnB')) != sclass(O2.get(gs, MISSING_G)['decisive'], O2.get(gs, MISSING_G).get('decisive_lnB')) or OUT[gs]['spin'] != O2.get(gs, MISSING_G)['spin']]
    CHK[cname] = dict(valid=True, changed=ch, with_check={gs: dict(decisive=O2[gs]['decisive'], decisive_lnB=O2[gs].get('decisive_lnB'), decisive_err=O2[gs].get('decisive_err'), spin=O2[gs]['spin']) for gs in O2},
                      unresolved_with_check=sorted(k for k in S2 if S2[k]['unres']), route=route, side_only=sidek)
    print('  check %s: %s%s%s' % (cname, ('changes the outcome class in %s' % ', '.join(ch)) if ch else 'no change of the outcome class', (' [%s]' % '; '.join(route)) if route else '', FX))
def _sgn(c, lb, e=None):
    if not c or c == 'inconclusive': return 0
    if c.startswith('strong for '): return 1 if c[len('strong for '):] in ('neutron stars', 'PBH |chi| <= 0.9', 'the first') else -1
    if lb is None or lb == 0 or (e is not None and lb - 2 * e <= -3 and lb + 2 * e >= 3): return 'none'
    return 1 if lb > 0 else -1
def _str(c): return 2 if (c or '').startswith('strong') else 1 if (c or '').startswith('marginal') else 0
def soften(items):
    if len(items) == 1: return 'weakest', 0
    s0 = 0
    for i, it in enumerate(items):
        sg = _sgn(it[3], it[2], it[4] if len(it) > 4 else None)
        if sg == 'none': return 'noside', i
        if sg and s0 and sg != s0: return 'opposite', i
        s0 = s0 or sg
    return 'weakest', min(range(len(items)), key=lambda i: (_str(items[i][3]), i))
FINALPAIR = {}; PAIROPP = {}
for x, y, kd in pairs_of(sorted(S)):
    if kd == 'decisive': continue
    nm = 'SPIN COMPARISON' if info[x]['chi'] == 0.9 else 'SIDE COMPARISON'
    if (x, y) in SIDEV: FINALPAIR[(x, y)] = 'inconclusive (%s)' % ' || '.join(SIDEV[(x, y)]); print('%s %s / %s after the checks: %s%s' % (nm, x, y, FINALPAIR[(x, y)], FX)); continue
    if (x, y) not in PAIRCHK: continue
    b0 = BASEC[(x, y)]; items = [('the main result', b0[2], b0[0], b0[1], b0[3])] + [('the %s check' % c_, v_, lb_, cl_, e_) for c_, v_, lb_, cl_, e_ in PAIRCHK[(x, y)]]; kind, k = soften(items)
    if kind in ('opposite', 'noside'): PAIROPP[(x, y)] = items[k][0]
    if kind == 'noside': FINALPAIR[(x, y)] = 'inconclusive (%s gives a marginal verdict with no side: ln B %+.2f +- %.2f, both +3 and -3 within twice its error; before the checks: %s at ln B %+.2f)' % (items[k][0], items[k][2], items[k][4] or 0., b0[1], b0[0])
    elif kind == 'opposite': FINALPAIR[(x, y)] = 'inconclusive (%s changes its class (%s at ln B %+.2f / with the check: %s at ln B %+.2f): opposite sides)' % (items[k][0], b0[1], b0[0], items[k][3], items[k][2])
    elif k == 0: continue
    elif _str(items[k][3]) == 0: FINALPAIR[(x, y)] = 'inconclusive (%s changes its class (%s at ln B %+.2f / with the check: %s at ln B %+.2f): the weakest verdict)' % (items[k][0], b0[1], b0[0], items[k][3], items[k][2])
    else: FINALPAIR[(x, y)] = '%s (the weakest verdict, set by %s at ln B %+.2f; before the checks: %s at ln B %+.2f)' % (items[k][1], items[k][0], items[k][2], b0[1], b0[0])
    print('%s %s / %s after the checks: %s%s' % (nm, x, y, FINALPAIR[(x, y)], FX))
def _discarded_key(k):
    return DISCARD_G and (k == 'gated analysis' or (k in info and info[k]['gated']))
RF = {k: v for k, v in REFFAIL.items() if not _discarded_key(k)}
print()
FIN = {}
for gs in OUT:
    items = [('the main result', OUT[gs]['decisive'], OUT[gs].get('decisive_lnB'), sclass(OUT[gs]['decisive'], OUT[gs].get('decisive_lnB')), OUT[gs].get('decisive_err'))]; spins = [OUT[gs]['spin']]
    for cname, c in CHK.items():
        w = c.get('with_check', {}).get(gs) if c['valid'] else None
        if w is None: continue
        items.append(('the %s check' % cname, w['decisive'], w.get('decisive_lnB'), sclass(w['decisive'], w.get('decisive_lnB')), w.get('decisive_err'))); spins.append(w['spin'])
    xr = RSP.get(gs)
    if xr and xr.get('valid') and xr.get('compared'): items.append(('the restricted PBH-spin check', xr['verdict'], xr['ln_B'], sclass(xr['verdict'], xr['ln_B']), xr.get('ln_B_error')))
    if OUT[gs]['decisive'] is None: FIN[gs] = dict(decisive=None, decisive_lnB=None, decisive_err=None, spin=False, by=None, opposite_by=None); continue
    kind, k = soften(items); src = items[k][0]
    if kind in ('opposite', 'noside') or (k > 0 and _str(items[k][3]) == 0):
        why = ('the restricted PBH-spin check changes the outcome class in %s: %s / with PBH |chi_i| <= 0.05 by reweighting: %s' % (gs, vdesc(OUT[gs]), items[k][1])) if src == 'the restricted PBH-spin check' else ('%s changes the outcome class in %s' % (src, gs))
        if kind == 'noside': why = ('the main result in %s is a marginal verdict with no side (ln B %+.2f +- %.2f, both +3 and -3 within twice its error), beside the valid checks' % (gs, items[0][2], items[0][4] or 0.)) if k == 0 else (why + ' (%s: a marginal verdict with no side, ln B %+.2f +- %.2f)' % (src, items[k][2], items[k][4] or 0.))
        FIN[gs] = dict(decisive='inconclusive (%s)' % why, decisive_lnB=items[k][2], decisive_err=items[k][4], spin=all(spins), by=src, inconclusive_by_check=True, opposite_by=(src if kind != 'weakest' else None), noside=(kind == 'noside'))
    else: FIN[gs] = dict(decisive=items[k][1], decisive_lnB=items[k][2], decisive_err=items[k][4], spin=all(spins), by=(src if k > 0 else None), inconclusive_by_check=False, opposite_by=None)
    if k > 0 or kind != 'weakest' or FIN[gs]['spin'] != OUT[gs]['spin']: print('  %s after the checks: decisive pair -> %s%s; spin test %s%s' % (gs, FIN[gs]['decisive'], (' (the weakest verdict, set by %s)' % src) if (kind == 'weakest' and k > 0 and _str(items[k][3]) > 0) else '', 'FIRES' if FIN[gs]['spin'] else 'does not fire', FX))
if GSUB == 'copy' and 'ungated' in FIN: FIN['gated'] = dict(FIN['ungated'])
elif GSUB == 'missing': FIN['gated'] = dict(decisive=None, decisive_lnB=None, decisive_err=None, spin=False, by=None, opposite_by=None)
SPIN_MAIN = len(OUT) == 2 and all(OUT[g]['spin'] for g in OUT)
SPIN_OPP = ['the decisive pair %s: %s' % (g, FIN[g]['opposite_by']) for g in ('gated', 'ungated') if FIN.get(g, {}).get('opposite_by')] + \
           ['the spin comparison %s / %s: %s' % (x, y, PAIROPP[(x, y)]) for x, y, kd in pairs_of(sorted(S)) if kd == 'spin' and (x, y) in PAIROPP]
if RF: outcome = 'inconclusive (the second stage did not reach the best point of the first stage: %s)' % '; '.join('%s: %s' % (k, RF[k]) for k in sorted(RF))
elif SPIN_MAIN and SPIN_OPP: outcome = 'inconclusive (the spin test fires, but a valid check puts a comparison of the outcome on the other side or on no side: %s)' % '; '.join(SPIN_OPP)
elif len(FIN) == 2 and all(FIN[g]['spin'] for g in FIN): outcome = 'both slowly spinning hypotheses are disfavoured against PBHs with |chi| <= 0.9 (spin preference with and without the gates; run the noise test)'
elif GATES and not HAVE_G: outcome = 'inconclusive (the segment has glitch gates, but the results with the gates are missing)'
elif any(FIN[g]['decisive'] is None for g in FIN): outcome = 'inconclusive (the decisive pair is missing in one gate setting)'
elif any(FIN[g].get('inconclusive_by_check') for g in ('gated', 'ungated')):
    g0 = next(g for g in ('gated', 'ungated') if FIN[g].get('inconclusive_by_check')); by0 = FIN[g0]['by']; gl_ = [g for g in ('gated', 'ungated') if FIN[g].get('inconclusive_by_check') and FIN[g]['by'] == by0]
    outcome = FIN[g0]['decisive'] if by0 in ('the restricted PBH-spin check', 'the main result') else 'inconclusive (%s changes the outcome class in %s%s)' % (by0, ', '.join(gl_), ('; a marginal verdict with no side: ln B %+.2f +- %.2f, both +3 and -3 within twice its error' % (FIN[g0]['decisive_lnB'], FIN[g0]['decisive_err'] or 0.)) if FIN[g0].get('noside') else '')
else:
    gi = [('with the gates', FIN['gated']['decisive'], FIN['gated'].get('decisive_lnB'), sclass(FIN['gated']['decisive'], FIN['gated'].get('decisive_lnB')), FIN['gated'].get('decisive_err')),
          ('without the gates', FIN['ungated']['decisive'], FIN['ungated'].get('decisive_lnB'), sclass(FIN['ungated']['decisive'], FIN['ungated'].get('decisive_lnB')), FIN['ungated'].get('decisive_err'))]
    kind, k = ('weakest', 1) if GSUB == 'copy' else soften(gi)
    if kind == 'noside': outcome = 'inconclusive (the verdict %s is marginal with no side: ln B %+.2f +- %.2f, both +3 and -3 within twice its error; with / without the gates: %s / %s)' % (gi[k][0], gi[k][2], gi[k][4] or 0., vdesc(FIN['gated']), vdesc(FIN['ungated']))
    elif kind == 'opposite' or (_str(gi[0][3]) != _str(gi[1][3]) and _str(gi[k][3]) == 0): outcome = 'inconclusive (the verdicts with and without the gates differ: %s / %s)' % (vdesc(FIN['gated']), vdesc(FIN['ungated']))
    else:
        outcome = gi[k][1]; byl = [FIN[g]['by'] for g in ('gated', 'ungated') if FIN[g].get('by')]
        if _str(gi[0][3]) != _str(gi[1][3]): outcome += ' (the weakest verdict, set by the analysis %s)' % gi[k][0]
        elif byl and _str(gi[k][3]) > 0: outcome += ' (the weakest verdict, set by %s)' % byl[0]
if MBF_OUT: outcome = 'inconclusive (the multibanded likelihood fails the full-grid check for %s, and its full-grid reweighting correction is missing or not valid)' % ', '.join(MBF_OUT)
elif MBU_OUT and not outcome.startswith('inconclusive'): outcome = 'inconclusive (the full-grid check of the multibanded likelihood is missing, conflicting, not tied to its result or below 200 points for %d run(s): run it for them)' % len(MBU_OUT)
if GLMISS and not outcome.startswith('inconclusive'): outcome = 'inconclusive (the glitch-gate loss of the signal is missing or not usable for %d run(s) with glitch gates: run the gate check for them)' % len(GLMISS)
for cname, c in CHK.items():
    if not c['valid'] and not outcome.startswith('inconclusive'):
        if c['conflicting'] and not (c['missing'] or c['not_valid']): outcome = 'inconclusive (the %s check has entries that differ for %d run(s) in the check logs)' % (cname, len(c['conflicting']))
        elif c['missing'] or c['conflicting']: outcome = 'inconclusive (the %s check is missing or not tied to its result for %d run(s): run the check)' % (cname, len(c['missing']) + len(c['conflicting']))
        elif cname == 'rotation': outcome = 'inconclusive (the rotation check is not valid for %d hypothesis(es); the rotation cannot be included in a rerun)' % len(c['not_valid'])
        else: outcome = 'inconclusive (the %s check is not valid by reweighting for %d hypothesis(es), and at least two runs repeated with the change, each with a passed full-grid check, are missing: repeat the runs with the change)' % (cname, len(c['not_valid']))
FL = ['%s: %s' % (k, '; '.join(S[k]['why'])) for k in sorted(S) if S[k]['unres']]
print('OUTCOME: ' + outcome + (' | FLAGS (unresolved hypotheses): ' + ' || '.join(FL) if FL else ' | FLAGS: none') + FX)
print('DECISION_JSON ' + json.dumps({'per_gate_setting': OUT, 'outcome': outcome, 'checks': CHK, 'glitch_gate_loss_max': gl_max, 'glitch_gate_loss_max_all_runs': (max(GLV.values()) if GLV else None), 'glitch_gate_loss_missing': GLMISS, 'gated_runs_discarded': DISCARD_G,
                                     'runs_counting': ACTIVE, 'full_grid_corrected': {l: dict(delta=e['delta'], err=e['err'], n=e['n']) for l, e in FGC.items()},
                                     'full_grid_fail_without_correction': MBFAIL_NC, 'full_grid_unusable': MBUNUSABLE, 'second_stage_failures_ignored': sorted(set(REFFAIL) - set(RF)),
                                     'outcome_hypotheses': sorted(OUTK), 'comparisons_inconclusive_after_checks': {'%s / %s' % k: v for k, v in SIDEV.items()}, 'comparisons_after_checks': {'%s / %s' % k: v for k, v in FINALPAIR.items()}, 'per_gate_setting_after_checks': FIN, 'spin_test_blocked_by': SPIN_OPP if SPIN_MAIN else [],  'side_hypotheses_with_a_failed_check': SIDEBAD, 'runs_repeated_with_a_change': {k: [str(x['label']) for x in v] for k, v in HC.items()},
                                     'nested_prior_identity': dict(IDENT, pairs=[{q: p.get(q) for q in ('wide_label', 'narrow_label', 'evaluable', 'reason', 'D', 'err', 'pull', 'ess_reweighted')} for p in IDP]),
                                     'restricted_pbh_spin': RSP, 'restricted_not_computable': sorted(RESNC & set(labs)), 'extra_seeds': dict(seeds=list(EP.EXTRA_SEEDS), max_runs=EP.MAX_RUNS),
                                     'fixture_mode': FIXTURE, 'single_runs_allowed': SINGLE, 'checks_gate_test': CHTEST, 'gate_list': dict(file=GATESFILE, sha256=(EP._sha256(GATESFILE) if GATESFILE else None), gates=GATES),
                                     'second_stage_check': dict(made=REFMODE, references={('gated' if g else 'ungated'): r for g, r in REFS.items()}, per_hypothesis=REFX, failed=REFFAIL), 'evidence_module_sha256': EC.MODULE_SHA256,
                                     'light_star_share': dict(threshold_msun=EP.LIGHT_MSUN, enters_verdict=False, per_run=LS),
                                     'check_entries': {c: {l: ENT[c][l] for l in labs + CLABS if l in ENT[c]} for c in CHECKS}, 'check_conflicts': {c: sorted(CONF[c] & set(labs + CLABS)) for c in CHECKS},
                                     'hypotheses': {k: dict(lnZ=S[k]['lnZ'], err=S[k]['err'], repeats=S[k]['n'], unresolved=S[k]['unres'], reasons=S[k]['why'], module_flags=S[k]['flags'], unresolved_without_weight_condition=S[k]['unres0'], reasons_without_weight_condition=S[k]['why0']) for k in sorted(S)}}, default=float))
