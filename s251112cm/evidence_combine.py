"""Combination of independent nested-sampling runs and paired log Bayes factors, with all input checks.

This module holds the one evidence combination used everywhere in the analysis: by s251112cm/event_protocol.py and
s251112cm/final_decision.py, by ssm200308/ssm_decide.py, and for its data and prior checks by noise_test/nt_count.py.
combine(lnZ, err): K runs of one model on the same data are combined as the equal-weight mean of the evidences,
ln Z = max lnZ + ln(mean exp(lnZ - max lnZ)) (bilby's ResultList combination). The error is the largest of the
propagated error sqrt(sum w_j^2 err_j^2) with weights w_j proportional to Z_j, the seed scatter
std(x, ddof=1)/(sqrt(K) mean(x)) of x_j = exp(lnZ_j - max lnZ), and std(lnZ, ddof=1)/sqrt(K), multiplied by
sqrt(chi-square per degree of freedom) when that exceeds 1. The repeats are consistent if the chi-square of their ln Z
about the error-weighted mean (K - 1 degrees of freedom) has p >= 0.01; 'dominated' flags a run that carries more than
half of the summed evidence (K >= 3). Repeats are never dropped.
unresolved_status(records, combined): a hypothesis is unresolved if its repeats are not consistent, if it is dominated,
or if a run's largest log-likelihood lies more than 1 below that of the best run while the posterior samples of the
best run above that value carry at least 10 % of its weight; the reading without the weight condition is returned too.
load_result(path): reads one bilby result file and refuses fields named *normalised*, missing or non-finite evidences
and negative errors. Only log_evidence and log_evidence_err enter the numbers.
combine_records / combine_files: refuse an empty group, a file given twice, two runs with the same sampler seed, runs on
different data (different noise evidence or data key) and runs with different settings apart from seed and npool. The
data key and the common-prior key are read from the <label>_config.json files that the run codes write beside their
results.
pair_records / pair_files: ln B(A/B) = ln Z_A - ln Z_B with the errors added in quadrature, refused unless both groups
are on the same data and share the common priors (only model-specific priors may differ).
Run 'python evidence_combine.py selftest' for the numerical and refusal tests on synthetic files.
"""
import os, sys, json, math, hashlib, tempfile
import numpy as np

MODULE_FILE = os.path.abspath(__file__)
MODULE_SHA256 = hashlib.sha256(open(MODULE_FILE, 'rb').read()).hexdigest()

class EvidenceInputError(ValueError):
    pass

def combine(lnZ, err):
    a = np.asarray(lnZ, dtype=float); u = np.asarray(err, dtype=float)
    if a.ndim != 1 or a.size == 0 or a.shape != u.shape: raise EvidenceInputError('need two 1-d arrays of the same non-zero length, got shapes %s and %s' % (a.shape, u.shape))
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(u))): raise EvidenceInputError('non-finite log evidence or error: %s, %s' % (a.tolist(), u.tolist()))
    if np.any(u < 0): raise EvidenceInputError('negative error: %s' % u.tolist())
    K = int(a.size); m = float(a.max()); x = np.exp(a - m); sx = float(x.sum()); w = x/sx
    lnz = m + math.log(sx/K)
    terms = {'propagated': float(np.sqrt(np.sum((w*u)**2)))}
    if K >= 2:
        terms['scatter_Z'] = float(np.std(x, ddof=1)/(math.sqrt(K)*np.mean(x)))
        terms['scatter_lnZ'] = float(np.std(a, ddof=1)/math.sqrt(K))
    chi2 = dof = p_chi2 = None; infl = 1.0
    if K >= 2:
        if np.any(u <= 0): raise EvidenceInputError('a zero error makes the set-level chi-square undefined: %s' % u.tolist())
        wi = 1.0/u**2; mu = float(np.sum(wi*a)/np.sum(wi)); chi2 = float(np.sum(((a - mu)/u)**2)); dof = K - 1
        import scipy.stats; p_chi2 = float(scipy.stats.chi2.sf(chi2, dof)); infl = math.sqrt(max(1.0, chi2/dof))
    quoted = max(terms, key=lambda k: terms[k]); error = terms[quoted]*infl
    flags = []
    if K >= 3 and float(w.max()) > 0.5: flags.append('dominated: one repeat carries weight %.3f (investigate convergence)' % float(w.max()))
    return dict(K=K, log_evidence=lnz, error=error, quoted=('single run (no seed scatter)' if K == 1 else quoted), propagated_error=terms['propagated'],
                scatter_Z_error=terms.get('scatter_Z'), scatter_lnZ_error=terms.get('scatter_lnZ'), seed_scatter_error=terms.get('scatter_lnZ'),
                weights=w.tolist(), log_evidences=a.tolist(), log_evidence_errs=u.tolist(), flags=flags, chi2=chi2, chi2_dof=dof, chi2_p=p_chi2, error_inflation=infl,
                rule='lnZ = max + ln(mean exp(lnZ - max)); error = max(sqrt(sum w^2 u^2), std(x)/(sqrt(K) mean(x)), std(lnZ)/sqrt(K)) x sqrt(max(1, chi2/dof)); chi2 of lnZ about the 1/u^2-weighted mean, K-1 dof', module_sha256=MODULE_SHA256)

def _bad_keys(x, path=''):
    out = []; stack = [(x, path)]
    while stack:
        y, p = stack.pop()
        if isinstance(y, dict):
            for k, v in y.items():
                q = p + '/' + str(k)
                if 'normalised' in str(k).lower() or 'normalized' in str(k).lower(): out.append(q)
                if isinstance(v, (dict, list)): stack.append((v, q))
        elif isinstance(y, list):
            for i, v in enumerate(y):
                if isinstance(v, (dict, list)): stack.append((v, '%s[%d]' % (p, i)))
    return sorted(out)

_SIM_GWSS = ('GWSS_INJ_DRAW', 'GWSS_INJ_PCT', 'GWSS_NOISE_SEED', 'GWSS_INJ_EXT', 'GWSS_FS', 'GWSS_FMAX', 'GWSS_INJ_ECC', 'GWSS_INJ_FECC', 'GWSS_INJ_DT',
              'GWSS_PSD_DIR', 'GWSS_V1_CURVE', 'GWSS_TABLE')
_REAL_SETTINGS = ('gates', 'gate_half_width', 'gate_taper', 'gate_shape', 't0', 'trig', 'start', 'dur', 'fs', 'flo', 'fmax', 'rolloff', 'highpass', 'bilby_incorrect_psd_normalization')
def data_key_from_identity(identity):
    if not isinstance(identity, dict): return None, 'no identity in the config file'
    schema = str(identity.get('schema', ''))
    if schema.startswith('subsolar_injection'):
        a, g, i = identity.get('argv', {}), identity.get('gwss', {}), identity.get('inputs', {})
        f = dict(family='simulation', injection=a.get('injection'), m1=a.get('m1'), m2=a.get('m2'), chi=a.get('chi'), snr_target=a.get('snr_target'),
                 gwss={k: g.get(k) for k in _SIM_GWSS}, injection_table_sha256=i.get('table_sha256'), noise_curves=i.get('noise_curves'),
                 bilby_incorrect_psd_normalization=identity.get('bilby_incorrect_psd_normalization'))
    elif schema.startswith('ssm200308 uncalibrated') or schema.startswith('ssm200308 calibrated'):
        st, i = identity.get('settings', {}), identity.get('inputs', {})
        f = dict(family='real data', strain_sha256=i.get('strain_sha256'), psd_sha256=i.get('psd_sha256'), noise_test=st.get('noise_test'), **{k: st.get(k) for k in _REAL_SETTINGS})
    elif schema.startswith('event_protocol run identity'):
        st, i = identity.get('settings', {}), identity.get('inputs', {})
        f = dict(family='event protocol', strain_sha256=i.get('strain_sha256'), psd_sha256=i.get('psd_sha256'), **{k: st.get(k) for k in _PROTO_DATA + _PROTO_DATA_EXTRA})
    else: return None, 'unknown identity schema %r' % schema
    return hashlib.sha256(json.dumps(f, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()[:12], f

_SIM_PRIOR_GWSS = ('GWSS_DPRIOR', 'GWSS_MC_RANGE', 'GWSS_QMIN', 'GWSS_FREESKY', 'GWSS_DISTMARG', 'GWSS_FS', 'GWSS_FMAX')
_REAL_PRIOR = ('dmin', 'dmax', 'mc_lo', 'mc_hi', 'q_min', 'q_max', 'time_prior', 'flo', 'fmax', 'mass_prior', 'likelihood', 'sampler', 'sample', 'naccept', 'nlive')
_PROTO_SCHEMA = 'event_protocol run identity'
_PROTO_DATA = ('start', 'dur', 'trig', 'flo', 'fmax', 'fs', 'detectors', 'input_rate', 'decimation', 'transient_gates', 'cat2_gates', 'rolloff', 'highpass', 'psd_rule')
_PROTO_DATA_EXTRA = ('gate_half_width', 'gate_taper', 'gate_shape', 'bilby_incorrect_psd_normalization')
_PROTO_PRIOR = ('mc_lo', 'mc_hi', 'q_min', 'q_max', 'dmin', 'dmax', 'z_table', 'trig', 'time_prior', 'mass_prior', 'flo', 'fmax', 'fs', 'likelihood', 'sampler', 'sample', 'naccept',
                'nlive', 'check_point_delta_t')
def prior_key_from_identity(identity):
    if not isinstance(identity, dict): return None, 'no identity in the config file'
    schema = str(identity.get('schema', ''))
    if schema.startswith('subsolar_injection'):
        a, g = identity.get('argv', {}), identity.get('gwss', {})
        f = dict(family='simulation', gwss={k: g.get(k) for k in _SIM_PRIOR_GWSS}, nlive=a.get('nlive'),
                 constants='f_low 25 Hz; geocent time +-0.1 s; chirp mass +-0.2 % of the injection unless GWSS_MC_RANGE; dynesty acceptance-walk, naccept 60')
    elif schema.startswith('ssm200308 uncalibrated'):
        st = identity.get('settings', {}); f = dict(family='real data', **{k: st.get(k) for k in _REAL_PRIOR})
    elif schema.startswith('ssm200308 calibrated'):
        st, i = identity.get('settings', {}), identity.get('inputs', {}); cal, env = st.get('calibration'), i.get('calibration_envelope_sha256')
        if not (isinstance(cal, dict) and isinstance(env, dict) and env): return None, 'calibration settings or envelope hashes missing in a %s identity' % schema
        f = dict(family='real data, calibration sampled', calibration=cal, calibration_envelope_sha256=env, **{k: st.get(k) for k in _REAL_PRIOR})
    elif schema.startswith(_PROTO_SCHEMA):
        st = identity.get('settings', {}); f = dict(family='event protocol', **{k: st.get(k) for k in _PROTO_PRIOR})
    else: return None, 'unknown identity schema %r' % schema
    return hashlib.sha256(json.dumps(f, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()[:12], f

def _field_diff(a, b, p=''):
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in _field_diff(a.get(k), b.get(k), p + '.' + str(k) if p else str(k))]
    return [] if a == b else ['%s: %r vs %r' % (p, a, b)]

def load_result(path):
    raw = open(path, 'rb').read(); sha = hashlib.sha256(raw).hexdigest()
    try: r = json.loads(raw)
    except ValueError as e: raise EvidenceInputError('%s: not JSON (%s)' % (path, e))
    if not isinstance(r, dict): raise EvidenceInputError('%s: not a bilby result JSON (top level is not an object)' % path)
    bad = _bad_keys(r)
    if bad: raise EvidenceInputError('%s: refused, it has field(s) named *normalised*: %s (quote bilby log_evidence only)' % (path, ', '.join(bad[:5])))
    for k in ('log_evidence', 'log_evidence_err'):
        if k not in r: raise EvidenceInputError('%s: no %s (not a bilby result JSON?)' % (path, k))
    try: lz, lu = float(r['log_evidence']), float(r['log_evidence_err'])
    except (TypeError, ValueError): raise EvidenceInputError('%s: log_evidence / log_evidence_err not numbers' % path)
    if not (math.isfinite(lz) and math.isfinite(lu)): raise EvidenceInputError('%s: non-finite log_evidence %r or log_evidence_err %r' % (path, lz, lu))
    if lu < 0: raise EvidenceInputError('%s: negative log_evidence_err %r' % (path, lu))
    ln_noise = r.get('log_noise_evidence')
    if ln_noise is not None:
        try: ln_noise = float(ln_noise)
        except (TypeError, ValueError): raise EvidenceInputError('%s: log_noise_evidence not a number' % path)
        if not math.isfinite(ln_noise): raise EvidenceInputError('%s: non-finite log_noise_evidence %r' % (path, ln_noise))
    seed = r['sampler_kwargs'].get('seed') if isinstance(r.get('sampler_kwargs'), dict) else None
    label = r.get('label'); repeat_key = run_id = cfg = data_key = data_fields = prior_key = prior_fields = None; data_why = 'no config file'
    if label:
        cfg = os.path.join(os.path.dirname(os.path.abspath(path)), str(label) + '_config.json')
        if os.path.exists(cfg):
            try: cj = json.load(open(cfg))
            except ValueError as e: raise EvidenceInputError('%s: unreadable config file %s (%s)' % (path, cfg, e))
            repeat_key, run_id = cj.get('repeat_key'), cj.get('run_id')
            data_key, data_fields = data_key_from_identity(cj.get('identity'))
            prior_key, prior_fields = prior_key_from_identity(cj.get('identity'))
            if prior_key is None: prior_fields = None
            if data_key is None: data_why, data_fields = data_fields, None
            if run_id is not None and not (str(label).endswith('_id' + str(run_id)) or str(label).endswith('_id' + str(run_id)) or str(label).endswith(str(run_id))):
                raise EvidenceInputError('%s: config run_id %s does not match the label %s' % (path, run_id, label))
        else: cfg = None
    mxl = None
    post = r.get('posterior'); post = post.get('content', post) if isinstance(post, dict) else None
    if isinstance(post, dict) and 'log_likelihood' in post:
        try: a = np.asarray(post['log_likelihood'], dtype=float)
        except (TypeError, ValueError): raise EvidenceInputError('%s: posterior log_likelihood is not a list of numbers' % path)
        if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)): raise EvidenceInputError('%s: posterior log_likelihood empty, not one-dimensional or non-finite' % path)
        mxl = float(a.max())
    return dict(path=path, sha256=sha, label=label, log_evidence=lz, log_evidence_err=lu, log_noise_evidence=ln_noise, seed=seed, repeat_key=repeat_key, run_id=run_id, config=cfg,
                data_key=data_key, data_fields=data_fields, data_key_missing=(None if data_key else data_why), prior_key=prior_key, prior_fields=prior_fields, max_log_likelihood=mxl)

def combine_records(records, noise_tol=1e-6, allow_missing_config=False, allow_missing_seed=False):
    if not records: raise EvidenceInputError('no result files given (missing model?)')
    shas = [r['sha256'] for r in records]
    if len(set(shas)) != len(shas): raise EvidenceInputError('a result file is given twice (identical sha256): %s' % sorted({r['path'] for r in records if shas.count(r['sha256']) > 1}))
    seeds = [r['seed'] for r in records if r['seed'] is not None]
    if len(set(seeds)) != len(seeds): raise EvidenceInputError('two repeats have the same sampler seed %s: not independent repeats' % sorted(seeds))
    noseed = [r['path'] for r in records if r['seed'] is None]
    if noseed and not allow_missing_seed: raise EvidenceInputError('%d member(s) have no sampler seed, so their independence cannot be checked: %s; give --allow-missing-seed to combine them anyway' % (len(noseed), noseed))
    nz = [r['log_noise_evidence'] for r in records if r['log_noise_evidence'] is not None]
    if nz and max(nz) - min(nz) > noise_tol: raise EvidenceInputError('repeats have different log_noise_evidence (different data?): spread %.3g > %.3g' % (max(nz) - min(nz), noise_tol))
    keys = [r['repeat_key'] for r in records if r['repeat_key'] is not None]
    if len(set(keys)) > 1: raise EvidenceInputError('repeats have different repeat_key in their config files (configurations differ beyond seed/npool): %s' % sorted(set(keys)))
    nocfg = [r['path'] for r in records if r['repeat_key'] is None]
    if nocfg and not allow_missing_config:
        raise EvidenceInputError('%d of %d member(s) have no <label>_config.json with a repeat_key beside the result, so the same-configuration check is impossible: %s; '
                                 'give --allow-missing-config to combine them anyway' % (len(nocfg), len(records), nocfg))
    dks = sorted({r['data_key'] for r in records if r['data_key']})
    if len(dks) > 1:
        d0 = next(r for r in records if r['data_key'] == dks[0]); d1 = next(r for r in records if r['data_key'] == dks[1])
        raise EvidenceInputError('repeats are on different data (data keys %s); differing fields: %s' % (dks, _field_diff(d0['data_fields'], d1['data_fields'])[:8]))
    pks = sorted({r['prior_key'] for r in records if r['prior_key']})
    if len(pks) > 1:
        p0 = next(r for r in records if r['prior_key'] == pks[0]); p1 = next(r for r in records if r['prior_key'] == pks[1])
        raise EvidenceInputError('repeats have different common priors (prior keys %s); differing fields: %s' % (pks, _field_diff(p0['prior_fields'], p1['prior_fields'])[:8]))
    res = combine([r['log_evidence'] for r in records], [r['log_evidence_err'] for r in records])
    res.update(log_noise_evidence=(nz[0] if nz else None), files=[r['path'] for r in records], sha256=shas, labels=[r['label'] for r in records], seeds=[r['seed'] for r in records],
               repeat_key=(keys[0] if keys else None), config_files_found=sum(r['config'] is not None for r in records), allow_missing_config=bool(allow_missing_config),
               members_without_config=nocfg, allow_missing_seed=bool(allow_missing_seed), members_without_seed=noseed,
               data_key=(dks[0] if dks else None), members_without_data_key=[r['path'] for r in records if not r['data_key']],
               prior_key=(pks[0] if pks else None), members_without_prior_key=[r['path'] for r in records if not r['prior_key']])
    return res

def combine_files(paths, noise_tol=1e-6, allow_missing_config=False, allow_missing_seed=False):
    return combine_records([load_result(p) for p in paths], noise_tol, allow_missing_config, allow_missing_seed)

def pair_records(rec_a, rec_b, noise_tol=1e-6, allow_missing_config=False, allow_missing_seed=False):
    A = combine_records(rec_a, noise_tol, allow_missing_config, allow_missing_seed); B = combine_records(rec_b, noise_tol, allow_missing_config, allow_missing_seed)
    if set(r['sha256'] for r in rec_a) & set(r['sha256'] for r in rec_b): raise EvidenceInputError('the same result file is in both groups')
    nodk = [r['path'] for r in rec_a + rec_b if not r['data_key']]
    if nodk and not allow_missing_config:
        raise EvidenceInputError('%d member(s) have no data key (no config file with a known identity), so the same-data check of the pair is impossible: %s; '
                                 'give --allow-missing-config to pair them anyway' % (len(nodk), nodk))
    if A['data_key'] and B['data_key'] and A['data_key'] != B['data_key']:
        fa = next(r['data_fields'] for r in rec_a if r['data_key']); fb = next(r['data_fields'] for r in rec_b if r['data_key'])
        raise EvidenceInputError('the two groups are not on the same data (data key A %s, B %s): no paired Bayes factor; differing fields: %s'
                                 % (A['data_key'], B['data_key'], _field_diff(fa, fb)[:8]))
    nopk = [r['path'] for r in rec_a + rec_b if not r['prior_key']]
    if nopk and not allow_missing_config:
        raise EvidenceInputError('%d member(s) have no common-prior key (no config file with a known identity): %s; give --allow-missing-config to pair them anyway' % (len(nopk), nopk))
    if A['prior_key'] and B['prior_key'] and A['prior_key'] != B['prior_key']:
        qa = next(r['prior_fields'] for r in rec_a if r['prior_key']); qb = next(r['prior_fields'] for r in rec_b if r['prior_key'])
        raise EvidenceInputError('the two groups do not share the common priors (prior key A %s, B %s): no Bayes factor; only model-specific priors may differ; differing fields: %s'
                                 % (A['prior_key'], B['prior_key'], _field_diff(qa, qb)[:8]))
    if A['log_noise_evidence'] is not None and B['log_noise_evidence'] is not None and abs(A['log_noise_evidence'] - B['log_noise_evidence']) > noise_tol:
        raise EvidenceInputError('the two groups have different log_noise_evidence (%.6f vs %.6f): not the same data, no paired Bayes factor' % (A['log_noise_evidence'], B['log_noise_evidence']))
    return dict(ln_BF_A_over_B=A['log_evidence'] - B['log_evidence'], error=math.hypot(A['error'], B['error']), A=A, B=B, allow_missing_config=bool(allow_missing_config),
                data_key=(A['data_key'] if A['data_key'] == B['data_key'] else None), members_without_data_key=nodk,
                prior_key=(A['prior_key'] if A['prior_key'] == B['prior_key'] else None), members_without_prior_key=nopk,
                allow_missing_seed=bool(allow_missing_seed), module_sha256=MODULE_SHA256,
                rule='ln Z per group from combine(); ln BF = ln Z_A - ln Z_B, errors in quadrature (independent runs, no covariance term)')

def pair_files(paths_a, paths_b, noise_tol=1e-6, allow_missing_config=False, allow_missing_seed=False):
    return pair_records([load_result(p) for p in paths_a], [load_result(p) for p in paths_b], noise_tol, allow_missing_config, allow_missing_seed)

UNRESOLVED_GAP, UNRESOLVED_SHARE = 1.0, 0.10
CHI2_P_MIN = 0.01
def posterior_log_likelihood(path):
    try: r = json.load(open(path))
    except ValueError as e: raise EvidenceInputError('%s: not JSON (%s)' % (path, e))
    post = r.get('posterior') if isinstance(r, dict) else None; post = post.get('content', post) if isinstance(post, dict) else None
    if not (isinstance(post, dict) and 'log_likelihood' in post): raise EvidenceInputError('%s: no posterior log_likelihood' % path)
    try: a = np.asarray(post['log_likelihood'], dtype=float)
    except (TypeError, ValueError): raise EvidenceInputError('%s: posterior log_likelihood is not a list of numbers' % path)
    if a.ndim != 1 or a.size == 0 or not np.all(np.isfinite(a)): raise EvidenceInputError('%s: posterior log_likelihood empty, not one-dimensional or non-finite' % path)
    return a

def unresolved_status(records, combined, gap=UNRESOLVED_GAP, share_min=UNRESOLVED_SHARE):
    if not records: raise EvidenceInputError('no runs given')
    mx = [r.get('max_log_likelihood') for r in records]
    nomx = [r['path'] for r, m in zip(records, mx) if m is None]
    if nomx: raise EvidenceInputError('%d run(s) have no posterior log_likelihood, so the best-fit condition cannot be checked: %s' % (len(nomx), nomx))
    b = int(np.argmax(mx)); best = mx[b]; low = [j for j in range(len(records)) if mx[j] < best - gap]
    why_w, why_0, shares = [], [], {}
    if low:
        post = posterior_log_likelihood(records[b]['path'])
        if abs(float(post.max()) - best) > 1e-9: raise EvidenceInputError('%s: its posterior changed between reads (largest log-likelihood %.6f vs %.6f)' % (records[b]['path'], post.max(), best))
        for j in low:
            s = float(np.mean(post > mx[j])); shares[str(records[j]['label'])] = s
            txt = ('run %s: largest log-likelihood %.2f, more than %g below that of the best run %s (%.2f); the best run has %.2f %% of its posterior weight above %.2f'
                   % (records[j]['label'], mx[j], gap, records[b]['label'], best, 100*s, mx[j]))
            why_0.append('discrepant: ' + txt)
            if s >= share_min: why_w.append('discrepant: ' + txt + ', at least %g %%' % (100*share_min))
    if combined.get('chi2_p') is not None and combined['chi2_p'] < CHI2_P_MIN:
        m = 'set-level consistency: chi-square %.2f for %d degrees of freedom, p = %.4f < %g (log-evidences %s with errors %s)' % (combined['chi2'], combined['chi2_dof'], combined['chi2_p'], CHI2_P_MIN, combined['log_evidences'], combined['log_evidence_errs'])
        why_w.append(m); why_0.append(m)
    for i in range(0):
        for j in range(0):
            a, c = records[i], records[j]
            if False:
                m = 'runs %s / %s: evidences differ by more than twice their combined error (ln Z %.3f +- %.3f vs %.3f +- %.3f)' % (a['label'], c['label'], a['log_evidence'], a['log_evidence_err'], c['log_evidence'], c['log_evidence_err'])
                why_w.append(m); why_0.append(m)
    for f in combined.get('flags', []): why_w.append('module flag: ' + str(f)); why_0.append('module flag: ' + str(f))
    return dict(unresolved=bool(why_w), reasons=why_w, unresolved_without_weight_condition=bool(why_0), reasons_without_weight_condition=why_0,
                best_run=str(records[b]['label']), max_log_likelihood={str(r['label']): m for r, m in zip(records, mx)}, shares_above=shares, gap=gap, share_min=share_min,
                module_sha256=MODULE_SHA256, rule='Sec. II D: gap > %g and share >= %g; set-level chi-square p < %g; dominance flag' % (gap, share_min, CHI2_P_MIN))

def selftest():
    fails = []
    def check(ok, msg):
        print(('PASS ' if ok else 'FAIL ') + msg, flush=True)
        if not ok: fails.append(msg)
    def refused(fn, *a, **k):
        try: fn(*a, **k); return False, ''
        except EvidenceInputError as e: return True, str(e)
    r = combine([0.0]*19 + [4.0], [0.01]*20)
    check(abs(r['error'] - 0.7282540391165649*r['error_inflation']) < 1e-9 and r['error_inflation'] > 1 and r['quoted'] == 'scatter_Z' and abs(r['scatter_lnZ_error'] - 0.2) < 1e-12,
          'test fixture 19 x 0 + 1 x 4: error %.13f (scatter_Z; scatter_lnZ %.3f; propagated %.4f)' % (r['error'], r['scatter_lnZ_error'], r['propagated_error']))
    r = combine(np.log([2.0, 8.0]), [0.1, 0.1])
    check(abs(r['log_evidence'] - math.log(5.0)) < 1e-12 and r['error'] >= math.log(4)/2 - 1e-12, 'ln 2 / ln 8 -> ln 5 (%.12f); error %.6f >= ln4/2' % (r['log_evidence'], r['error']))
    check(abs(r['scatter_Z_error'] - 0.6) < 1e-12 and abs(r['scatter_lnZ_error'] - math.log(4)/2) < 1e-12, 'two repeats: scatter_Z 0.6 (exact), scatter_lnZ ln4/2 kept as the conservative term')
    r = combine([-6121550.0], [0.15]); check(r['K'] == 1 and r['error'] == 0.15 and r['quoted'].startswith('single'), 'single run: propagated error quoted and flagged')
    for bad in (([], []), ([1.0, float('nan')], [0.1, 0.1]), ([1.0], [-0.1]), ([1.0, 2.0], [0.1]), ([[1.0]], [[0.1]])):
        ok, m = refused(combine, *bad); check(ok, 'combine refuses invalid input %s' % (bad,))
    d = tempfile.mkdtemp(prefix='evidence_combine_selftest_', dir=os.environ.get('SCR') or None)
    def ident(inj='NS', rec='NS', seed=None, draw='686', gates=None, real=False, **pri):
        base = ident0(inj, rec, seed, draw, gates, real)
        if real: base['settings'].update(dict(dict(dmin=5.0, dmax=300.0, mc_lo=0.349, mc_hi=0.357, q_min=0.125, q_max=1.0, time_prior='trig +- 0.1 s', mass_prior='UIC',
                                                    likelihood='MB, phase marginalised, distance sampled', sampler='dynesty', sample='acceptance-walk', naccept=60, nlive=1000), **pri))
        else:
            for k, v in pri.items():
                if k == 'nlive': base['argv']['nlive'] = v
                else: base['gwss'][k] = v
        return base
    def ident0(inj='NS', rec='NS', seed=None, draw='686', gates=None, real=False):
        if real: return dict(schema='ssm200308 uncalibrated run identity 1', settings=dict(model=rec, spin_bound=0.05, gates=gates, gate_half_width=1.0 if gates else None, gate_taper=0.5 if gates else None,
                             gate_shape='inverse Tukey' if gates else None, t0=1267724288, trig=1267725971.0234, start=1267724949, dur=1024, fs=4096.0, flo=25.0, fmax=1600.0, rolloff=0.4,
                             highpass='Butterworth order 8, 15 Hz, sosfiltfilt', bilby_incorrect_psd_normalization='', seed=seed),
                             inputs=dict(strain_sha256=dict(H1='a'*64, L1='b'*64, V1='c'*64), psd_sha256=dict(H1='d'*64, L1='e'*64, V1='f'*64), table_sha256=('9'*64 if rec == 'NS' else None)))
        return dict(schema='subsolar_injection run identity 1', argv=dict(m1=0.5, m2=0.3, chi=0.0, snr_target=9.0, injection=inj, recovery=rec, nlive=1000, npool=4),
                    gwss=dict(GWSS_INJ_DRAW=(draw if inj == 'NS' else None), GWSS_INJ_EXT='4.0143,1.0136,0.6,0.4,1.0,1446995943.362', GWSS_FS='4096', GWSS_FMAX='2048', GWSS_DPRIOR='10,1000',
                              GWSS_TABLE='lambda_table_nucleonic_stdcrust_earlier.npz', GWSS_NSAMAX=('0.05' if rec == 'NS' else None), GWSS_SAMPLER_SEED=seed),
                    bilby_incorrect_psd_normalization='', inputs=dict(table_sha256='7'*64, rectable_sha256='7'*64, noise_curves=dict(H1='x', L1='x', V1='y')))
    def wr(name, lz, lu, seed, noise=-1234567.25, label=None, extra=None, cfg=None):
        rr = dict(label=label or name, log_evidence=lz, log_evidence_err=lu, log_noise_evidence=noise, sampler_kwargs=dict(seed=seed, nlive=1000)); rr.update(extra or {})
        p = os.path.join(d, name + '_result.json'); open(p, 'w').write(json.dumps(rr, allow_nan=True))
        if cfg: open(os.path.join(d, (label or name) + '_config.json'), 'w').write(json.dumps(cfg))
        return p
    P = [wr('f%d' % k, v, 0.01, seed=k, label='f%d_idr%d' % (k, k), cfg=dict(run_id='r%d' % k, repeat_key='same')) for k, v in enumerate([0.0]*19 + [4.0])]
    r = combine_files(P); check(abs(r['error'] - 0.7282540391165649*r['error_inflation']) < 1e-9 and r['repeat_key'] == 'same', 'combine_files on the 20 fixture files: error %.10f' % r['error'])
    ra = combine([0.0, 0.6], [0.2, 0.2]); check(abs(ra['error'] - 0.3*math.sqrt(4.5)) < 1e-12, ': a check example, repeats 0 and 0.6 (+- 0.2): error %.6f = 0.3 x sqrt(4.5) = 0.636396' % ra['error'])
    ok, m = refused(combine_files, P[:2] + P[:2]); check(ok and 'twice' in m, 'duplicate files refused')
    ok, m = refused(combine_files, [P[0]]*16 + [P[1]]*16); check(ok and 'twice' in m, 'the same two files passed 16 times each refused (no stronger conclusion from copies)')
    ok, m = refused(combine_files, [P[0], wr('dupseed', 0.1, 0.01, seed=0, label='dupseed_idq', cfg=dict(run_id='q', repeat_key='same'))]); check(ok and 'same sampler seed' in m, 'duplicate seed refused')
    ns_ = wr('noseed', 0.2, 0.01, seed=None, label='noseed_idn', cfg=dict(run_id='n', repeat_key='same'))
    ok, m = refused(combine_files, [P[0], ns_]); check(ok and 'allow-missing-seed' in m, 'member without a seed refused')
    r = combine_files([P[0], ns_], allow_missing_seed=True); check(r['allow_missing_seed'] and r['members_without_seed'] == [ns_], 'with allow_missing_seed the group combines and records it')
    nc = wr('nocfg', 0.3, 0.01, seed=77)
    ok, m = refused(combine_files, [P[0], nc]); check(ok and 'allow-missing-config' in m, 'member without a config refused')
    r = combine_files([P[0], nc], allow_missing_config=True); check(r['allow_missing_config'] and r['members_without_config'] == [nc], 'with allow_missing_config the group combines and records it')
    ok, m = refused(combine_files, [P[0], wr('othercfg', 0.0, 0.01, seed=78, label='othercfg_ido', cfg=dict(run_id='o', repeat_key='different'))]); check(ok and 'repeat_key' in m, 'different repeat_key refused')
    ok, m = refused(combine_files, [P[0], wr('otherdata', 0.0, 0.01, seed=79, noise=-1234500.0, label='otherdata_idt', cfg=dict(run_id='t', repeat_key='same'))]); check(ok and 'log_noise_evidence' in m, 'different data (noise evidence) refused')
    ok, m = refused(load_result, wr('norm', 0.0, 0.01, seed=80, extra=dict(lst=[0]*100 + [dict(ln_Z_normalised=1.0)]))); check(ok and '[100]' in m, 'normalised key at list index 100 refused')
    ok, m = refused(load_result, wr('nanz', float('nan'), 0.01, seed=81)); check(ok and 'non-finite' in m, 'non-finite log_evidence refused')
    ok, m = refused(load_result, wr('nann', 0.0, 0.01, seed=82, noise=float('inf'))); check(ok and 'log_noise_evidence' in m, 'non-finite log_noise_evidence refused')
    ok, m = refused(load_result, wr('badid', 0.0, 0.01, seed=83, label='run_idAAA', cfg=dict(run_id='BBB', repeat_key='same'))); check(ok and 'does not match' in m, 'config run_id not matching the label refused')
    ok, m = refused(combine_files, []); check(ok, 'empty group (missing model) refused')
    B = [wr('b%d' % k, -2.0 + 0.05*k, 0.1, seed=500 + k, label='b%d_idb%d' % (k, k), cfg=dict(run_id='b%d' % k, repeat_key='other_model')) for k in range(3)]
    ok, m = refused(pair_files, P, B); check(ok and 'no data key' in m, 'H1: a pair whose configs carry no identity (no data key) is refused')
    for k in range(20): open(os.path.join(d, 'f%d_idr%d_config.json' % (k, k)), 'w').write(json.dumps(dict(run_id='r%d' % k, repeat_key='same', identity=ident('NS', 'NS', seed=k))))
    for k in range(3): open(os.path.join(d, 'b%d_idb%d_config.json' % (k, k)), 'w').write(json.dumps(dict(run_id='b%d' % k, repeat_key='other_model', identity=ident('NS', 'PBHlow', seed=500 + k))))
    pr = pair_files(P, B); a, b = combine_files(P), combine_files(B)
    check(pr['data_key'] is not None and pr['data_key'] == a['data_key'] == b['data_key'], 'H1: NS injection recovered with NS and with PBHlow share the data key %s (recovery and prior may differ)' % pr['data_key'])
    check(abs(pr['ln_BF_A_over_B'] - (a['log_evidence'] - b['log_evidence'])) < 1e-12 and abs(pr['error'] - math.hypot(a['error'], b['error'])) < 1e-12, 'pair ln BF = %.6f +- %.6f (difference, quadrature)' % (pr['ln_BF_A_over_B'], pr['error']))
    ok, m = refused(pair_files, P, P[:1]); check(ok and 'both groups' in m, 'pair with a file in both groups refused')
    MA = [wr('mA%d' % k, 3.0 + 0.01*k, 0.1, seed=600 + k, noise=-40.5, label='mA%d_idma%d' % (k, k), cfg=dict(run_id='ma%d' % k, repeat_key='nsinj_nsrec', identity=ident('NS', 'NS', seed=600 + k))) for k in range(2)]
    MB = [wr('mB%d' % k, 3.1 + 0.01*k, 0.1, seed=700 + k, noise=-40.5, label='mB%d_idmb%d' % (k, k), cfg=dict(run_id='mb%d' % k, repeat_key='pbhinj_pbhlowrec', identity=ident('PBH', 'PBHlow', seed=700 + k))) for k in range(2)]
    ok, m = refused(pair_files, MA, MB); check(ok and 'not on the same data' in m and 'injection' in m, 'H1: NS-injection vs PBH-injection pair refused although both have ln Z(noise) = -40.5 (%s)' % m[-120:])
    MC = [wr('mC%d' % k, 3.05, 0.1, seed=800 + k, noise=-40.5, label='mC%d_idmc%d' % (k, k), cfg=dict(run_id='mc%d' % k, repeat_key='nsinj_pbhlowrec', identity=ident('NS', 'PBHlow', seed=800 + k))) for k in range(2)]
    pr = pair_files(MA, MC); check(pr['data_key'] == combine_files(MA)['data_key'], 'H1: the matching pair (same NS injection, NS vs PBHlow recovery) is accepted')
    MD = [wr('mD0', 3.0, 0.1, seed=900, noise=-40.5, label='mD0_idmd0', cfg=dict(run_id='md0', repeat_key='nsinj_pbhlowrec_draw738', identity=ident('NS', 'PBHlow', seed=900, draw='738')))]
    ok, m = refused(pair_files, MA, MD); check(ok and 'GWSS_INJ_DRAW' in m, 'H1: a pair with a different injected EOS draw refused')
    ok, m = refused(combine_files, [MA[0], wr('mE0', 3.0, 0.1, seed=950, noise=-40.5, label='mE0_idme0', cfg=dict(run_id='me0', repeat_key='nsinj_nsrec', identity=ident('NS', 'NS', seed=950, draw='660')))])
    check(ok and 'different data' in m, 'H1: a repeat group spanning two data keys refused (even with the same repeat_key text)')
    RG = [wr('rg%d' % k, -10.0 + 0.1*k, 0.1, seed=1000 + k, noise=-5.0, label='rg%d_idrg%d' % (k, k), cfg=dict(run_id='rg%d' % k, repeat_key='ns_gated', identity=ident(rec='NS', seed=1000 + k, gates={'H1': [514.0]}, real=True))) for k in range(2)]
    RU = [wr('ru%d' % k, -10.2, 0.1, seed=1100 + k, noise=-5.0, label='ru%d_idru%d' % (k, k), cfg=dict(run_id='ru%d' % k, repeat_key='pbh_ungated', identity=ident(rec='PBHlow', seed=1100 + k, gates=None, real=True))) for k in range(2)]
    ok, m = refused(pair_files, RG, RU); check(ok and 'gates' in m, 'H1: real data, gated NS vs ungated PBH refused although ln Z(noise) is equal in the fixture')
    RP = [wr('rp%d' % k, -10.2, 0.1, seed=1200 + k, noise=-5.0, label='rp%d_idrp%d' % (k, k), cfg=dict(run_id='rp%d' % k, repeat_key='pbh_gated', identity=ident(rec='PBHlow', seed=1200 + k, gates={'H1': [514.0]}, real=True))) for k in range(2)]
    pr = pair_files(RG, RP); check(pr['data_key'] is not None, 'H1: real data, gated NS vs gated PBHlow (same data, different model) accepted')
    nk = wr('nk0', -10.1, 0.1, seed=1300, noise=-5.0, label='nk0_idnk0', cfg=dict(run_id='nk0', repeat_key='x', identity=dict(schema='something_else')))
    ok, m = refused(pair_files, RG, [nk]); check(ok and 'no data key' in m, 'H1: a member with an unknown identity schema has no data key -> pair refused')
    pr = pair_files(RG, [nk], allow_missing_config=True); check(pr['members_without_data_key'] == [nk] and pr['data_key'] is None, 'H1: with allow_missing_config the pair is formed and the member without a data key is recorded')
    def grp(tag, n, **kw):
        return [wr('%s%d' % (tag, k), 1.0 + 0.01*k, 0.1, seed=abs(hash(tag)) % 100000 + k, noise=-40.5 if not kw.get('real') else -5.0, label='%s%d_id%s%d' % (tag, k, tag, k),
                   cfg=dict(run_id='%s%d' % (tag, k), repeat_key=tag, identity=ident(**kw))) for k in range(n)]
    S0 = grp('pns', 2, inj='NS', rec='NS', GWSS_NSAMAX='0.05')
    ok, m = refused(pair_files, S0, grp('pdp', 2, inj='NS', rec='PBHlow', GWSS_DPRIOR='10,600')); check(ok and 'common priors' in m and 'GWSS_DPRIOR' in m, 'H2: simulation pair with distance prior 10-1000 vs 10-600 Mpc refused (%s)' % m[-90:])
    ok, m = refused(pair_files, S0, grp('pmc', 2, inj='NS', rec='PBHlow', GWSS_MC_RANGE='0.33,0.34')); check(ok and 'GWSS_MC_RANGE' in m, 'H2: different chirp-mass bounds refused')
    ok, m = refused(pair_files, S0, grp('pq', 2, inj='NS', rec='PBHlow', GWSS_QMIN='0.125')); check(ok and 'GWSS_QMIN' in m, 'H2: different mass-ratio bound refused')
    ok, m = refused(pair_files, S0, grp('psky', 2, inj='NS', rec='PBHlow', GWSS_FREESKY='1')); check(ok and 'GWSS_FREESKY' in m, 'H2: fixed vs free sky refused')
    ok, m = refused(pair_files, S0, grp('pdm', 2, inj='NS', rec='PBHlow', GWSS_DISTMARG='1')); check(ok and 'GWSS_DISTMARG' in m, 'H2: different distance marginalisation refused')
    ok, m = refused(pair_files, S0, grp('pnl', 2, inj='NS', rec='PBHlow', nlive=500)); check(ok and 'nlive' in m, 'H2: different nlive refused')
    pr = pair_files(S0, grp('pok', 2, inj='NS', rec='PBHlow', GWSS_PBHAMAX='0.9', GWSS_SPIN_PRIOR='uniform', GWSS_RECTABLE='other.npz'))
    check(pr['prior_key'] is not None and pr['data_key'] is not None, 'H2: model-specific differences (recovery, spin bound and shape, recovery table) accepted')
    R3 = grp('r300', 2, real=True, rec='NS', gates={'H1': [514.0]}); R6 = grp('r600', 2, real=True, rec='PBHlow', gates={'H1': [514.0]}, dmax=600.0)
    ok, m = refused(pair_files, R3, R6); check(ok and 'dmax' in m, 'H2: real data, NS at 5-300 Mpc vs PBHlow at 5-600 Mpc refused (%s)' % m[-70:])
    R6b = grp('r600b', 2, real=True, rec='NS', gates={'H1': [514.0]}, dmax=600.0); pr = pair_files(R6b, R6); check(pr['prior_key'] is not None, 'H2: real data, both at 5-600 Mpc accepted')
    ok, m = refused(pair_files, R3, grp('rfl', 1, real=True, rec='PBHlow', gates={'H1': [514.0]}, mc_lo=0.35)); check(ok and 'mc_lo' in m, 'H2: real data, different chirp-mass bound refused')
    rx = wr('r300x0', 1.0, 0.1, seed=4242, noise=-5.0, label='r300x0_idr300x0', cfg=dict(run_id='r300x0', repeat_key='r300', identity=ident(real=True, rec='NS', gates={'H1': [514.0]}, nlive=500)))
    ok, m = refused(combine_files, [R3[0], rx]); check(ok and 'common priors' in m, 'H2: a repeat group with different common priors refused (same repeat_key text, nlive 1000 vs 500)')
    def pident(model='NS', seed=1, **ov):
        st = dict(code='event_protocol', model=model, spin_bound=0.05, fmax=1600.0, flo=25.0, fs=4096.0, dur=1024, start=1267724949, trig=1267725971.0234, mc_lo=0.349, mc_hi=0.357,
                  q_min=0.125, q_max=1.0, dmin=5.0, dmax=300.0, z_table=dict(cosmology='Planck15', nodes=2951), detectors=['H1', 'L1', 'V1'], input_rate=dict(H1=4096, L1=4096, V1=4096), decimation=None,
                  transient_gates={'H1': [514.25]}, cat2_gates=None, gate_half_width=1.0, gate_taper=0.5, gate_shape='inverse Tukey', rolloff=0.4, highpass='Butterworth order 8, 15 Hz',
                  psd_rule=dict(method='bilby_pipe median Welch'), bilby_incorrect_psd_normalization='', likelihood='MB, phase marginalised', time_prior='trig +- 0.1 s', mass_prior='UIC',
                  spin_prior='AlignedSpin', waveform=('NS waveform' if model == 'NS' else 'BH waveform'), sampler='dynesty', sample='acceptance-walk', naccept=60, nlive=1000, npool=4,
                  check_point_delta_t=900, seed=seed)
        st.update(ov)
        return dict(schema='event_protocol run identity 1', settings=st, versions=dict(bilby='2.8.1'),
                    inputs=dict(code_sha256='c'*64, table_sha256=('t'*64 if model == 'NS' else None), psd_sha256=dict(H1='p'*64, L1='q'*64, V1='r'*64), strain_sha256=dict(H1='s'*64, L1='u'*64, V1='v'*64)))
    def pgrp(tag, model, n=2, **ov):
        return [wr('%s%d' % (tag, k), -10.0 + 0.01*k, 0.1, seed=7000 + abs(hash(tag)) % 1000 * 10 + k, noise=-5.0, label='%s%d_id%s%d' % (tag, k, tag, k),
                   cfg=dict(run_id='%s%d' % (tag, k), repeat_key=tag, identity=pident(model, seed=7000 + k, **ov))) for k in range(n)]
    PN = pgrp('pr_ns', 'NS'); PB = pgrp('pr_bh', 'BH')
    pr = pair_files(PN, PB); check(pr['data_key'] is not None and pr['prior_key'] is not None and not pr['members_without_data_key'],
                                   'protocol schema: NS vs BH on the same data and common priors accepted without allow_missing_config (data key %s, prior key %s)' % (pr['data_key'], pr['prior_key']))
    pr = pair_files(PN, pgrp('pr_bh_chi', 'BH', spin_bound=0.9)); check(pr['prior_key'] is not None, 'protocol schema: model-specific spin bound differs -> accepted')
    for tag, ov, field, why in (('pr_nog', dict(transient_gates=None), 'transient_gates', 'same data'), ('pr_cat2', dict(cat2_gates={'L1': [100.0]}), 'cat2_gates', 'same data'),
                                ('pr_seg', dict(start=1267724950), 'start', 'same data'), ('pr_dur', dict(dur=512), 'dur', 'same data'),
                                ('pr_det', dict(detectors=['H1', 'L1']), 'detectors', 'same data'), ('pr_dmax', dict(dmax=600.0), 'dmax', 'common priors'),
                                ('pr_mc', dict(mc_lo=0.35, mc_hi=0.356), 'mc_lo', 'common priors'), ('pr_nl', dict(nlive=500), 'nlive', 'common priors')):
        ok, m = refused(pair_files, PN, pgrp(tag, 'BH', **ov)); check(ok and why in m and field in m, 'protocol schema: different %s refused (%s)' % (field, why))
    ok, m = refused(pair_files, PN, [wr('pr_hash0', -10.2, 0.1, seed=7999, noise=-5.0, label='pr_hash0_idph0', cfg=dict(run_id='ph0', repeat_key='ph', identity=dict(pident('BH', seed=7999),
                    inputs=dict(pident('BH')['inputs'], strain_sha256=dict(H1='z'*64, L1='u'*64, V1='v'*64)))))])
    check(ok and 'strain_sha256' in m, 'protocol schema: different strain hash refused')
    def v6ident(seed, env='e', cal=True, **pri):
        b = ident(rec='NS', seed=seed, gates={'H1': [514.0]}, real=True, **pri); b['schema'] = 'ssm200308 calibrated run identity 1'
        if cal: b['settings']['calibration'] = dict(model='bilby CubicSpline, sampled', nodes=10, fmin=25.0, fmax=1600.0, correction_type=dict(H1='data', L1='data', V1='template'))
        b['inputs']['calibration_envelope_sha256'] = dict(H1=env*64, L1='l'*64, V1='w'*64)
        return b
    def v6grp(tag, n=2, rec='NS', **kw):
        out = []
        for k in range(n):
            idn = v6ident(5000 + k, **kw); idn['settings']['model'] = rec
            out.append(wr('%s%d' % (tag, k), -10.0 + 0.01*k, 0.1, seed=5000 + abs(hash(tag)) % 1000 * 10 + k, noise=-5.0, label='%s%d_id%s%d' % (tag, k, tag, k), cfg=dict(run_id='%s%d' % (tag, k), repeat_key=tag, identity=idn)))
        return out
    V6N = v6grp('v6ns'); CAL_B = v6grp('v6bh', rec='PBHlow')
    pr = pair_files(V6N, CAL_B); check(pr['data_key'] is not None and pr['prior_key'] is not None, 'schema: calibrated NS vs calibrated PBHlow on the same data accepted')
    dk3 = data_key_from_identity(ident(rec='NS', gates={'H1': [514.0]}, real=True))[0]; dk6 = data_key_from_identity(v6ident(1))[0]
    pk3 = prior_key_from_identity(ident(rec='NS', gates={'H1': [514.0]}, real=True))[0]; pk6 = prior_key_from_identity(v6ident(1))[0]
    check(dk3 == dk6 and pk3 != pk6 and pk6 is not None, 'schema: same data key as on the same data (%s), different common-prior key (calibration)' % dk6)
    ok, m = refused(pair_files, V6N, RP); check(ok and 'common priors' in m and 'calibration' in m, 'schema: calibrated NS vs uncalibrated PBHlow refused (%s)' % m[-60:])
    ok, m = refused(pair_files, V6N, v6grp('v6env', rec='PBHlow', env='z')); check(ok and 'calibration_envelope_sha256' in m, 'schema: different calibration envelopes refused')
    k, why = prior_key_from_identity(v6ident(1, cal=False)); check(k is None and 'calibration' in why, 'schema: identity without calibration settings has no common-prior key')
    def CR(recs): return combine_records(recs, allow_missing_config=True)
    def urun(name, lz, lnl, seed, lu=0.15):
        return load_result(wr(name, lz, lu, seed=seed, noise=-5.0, label=name, extra=dict(posterior=dict(content=dict(log_likelihood=[float(x) for x in lnl])))))
    base = list(np.linspace(20.0, 34.5, 996))
    A = urun('ua', -10.0, base + [40.0, 39.0, 38.0, 37.0], 61); B = urun('ub', -10.1, list(np.linspace(20.0, 34.5, 1000)), 62)
    st = unresolved_status([A, B], CR([A, B]))
    check(not st['unresolved'] and st['unresolved_without_weight_condition'] and abs(st['shares_above']['ub'] - 0.004) < 1e-12 and st['best_run'] == 'ua',
          'rule: gap 5.5, best run has 0.4 %% above the other run\'s best -> resolved; unresolved without the weight condition (%s)' % st['reasons_without_weight_condition'])
    A2 = urun('ua2', -10.0, list(np.linspace(20.0, 34.5, 800)) + list(np.linspace(35.0, 40.0, 200)), 63)
    st = unresolved_status([A2, B], CR([A2, B])); check(st['unresolved'] and st['unresolved_without_weight_condition'] and abs(st['shares_above']['ub'] - 0.2) < 1e-12, 'rule: share 20 % -> unresolved in both readings')
    A3 = urun('ua3', -10.0, list(np.linspace(20.0, 34.5, 900)) + list(np.linspace(35.0, 40.0, 100)), 64)
    st = unresolved_status([A3, B], CR([A3, B])); check(st['unresolved'] and abs(st['shares_above']['ub'] - 0.1) < 1e-12, 'rule: share exactly 10 % -> unresolved (at least 10 %)')
    A4 = urun('ua4', -10.0, list(np.linspace(20.0, 35.4, 1000)), 65)
    st = unresolved_status([A4, B], CR([A4, B])); check(not st['unresolved'] and not st['unresolved_without_weight_condition'], 'rule: gap 0.9 -> resolved in both readings')
    A5 = urun('ua5', -9.0, list(np.linspace(20.0, 34.5, 1000)), 66, lu=0.2); B5 = urun('ub5', -10.0, list(np.linspace(20.0, 34.4, 1000)), 67, lu=0.2)
    st = unresolved_status([A5, B5], CR([A5, B5])); check(st['unresolved'] and st['unresolved_without_weight_condition'] and any('set-level consistency' in x for x in st['reasons']),
                                                                 'rule: evidences 1.0 apart with errors 0.2 -> chi-square 12.5, p 4e-4 -> unresolved in both readings')
    cc = combine([-10.0, -10.6], [0.2, 0.2]); check(abs(cc['chi2'] - 4.5) < 1e-9 and cc['chi2_dof'] == 1 and abs(cc['error_inflation'] - math.sqrt(4.5)) < 1e-9, ': two runs 0.6 apart, errors 0.2: chi2 4.5, inflation sqrt(4.5)')
    c1 = combine([-10.0], [0.2]); check(c1['chi2'] is None and c1['error_inflation'] == 1.0 and c1['chi2_p'] is None, ': single run: no chi-square, no inflation')
    c0 = combine([-10.0, -10.1], [0.2, 0.2]); check(c0['error_inflation'] == 1.0 and abs(c0['error'] - max(c0['propagated_error'], c0['scatter_Z_error'], c0['scatter_lnZ_error'])) < 1e-12, ': chi2/dof < 1: no inflation')
    dd_ = 2.5758293035489*math.sqrt(2)*0.2
    lo = combine([-10.0, -10.0 - 0.99*dd_], [0.2, 0.2]); hi = combine([-10.0, -10.0 - 1.01*dd_], [0.2, 0.2]); check(lo['chi2_p'] > 0.01 and hi['chi2_p'] < 0.01, ': p = 0.01 boundary at 2.576 combined sigma for two runs')
    R4 = [urun('ra%d' % k, v, list(np.linspace(20.0, 34.5, 1000)), 80 + k, lu=0.2) for k, v in enumerate([-10.0, -10.0, -10.0, -10.6])]
    st4 = unresolved_status(R4, CR(R4)); check(not st4['unresolved'], ': four runs with one pair 0.6 apart (old pairwise rule: unresolved, absorbing) -> chi-square 6.75 for 3 dof, p 0.08 -> resolved')
    check(not any('inconsistent' in x for x in combine([-10.0, -12.0], [0.1, 0.1])['flags']), ': the scatter flag inconsistent is gone (the chi-square test replaces it)')
    C = urun('uc', -10.05, list(np.linspace(20.0, 34.5, 1000)), 68); st = unresolved_status([A, B, C], CR([A, B, C]))
    check(not st['unresolved'] and len(st['reasons_without_weight_condition']) == 2, 'rule: three runs, two below the gap with 0.4 % each -> resolved; two reasons without the weight condition')
    N = load_result(wr('unopost', -10.0, 0.15, seed=69, noise=-5.0, label='unopost'))
    ok, m = refused(unresolved_status, [A, N], CR([A, N])); check(ok and 'no posterior log_likelihood' in m, 'rule: a run without posterior log-likelihoods is refused')
    ok, m = refused(load_result, wr('ubadpost', -10.0, 0.15, seed=70, noise=-5.0, label='ubadpost', extra=dict(posterior=dict(content=dict(log_likelihood=[1.0, float('nan')]))))); check(ok and 'non-finite' in m, 'rule: a non-finite posterior log-likelihood is refused at load')
    r6 = 'event_protocol_earlier.py'
    if os.path.exists(r6):
        import ast
        tv = {}
        for node in ast.parse(open(r6).read()).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ('DATA_KEYS', 'PRIOR_KEYS'):
                tv[node.targets[0].id] = ast.literal_eval(node.value)
        check(tv.get('DATA_KEYS') == _PROTO_DATA and tv.get('PRIOR_KEYS') == _PROTO_PRIOR, 'protocol keys equal r6 DATA_KEYS and PRIOR_KEYS (%s)' % r6)
    print('RESULT evidence_combine selftest: %s (%d failures); module sha256 %s' % ('ALL PASS' if not fails else 'FAIL', len(fails), MODULE_SHA256), flush=True)
    return 1 if fails else 0

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == 'selftest': sys.exit(selftest())
    sys.exit('usage: python evidence_combine_earlier.py selftest   (import the module for combine / load_result / combine_files / pair_files)')
