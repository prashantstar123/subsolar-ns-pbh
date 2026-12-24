"""Post-analysis checks of one result of the S251112cm plan, mostly by reweighting its posterior samples.

The run's likelihood is first rebuilt through event_protocol.py from its <label>_config.json, with the calibration
prior of the run (set EP_CAL, and EP_ENVELOPES if the run had it, as for the run). The rebuilt run ID must equal the
saved one, and the rebuilt log-likelihood must equal the stored one at 20 posterior samples within 1e-6; otherwise the
program stops with exit status 2. A run repeated with the change of a check is rebuilt with that change.
Checks (first argument):
  restricted   ln Z_res - ln Z for priors restricted to optimal network SNR >= 6, 7 and 8 (sensitivity column)
  gatecheck    share of the signal's squared SNR inside the glitch and CBC_CAT2 gates, and the log-likelihood with
               and without the glitch gates at the best sample
  rotation     change of ln Z when the antenna patterns follow the Earth's rotation during the signal (800 samples,
               time grid doubled as a test); also the correction relative to the multibanded run
  mbfull       multibanded likelihood against the full frequency grid at all samples, and the full-grid reweighting
               correction ln mean exp(ln L_full - ln L_MB) with its bootstrap error
  specscale    spectra of the alarm bands rescaled to the whitened power of the analysed segment
  kappa        spin-induced quadrupole times the Hartle-Thorne ratio of kappa_ht_ratio.json (NS results)
  endsig_cut0.8, endsig_cut1.2, endsig_taper0.10, endsig_tidal6pn   NS signal end times 0.8 or 1.2, taper width
               0.10 fc, tidal phase to 6PN (NS results)
  endsig_fmax1024   likelihood band ending at 1024 Hz (every result)
  calibration  only with --cal flat: change of ln Z under a flat 10-node calibration prior (labelled sensitivity test)
  rotation_bs  rotation_bs A.json --other B.json: change of ln B_s from two rotation outputs
A reweighting check prints delta ln Z, its error, the effective sample size, the largest normalised weight and the
difference of the two halves (alternate samples); it is valid with effective size >= 100, largest weight < 0.05 and
halves within 0.05. Every decision line names the run ID and the checksum of the result file.
Usage: python post_checks.py CHECK RESULT_JSON --rawdirs RAWDIRS --work WORK --out PREFIX [--table T] [--if-needed]
       [--npost N] [--nrot 800] [--nprior 20000] [--nkappa N] [--kappa-file F] [--ncal 1000] [--ngrid 200] [--seed S]
Writes PREFIX.json, PREFIX.log (and PREFIX.npz) and never overwrites. With --if-needed a check whose outputs are
complete and current is skipped and stale outputs are moved aside. SCR sets the folder for temporary files.
"""
import sys, os, json, math, time, re, argparse, hashlib
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import event_protocol as EP
TABLE_DEFAULT = os.path.join(os.path.dirname(HERE), 'tables', EP.TABLE_NUC); NNODES, FMIN_NODES = 10, 25.0
MTSUN = 4.925490947641267e-06
def refuse(msg): print('REFUSED (post_checks): ' + msg, flush=True); raise SystemExit(2)
def _g(x): return repr(float(x))
def _sg(x): s = repr(float(x)); return s if s[0] == '-' or s == 'nan' else '+' + s
def _bind(B):
    rid, sha = B.get('run_id'), B.get('result_sha256')
    return (' | run %s result sha256 %s' % (rid, sha)) if (rid and sha) else ''
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def load_posterior(result_json):
    r = json.load(open(result_json)); post = r['posterior']; c = post['content'] if isinstance(post, dict) and 'content' in post else post
    return r, {k: np.asarray(v) for k, v in c.items() if isinstance(v, list) and len(v) and not isinstance(v[0], (dict, list, str))}
def rebuild(result_json, rawdirs, work, table=None, gated=True):
    r = json.load(open(result_json)); label = r['label']; cp = os.path.join(os.path.dirname(os.path.abspath(result_json)), label + '_config.json')
    if not os.path.exists(cp): refuse('%s: no config file %s' % (result_json, cp))
    cfg = json.load(open(cp)); ident = cfg.get('identity') or {}
    if str(ident.get('schema', '')).startswith('ssm200308 uncalibrated'):
        if not gated: refuse('the ungated rebuild of a result is not supported here (use an earlier program)')
        return rebuild_uncalibrated(result_json)
    if ident.get('schema') != EP.CAL_SCHEMA:
        if str(ident.get('schema', '')).startswith('event_protocol run identity'): refuse('%s: identity schema %r: a run of event_protocol r4-r9 (calibration not sampled); '
                                                                                             'check it with an earlier program' % (cp, ident.get('schema')))
        refuse('%s: identity schema %r is not that of the event protocol r10' % (cp, ident.get('schema')))
    if not os.environ.get('EP_CAL'): refuse('EP_CAL is not set: give EP_CAL (and EP_ENVELOPES, EP_CAL_CONVENTION if the run had them) as for the run; the rebuilt identity '
                                            'then proves that the same calibration envelopes are used')
    st = ident['settings']; d = EP.parse_label(label); tag = d['tag'].rsplit('_epf', 1)[0]
    env = dict(EP_MC_LO=repr(float(st['mc_lo'])), EP_MC_HI=repr(float(st['mc_hi'])), EP_DMAX=repr(float(st['dmax'])), EP_FMAX=repr(float(st['fmax'])),
               EP_ROLLOFF=repr(float(st['rolloff'])), EP_GATES=('1' if (st.get('transient_gates') and gated) else '0'))
    for k, v in env.items(): os.environ[k] = v
    if st.get('bilby_incorrect_psd_normalization'): os.environ['BILBY_INCORRECT_PSD_NORMALIZATION'] = st['bilby_incorrect_psd_normalization']
    else: os.environ.pop('BILBY_INCORRECT_PSD_NORMALIZATION', None)
    if st.get('change'): os.environ['EP_CHANGE'] = str(st['change'])
    else: os.environ.pop('EP_CHANGE', None)
    model, chi = st['model'], float(st['spin_bound']); tb = (table or TABLE_DEFAULT) if model == 'NS' else None
    R = EP.resolve(rawdirs, work, tag, model, chi, tb)
    if gated:
        ident2, rid, rk = EP.identity(R, st['nlive'], st['npool'], st['seed']); lab2 = R['label'] + '_seed%d_nl%d_id%s' % (int(st['seed']), int(st['nlive']), rid)
        same = rid == cfg['run_id'] and lab2 == label and EP._canon(ident2) == EP._canon(ident)
        print('REBUILD %s: run ID %s (config %s), label equal %s, identity equal %s -> %s' % (os.path.basename(result_json), rid, cfg['run_id'], lab2 == label,
              EP._canon(ident2) == EP._canon(ident), 'IDENTICAL CONFIGURATION' if same else 'MISMATCH'), flush=True)
        if not same: refuse('the rebuilt configuration differs from %s at %s' % (cp, ', '.join(EP._diff(ident, ident2)[:12])))
    like, priors, _, R = EP.build(rawdirs, work, tag, model, chi, tb, R=R)
    return dict(like=like, priors=priors, R=R, result=r, config=cfg, settings=st, env=env, run_id=cfg['run_id'], engine=os.path.basename(EP.__file__).rsplit('.py', 1)[0])
V3_HELPER = os.path.join(HERE, 'rebuild_uncalibrated_run.py')
def rebuild_uncalibrated(result_json):
    import importlib.util
    spec = importlib.util.spec_from_file_location('rebuild_uncalibrated_run', V3_HELPER); RB = importlib.util.module_from_spec(spec); spec.loader.exec_module(RB)
    ns = RB.rebuild_from_result(result_json)
    R = dict(FMAX=float(ns['FMAX']), TRIG=float(ns['TRIG']), DUR=float(ns['DUR']), START=float(ns['START']), DMAX=float(ns['DMAX']), GATES=ns['GATES'], label=ns['label'])
    return dict(like=ns['like'], priors=ns['priors'], R=R, result=ns['_result'], config=ns['_config'], settings=ns['_config']['identity']['settings'], run_id=ns['RUN_ID'],
                engine='ssm200308 uncalibrated (rebuild_uncalibrated_run, sha256 %s)' % sha256_file(V3_HELPER))
def do_rotation(a, B, post, keys, n):
    import bilby
    from bilby.gw.likelihood import base as BL
    like = B['like']; ifos = like.interferometers; M0 = np.logical_or.reduce([i.frequency_mask for i in ifos]); FR = ifos[0].frequency_array[M0]
    if not all(np.array_equal(i.frequency_array, ifos[0].frequency_array) for i in ifos): refuse('detectors with different frequency grids')
    w = like.waveform_generator; wa = {k: v for k, v in w.waveform_arguments.items() if k != 'frequencies'}; wa['frequencies'] = FR
    wg = bilby.gw.waveform_generator.WaveformGenerator(duration=w.duration, sampling_frequency=w.sampling_frequency, start_time=w.start_time, frequency_domain_source_model=w.frequency_domain_source_model,
                                                       parameter_conversion=w.parameter_conversion, waveform_arguments=wa)
    ROT = not getattr(a, 'static_only', False); m_ = min(a.nrot, n) if ROT else n
    idx = np.random.default_rng(1).choice(n, size=m_, replace=False) if m_ < n else np.arange(n); out = []
    for i in idx:
        p = point(post, keys, i); like.parameters.update(p); lmb = float(like.log_likelihood_ratio()); pol = wg.frequency_domain_strain(p)
        tc = p['geocent_time']; tau = 5/256*(MTSUN*p['chirp_mass'])**(-5/3)*(np.pi*FR)**(-8/3); dh = {'s': 0j, 'r': 0j, 'q': 0j}; hh = {'s': 0.0, 'r': 0.0, 'q': 0.0}
        for ifo in ifos:
            sel = ifo.frequency_mask[M0]; Mi = ifo.frequency_mask; Fi = FR[sel]
            S = ifo.power_spectral_density_array[Mi]; d = ifo.frequency_domain_strain[Mi]; T = ifo.strain_data.duration
            Kf = ifo.calibration_model.get_calibration_factor(Fi, **p)
            for mode in (('s', 'r', 'q') if ROT else ('s',)):
                if mode == 's':
                    Fp = ifo.antenna_response(p['ra'], p['dec'], tc, p['psi'], 'plus'); Fx = ifo.antenna_response(p['ra'], p['dec'], tc, p['psi'], 'cross'); dt = ifo.time_delay_from_geocenter(p['ra'], p['dec'], tc)
                else:
                    tt = tc - tau; grid = np.linspace(tt.min(), tt.max(), 200 if mode == 'r' else 400)
                    Fp = np.interp(tt, grid, [ifo.antenna_response(p['ra'], p['dec'], t, p['psi'], 'plus') for t in grid])
                    Fx = np.interp(tt, grid, [ifo.antenna_response(p['ra'], p['dec'], t, p['psi'], 'cross') for t in grid])
                    dt = np.interp(tt, grid, [ifo.time_delay_from_geocenter(p['ra'], p['dec'], t) for t in grid])
                if mode != 's': Fp, Fx, dt = Fp[sel], Fx[sel], dt[sel]
                h = (Fp*pol['plus'][sel] + Fx*pol['cross'][sel])*np.exp(-2j*np.pi*Fi*(tc - ifo.strain_data.start_time + dt))*Kf
                dh[mode] += 4/T*np.sum(np.conj(d)*h/S); hh[mode] += 4/T*np.sum(np.abs(h)**2/S)
        out.append((lmb, float(BL.ln_i0(abs(dh['s']))) - hh['s']/2, float(BL.ln_i0(abs(dh['r']))) - hh['r']/2 if ROT else np.nan, float(BL.ln_i0(abs(dh['q']))) - hh['q']/2 if ROT else np.nan))
    o = np.array(out); label = B['result']['label']; dmb = o[:, 1] - o[:, 0]; smb = float(np.max(np.abs(dmb))); amb = float(np.mean(np.abs(dmb)))
    mbpass = bool(smb < 0.05 and amb < 0.01)
    FG = rw_stats(dmb)
    if not ROT:
        print('RESULT mbfull %s: n %d, largest |dlnL| %s, mean |dlnL| %s, mean dlnL %s -> %s%s' % (label, len(o), _g(smb), _g(amb), _sg(float(np.mean(dmb))),
              'PASS' if mbpass else 'FAIL (the full-grid reweighting correction of the next line replaces the run; if it is not valid, the verdict is inconclusive)', _bind(B)), flush=True)
        print('RESULT fullgrid %s: n %d | delta ln Z = %s +- %s, ess %s, largest weight %s, halves %s -> %s%s' % (label, FG['n'], _sg(FG['delta_ln_z']), _g(FG['delta_ln_z_err']), _ess_txt(FG['ess'], FG['ess_ok']), _g(FG['max_weight']),
              _g(FG['halves_diff']), 'VALID' if FG['valid'] else 'NOT VALID (%s): if the full-grid check fails, the verdict is inconclusive' % '; '.join(FG['invalid_reasons']), _bind(B)), flush=True)
    else: print('ROTATION %s: the direct static likelihood minus the multibanded one at the %d rotation samples: largest |dlnL| %.3e, mean |dlnL| %.3e (information; the decision reads the mbfull check over all samples)' % (label, len(o), smb, amb), flush=True)
    if not ROT: return dict(nrot=int(len(o)), mb_full_max_abs=smb, mb_full_mean_abs=amb, mb_full_pass=mbpass, full_grid_correction=FG), dict(lnl_mb=o[:, 0], lnl_static=o[:, 1])
    dl = o[:, 2] - o[:, 1]; ww = np.exp(dl - dl.max()); lz = float(np.log(np.mean(ww)) + dl.max()); se = float(np.std(ww)/np.sqrt(len(ww))/np.mean(ww))
    dq = o[:, 3] - o[:, 1]; dq_mx = float(dq.max()); wq = np.exp(dq - dq_mx); lzq = float(np.log(np.mean(wq)) + dq_mx); gchg = abs(lzq - lz)
    seq = float(np.std(wq)/np.sqrt(len(wq))/np.mean(wq))
    qn = wq/wq.sum(); ess, ess_ok = _ess_check(wq); wmax = float(qn.max())
    halves = _halves_diff(dq, wq, dq_mx)
    why = [x for x, c in (('effective size %.0f < 100' % ess if ess < ESS_MIN else 'effective size < 100 (below 100 before rounding)', not ess_ok), ('largest normalised weight %.3f >= 0.05' % wmax, not wmax < 0.05), ('halves differ by %.3f >= 0.05' % halves, not halves < 0.05),
                           ('grid doubling changes the correction by %.3f >= 0.02' % gchg, not gchg < 0.02)) if c]
    valid = not why
    dj, dj2 = o[:, 3] - o[:, 0], o[:, 2] - o[:, 0]; RJ = rw_stats(dj, seed=7); RJ2 = rw_stats(dj2, seed=7); jchg = abs(RJ['delta_ln_z'] - RJ2['delta_ln_z']) if (RJ['n'] and RJ2['n']) else float('nan')
    jwhy = list(RJ['invalid_reasons']) + (['grid doubling changes the correction by %.3f >= 0.02' % jchg] if not jchg < 0.02 else [])
    print('RESULT rotation_mb %s: n %d | delta ln Z = %s +- %s, ess %s, largest weight %s, halves %s, grid doubling change %s -> %s%s' % (label, RJ['n'], _sg(RJ['delta_ln_z']), _g(RJ['delta_ln_z_err']), _ess_txt(RJ['ess'], RJ['ess_ok']), _g(RJ['max_weight']),
          _g(RJ['halves_diff']), _g(jchg), 'VALID' if not jwhy else 'NOT VALID (%s)' % '; '.join(jwhy), _bind(B)), flush=True)
    print('RESULT rotation %s: %d random samples: direct static minus multibanded max |%.3e| | rotating minus static: mean %+.4f, sd %.4f, range %+.3f..%+.3f | Delta ln Z = ln E[exp(dlnL)] = %s +- %s'
          ' | grid doubled %s (change %s) | ess %s, largest weight %s, halves %s -> %s%s' % (label, len(o), smb, dl.mean(), dl.std(), dl.min(), dl.max(), _sg(lzq), _g(seq), _sg(lzq), _g(gchg), _ess_txt(ess, ess_ok), _g(wmax), _g(halves),
          'VALID' if valid else 'NOT VALID (%s): include the rotation in a rerun, or the verdict is inconclusive' % '; '.join(why), _bind(B)), flush=True)
    return dict(nrot=int(len(o)), static_minus_mb_max_abs=smb, mb_full_mean_abs=amb, mb_full_pass=mbpass, full_grid_correction=FG, dlnl_mean=float(dl.mean()), dlnl_sd=float(dl.std()), dlnl_min=float(dl.min()), dlnl_max=float(dl.max()),
                delta_ln_z_200=lz, delta_ln_z_err_200=se, delta_ln_z=lzq, delta_ln_z_err=seq, grid_doubling_change=gchg, ess=ess, ess_ok=bool(ess_ok), max_weight=wmax, halves_diff=halves, valid=valid, invalid_reasons=why,
                method='an earlier program: t(f) = t_c - tau(f), 200-point time grid; Delta ln Z = ln E_post[exp(lnL_rot - lnL_static)]; both with the sample\'s calibration factor'), dict(lnl_mb=o[:, 0], lnl_static=o[:, 1], lnl_rot400=o[:, 3], lnl_rot=o[:, 2], idx=idx)
def rotation_bs(a_json, b_json):
    A, Bo = json.load(open(a_json)), json.load(open(b_json))
    if A.get('check') != 'rotation' or Bo.get('check') != 'rotation': refuse('both files must be outputs of the rotation check')
    d = A['output']['delta_ln_z'] - Bo['output']['delta_ln_z']; e = math.hypot(A['output']['delta_ln_z_err'], Bo['output']['delta_ln_z_err'])
    print('RESULT rotation change of ln B_s (%s minus %s): %+.4f +- %.4f' % (A['label'], Bo['label'], d, e), flush=True); return d, e
def param_keys(B, post):
    import bilby
    return [k for k in B['priors'].keys() if k in post and not isinstance(B['priors'][k], bilby.core.prior.Constraint)]
def point(post, keys, i): return {k: float(post[k][i]) for k in keys}
def check_stored(B, post, keys, idx):
    like = B['like']; d = []
    for i in idx: like.parameters.update(point(post, keys, i)); d.append(like.log_likelihood_ratio() - float(post['log_likelihood'][i]))
    m = float(np.max(np.abs(d))); print('CHECK rebuilt lnL against the stored posterior log_likelihood (%d samples): max |difference| %.3e' % (len(idx), m), flush=True)
    if not m < 1e-6: refuse('rebuilt log-likelihood differs from the stored values by %.3e' % m)
    return m
def snrs(B, p):
    like = B['like']; wp = like.waveform_generator.frequency_domain_strain(p); q = dict(p); q.update(like.get_sky_frame_parameters(q)); tot = like._CalculatedSNRs()
    for ifo in like.interferometers: tot += like.calculate_snrs(waveform_polarizations=wp, interferometer=ifo, parameters=q)
    return complex(tot.d_inner_h), float(np.real(tot.optimal_snr_squared))
def lse(x): m = np.max(x); return float(m + np.log(np.sum(np.exp(x - m))))
def kish(lw): w = np.exp(lw - np.max(lw)); return float(w.sum()**2/np.sum(w**2))
ESS_MIN, _LME_MIN = 100.0, sys.float_info.min
def _ess_check(w):
    w = np.asarray(w, float); s = float(np.sum(w))
    if not (math.isfinite(s) and s > 0): return float('nan'), False
    q = w/s; ess = float(1.0/np.sum(q**2))
    if abs(ess - ESS_MIN) <= 1e-9*ESS_MIN:
        # Only within the roundoff band around the cut: evaluate (sum w)^2/sum w^2 exactly on represented nonnegative weights.
        from fractions import Fraction
        ex = [Fraction(float(a_)) for a_ in w if a_ > 0]
        if not ex: return 0.0, False
        s1 = sum(ex); s2 = sum(x*x for x in ex)
        return float(s1*s1/s2), bool(s1*s1 >= Fraction(ESS_MIN)*s2)
    return ess, bool(math.isfinite(ess) and ess >= ESS_MIN)
def _ess_txt(ess, ess_ok):
    return _g(ess) + (' (<100)' if (not ess_ok and math.isfinite(ess) and ess >= ESS_MIN) else '')
def _lme(dl_sub, w_sub, mx):
    m_ = float(w_sub.mean())
    if m_ >= _LME_MIN: return mx + math.log(m_)
    ms = float(np.max(dl_sub))
    return ms + math.log(float(np.exp(dl_sub - ms).mean()))
def _halves_diff(dl, w, mx):
    i1 = (np.arange(len(w)) % 2) == 0
    if not (i1.any() and (~i1).any()): return float('nan')
    m1, m2 = float(w[i1].mean()), float(w[~i1].mean())
    if m1 >= _LME_MIN and m2 >= _LME_MIN: return abs(math.log(m1) - math.log(m2))
    return abs(_lme(dl[i1], w[i1], mx) - _lme(dl[~i1], w[~i1], mx))
def _gate_loss(snr2, gated):
    if not snr2 > 0: return 0.0, False
    from fractions import Fraction
    sq, gq = Fraction(float(snr2)), Fraction(float(gated))
    return float((sq - gq)/sq), bool((sq - gq)*100 > sq)
def rw_stats(dl, seed=5, nboot=400):
    dl = np.asarray(dl, float); n = int(len(dl)); fin = bool(n and np.all(np.isfinite(dl)))
    if fin:
        mx = float(np.max(dl)); w = np.exp(dl - mx); lz = mx + math.log(float(w.mean())); q = w/w.sum(); ess, ess_ok = _ess_check(w); wmax = float(q.max())
        halves = _halves_diff(dl, w, mx)
        rng = np.random.default_rng(seed)
        if n > 1:
            bs = [_lme(dl[ix], w[ix], mx) for ix in (rng.integers(0, n, n) for _ in range(nboot))]
            eb = float(np.std(bs, ddof=1))
        else: eb = float('nan')
    else: lz = eb = ess = wmax = halves = float('nan'); ess_ok = False
    why = [x for x, c in (('log-likelihood differences that are not numbers', not fin), ('effective size %.0f < 100' % ess if (not math.isfinite(ess) or ess < ESS_MIN) else 'effective size < 100 (below 100 before rounding)', not ess_ok), ('largest normalised weight %.3f >= 0.05' % wmax, not wmax < 0.05),
                          ('halves differ by %.3f >= 0.05' % halves, not halves < 0.05), ('error %r is not a number' % eb, not math.isfinite(eb))) if c]
    return dict(n=n, delta_ln_z=lz, delta_ln_z_err=eb, ess=ess, ess_ok=bool(ess_ok), max_weight=wmax, halves_diff=halves, valid=not why, invalid_reasons=why,
                method='ln mean exp(ln L_full - ln L_MB) over random posterior samples of the run; bootstrap error (%d resamples, seed %d)' % (nboot, seed))
FLAT_SENSITIVITY = (0.133, 0.174533)
def do_calibration(a, B, post, keys, n):
    import bilby
    from bilby.gw.prior import CalibrationPriorDict
    from bilby.gw.detector.calibration import CubicSpline, Recalibrate
    from bilby.gw.likelihood import base as BL
    if a.cal != 'flat': refuse('the calibration uncertainty is fitted in every run of event_protocol r10 (its evidences include it); the post-hoc reweighting with --cal %s is '
                               'retired. Only --cal flat (labelled sensitivity test, enters no verdict) remains' % a.cal)
    like = B['like']; ifos = like.interferometers; dets = [i.name for i in ifos]; FMAXN = float(B['R']['FMAX'])
    pri = {}
    for d in dets: pri[d] = CalibrationPriorDict.constant_uncertainty_spline(FLAT_SENSITIVITY[0], FLAT_SENSITIVITY[1], FMIN_NODES, FMAXN, NNODES, d, boundary=None); EP.check_prior(pri[d], d)
    stated = 'SENSITIVITY TEST (enters no verdict): flat 13.3 % / 10 deg spline for every detector instead of the calibration prior the run sampled'
    print('CALIBRATION prior: %s' % stated, flush=True)
    bilby.core.utils.random.seed(a.seed); draws = {d: {k: np.asarray(v, float) for k, v in pri[d].sample(a.ncal).items()} for d in dets}
    if not like.linear_interpolation: refuse('MB likelihood without linear interpolation')
    fb = np.asarray(like.banded_frequency_points, float); uidx = like.unique_to_original_frequencies; lnl_post = np.asarray(post['log_likelihood'], float)
    LC = {d: np.asarray(like.linear_coeffs[d]) for d in dets}; QC = {d: np.real(np.asarray(like.quadratic_coeffs[d])) for d in dets}
    run_models = {ifo.name: ifo.calibration_model for ifo in ifos}
    def krun(d, p): return run_models[d].get_calibration_factor(fb, **{k: v for k, v in p.items() if k.startswith('recalib_%s_' % d)})
    def comps(p):
        wp = like.waveform_generator.frequency_domain_strain(p); q = dict(p); q.update(like.get_sky_frame_parameters(q)); modes = {m: v[uidx] for m, v in wp.items()}
        return {ifo.name: (lambda s: (s*LC[ifo.name], np.abs(s)**2*QC[ifo.name], krun(ifo.name, p)))(ifo.get_detector_response(modes, q, frequencies=fb)) for ifo in ifos}
    def lnl(dh, hh): return BL.ln_i0(np.abs(dh)) - hh/2
    def lnlK(c, K): return float(lnl(sum(np.conj(c[d][0] @ K[d]) for d in dets), sum(float(c[d][1] @ np.abs(K[d])**2) for d in dets)))
    M = np.zeros((len(fb), NNODES))
    for k in range(NNODES):
        par = {'recalib_X_amplitude_%d' % j: float(j == k) for j in range(NNODES)}; par.update({'recalib_X_phase_%d' % j: 0.0 for j in range(NNODES)})
        M[:, k] = np.real(CubicSpline(prefix='recalib_X_', minimum_frequency=FMIN_NODES, maximum_frequency=FMAXN, n_points=NNODES).get_calibration_factor(fb, **par)) - 1.0
    AMP = {d: np.stack([draws[d]['recalib_%s_amplitude_%d' % (d, k)] for k in range(NNODES)]) for d in dets}; PHI = {d: np.stack([draws[d]['recalib_%s_phase_%d' % (d, k)] for k in range(NNODES)]) for d in dets}
    def Kc(d, j0, j1):
        dA = M @ AMP[d][:, j0:j1]; dP = M @ PHI[d][:, j0:j1]; return (1 + dA)*(2 + 1j*dP)/(2 - 1j*dP)
    cs = {d: CubicSpline(prefix='recalib_%s_' % d, minimum_frequency=FMIN_NODES, maximum_frequency=FMAXN, n_points=NNODES) for d in dets}; kchk = 0.0
    for d in dets:
        for j in (0, a.ncal//2, a.ncal - 1): kchk = max(kchk, float(np.max(np.abs(cs[d].get_calibration_factor(fb, **{k: float(v[j]) for k, v in draws[d].items()}) - Kc(d, j, j + 1)[:, 0]))))
    rng = np.random.default_rng(a.seed); ig = np.sort(rng.choice(n, size=min(a.ngrid, n), replace=False)); ip = rng.choice(n, size=a.ncal, replace=(n < a.ncal))
    X = np.zeros((len(ig), a.ncal)); LWP = np.zeros(a.ncal); CH = 100; dstore = 0.0
    try:
        for ifo in ifos: ifo.calibration_model = Recalibrate(prefix='recalib_%s_' % ifo.name)
        CG = [comps(point(post, keys, i)) for i in ig]; L0g = np.array([lnlK(c, {d: c[d][2] for d in dets}) for c in CG]); dstore = float(np.max(np.abs(L0g - lnl_post[ig])))
        AL = {d: np.stack([c[d][0] for c in CG]) for d in dets}; AQ = {d: np.stack([c[d][1] for c in CG]) for d in dets}; del CG
        def grid_cols(K):
            dh = 0j; hh = 0.0
            for d in dets: dh = dh + np.conj(AL[d] @ K[d]); hh = hh + AQ[d] @ (np.abs(K[d])**2)
            return lnl(dh, hh) - L0g[:, None]
        for j0 in range(0, a.ncal, CH):
            j1 = min(a.ncal, j0 + CH); K = {d: Kc(d, j0, j1) for d in dets}; X[:, j0:j1] = grid_cols(K)
            for j in range(j0, j1):
                c = comps(point(post, keys, ip[j])); l0 = lnlK(c, {d: c[d][2] for d in dets}); dstore = max(dstore, abs(l0 - float(lnl_post[ip[j]])))
                LWP[j] = lnlK(c, {d: K[d][:, j - j0] for d in dets}) - l0
    finally:
        for ifo in ifos: ifo.calibration_model = run_models[ifo.name]
    if not dstore < 1e-6: refuse('the run likelihood rebuilt from components with its own calibration factor differs from the stored log_likelihood by %.3e' % dstore)
    mbchk = 0.0
    for gi in (0, len(ig)//2, len(ig) - 1): like.parameters.update(point(post, keys, ig[gi])); mbchk = max(mbchk, abs(float(like.log_likelihood_ratio()) - L0g[gi]))
    ex = []
    try:
        for ifo in ifos: ifo.calibration_model = CubicSpline(prefix='recalib_%s_' % ifo.name, minimum_frequency=FMIN_NODES, maximum_frequency=FMAXN, n_points=NNODES)
        for gi, j in ((0, 0), (len(ig)//2, a.ncal//3), (len(ig) - 1, a.ncal - 1)):
            p = point(post, keys, ig[gi]); p.update({k: float(v[j]) for d in dets for k, v in draws[d].items()}); like.parameters.update(p)
            Kb = {d: Kc(d, j, j + 1)[:, 0] for d in dets}; mine = float(lnl(sum(np.conj(AL[d][gi] @ Kb[d]) for d in dets), sum(float(AQ[d][gi] @ np.abs(Kb[d])**2) for d in dets)))
            ex.append(abs(float(like.log_likelihood_ratio()) - mine))
    finally:
        for ifo in ifos: ifo.calibration_model = run_models[ifo.name]
    like.parameters.update(point(post, keys, ig[0]))
    print('CHECK spline basis %.2e | denominators (run likelihood from components with the sample\'s own calibration) against the stored log_likelihood %.2e | run MB likelihood %.2e | '
          'bilby MB likelihood with CubicSpline models (flat draws) %.2e' % (kchk, dstore, mbchk, max(ex)), flush=True)
    def estimates(LW, XX, br):
        dzp = lse(LW) - math.log(a.ncal); essp = kish(LW); bsp = np.array([lse(LW[br.integers(0, a.ncal, a.ncal)]) - math.log(a.ncal) for _ in range(a.nboot)])
        dzg = lse(XX.ravel()) - math.log(XX.size); Wm = np.exp(XX - XX.max()); bsg = np.empty(a.nboot)
        for b in range(a.nboot): rr = br.integers(0, XX.shape[0], XX.shape[0]); cc = br.integers(0, XX.shape[1], XX.shape[1]); bsg[b] = math.log(Wm[rr][:, cc].mean()) + XX.max()
        pdraw = np.array([lse(XX[:, j]) - math.log(XX.shape[0]) for j in range(a.ncal)])
        return dict(paired=dict(delta_ln_z=dzp, bootstrap_sd=float(bsp.std(ddof=1)), ess=essp), grid=dict(delta_ln_z=dzg, bootstrap_sd=float(bsg.std(ddof=1)), draw_ess=kish(pdraw)))
    main = estimates(LWP, X, np.random.default_rng(a.seed + 1)); label = B['result']['label']; tag = 'SENSITIVITY TEST flat 13.3 %/10 deg, enters no verdict'
    print('RESULT calibration %s [%s]: PAIRED Delta ln Z = %+.4f +- %.4f (bootstrap, %d pairs), ESS = %.1f of %d' % (label, tag, main['paired']['delta_ln_z'], main['paired']['bootstrap_sd'], a.ncal, main['paired']['ess'], a.ncal), flush=True)
    print('RESULT calibration %s [%s]: GRID %d x %d: Delta ln Z = %+.4f +- %.4f (two-way bootstrap); draw ESS %.0f of %d' % (label, tag, X.shape[0], a.ncal, main['grid']['delta_ln_z'], main['grid']['bootstrap_sd'], main['grid']['draw_ess'], a.ncal), flush=True)
    return dict(prior='flat', stated=stated, sources={d: dict(amplitude=FLAT_SENSITIVITY[0], phase_rad=FLAT_SENSITIVITY[1]) for d in dets}, enters_verdict=False,
                nodes=dict(n=NNODES, fmin=FMIN_NODES, fmax=FMAXN), ncal=a.ncal, ngrid=int(X.shape[0]), seed=a.seed, nboot=a.nboot,
                checks=dict(spline_basis=kchk, denominators_vs_stored=dstore, run_mb_likelihood=mbchk, bilby_calibrated_mb_flat=float(max(ex))),
                paired=main['paired'], grid=main['grid']), dict(X=X, lw_pairs=LWP, idx_grid=ig, idx_pairs=ip)
def do_restricted(a, B, post, keys, n, idx):
    from bilby.core.utils import random as brandom
    from scipy.stats import norm
    pri = B['priors']; rp = np.sqrt([snrs(B, point(post, keys, i))[1] for i in idx]); brandom.seed(7); rq = np.empty(a.nprior); dq = np.empty(a.nprior)
    for k in range(a.nprior):
        s = pri.sample(); p = {kk: float(v) for kk, v in s.items()}; p.setdefault('phase', 0.0); rq[k] = math.sqrt(snrs(B, p)[1]); dq[k] = p['luminosity_distance']
    dmin, dmax = float(EP.DMIN), float(B['R']['DMAX']); outer = dq > dmax - 0.1*(dmax - dmin); lnz = float(B['result']['log_evidence']); res = {}; label = B['result']['label']
    print('PRIOR rho: %d draws; largest rho of a prior draw with d_L > %.0f Mpc: %.2f; posterior rho median %.2f' % (a.nprior, dmax - 0.1*(dmax - dmin), rq[outer].max() if outer.any() else float('nan'), np.median(rp)), flush=True)
    for th in (6.0, 7.0, 8.0):
        fp, fq = float(np.mean(rp >= th)), float(np.mean(rq >= th)); kq = int(np.sum(rq >= th)); d = math.log(fp) - math.log(fq) if fp > 0 and fq > 0 else float('nan')
        e = math.sqrt((1 - fp)/(len(rp)*fp) + (1 - fq)/(a.nprior*fq)) if fp > 0 and fq > 0 else float('nan'); sp, sq = float(np.mean(norm.cdf(rp - th))), float(np.mean(norm.cdf(rq - th)))
        res['%g' % th] = dict(post_fraction=fp, prior_fraction=fq, prior_count=kq, delta_ln_z=d, delta_ln_z_err=e, smooth_delta_ln_z=math.log(sp) - math.log(sq), ln_z_restricted=lnz + d)
        if math.isfinite(d): print('RESULT restricted %s: rho_th %.0f: posterior fraction %.4f, prior fraction %.5f (%d of %d) -> ln Z_res - ln Z = %+.4f +- %.4f (binomial) | smooth %+.4f'
                                   % (label, th, fp, fq, kq, a.nprior, d, e, math.log(sp) - math.log(sq)), flush=True)
        else: print('RESULT restricted %s: rho_th %.0f: posterior fraction %.4f, prior fraction %.5f (%d of %d) -> ln Z_res - ln Z = not computable (no %s sample at or above the threshold) | smooth %+.4f'
                    % (label, th, fp, fq, kq, a.nprior, 'posterior' if not fp > 0 else 'prior', math.log(sp) - math.log(sq) if (sp > 0 and sq > 0) else float('nan')), flush=True)
    return dict(npost=int(len(rp)), nprior=a.nprior, thresholds=res, max_prior_rho_outer10pc=float(rq[outer].max()) if outer.any() else None), dict(rho_post=rp, idx_post=idx, rho_prior=rq, dist_prior=dq)
def gate_weights(t, centres, GH, GT):
    wt = np.ones(len(t)); zero = np.zeros(len(t), bool)
    for tc in centres:
        dd = np.abs(t - tc); zero |= dd <= GH; m = (dd > GH) & (dd < GH + GT); w = np.ones(len(t)); w[dd <= GH] = 0.0; w[m] = 0.5*(1 - np.cos(np.pi*(dd[m] - GH)/GT)); wt = wt*w
    return wt, zero
def do_gatecheck(a, B, post, keys, rawdirs, work, table):
    import bilby
    GATES = B['R']['GATES'] or {}; CAT2 = B['R'].get('CAT2') or {}; GH, GT = EP.GH, EP.GT; label = B['result']['label']
    if not any(GATES.values()) and not any(CAT2.values()):
        print('RESULT gate check %s: no gates (neither glitch gates nor CBC_CAT2 gates in this analysis)' % label, flush=True)
        return dict(no_gates=True, gates=GATES, cat2_gates=CAT2, gate_half_width=GH, gate_taper=GT), None
    if a.point: pj = json.load(open(a.point)); p = {k: float(v) for k, v in (pj.get('params', pj)).items() if k in keys or k == 'phase'}; src = 'point file %s' % a.point
    else: i = int(np.argmax(post['log_likelihood'])); p = point(post, keys, i); src = 'largest-likelihood sample %d (stored lnL %.4f)' % (i, post['log_likelihood'][i])
    if [k for k in keys if k not in p]: refuse('point lacks %s' % [k for k in keys if k not in p])
    lg = B['like']; lg.parameters.update(p); Lg = float(lg.log_likelihood_ratio()); Lu = None
    if any(GATES.values()):
        U = rebuild(a.result, rawdirs, work, table, gated=False); lu = U['like']; lu.parameters.update(p); Lu = float(lu.log_likelihood_ratio())
        print('RESULT gate check lnL ratio at the %s: with the glitch gates %.4f, without them %.4f, difference %+.4f' % (src, Lg, Lu, Lu - Lg), flush=True)
    ifos = lg.interferometers; M0 = np.logical_or.reduce([i.frequency_mask for i in ifos]); FR = ifos[0].frequency_array[M0]; w = lg.waveform_generator; wa = {k: v for k, v in w.waveform_arguments.items() if k != 'frequencies'}; wa['frequencies'] = FR
    wg = bilby.gw.waveform_generator.WaveformGenerator(duration=w.duration, sampling_frequency=w.sampling_frequency, start_time=w.start_time, frequency_domain_source_model=w.frequency_domain_source_model,
                                                       parameter_conversion=w.parameter_conversion, waveform_arguments=wa)
    pol = wg.frequency_domain_strain(p); q = dict(p); q.update(lg.get_sky_frame_parameters(q)); DUR, FS = float(B['R']['DUR']), 4096.0; N = int(round(DUR*FS)); t = np.arange(N)/FS; nf = N//2 + 1; df = 1.0/DUR
    kidx = np.round(FR/df).astype(int); out = {}; SETS = ('glitch', 'cat2', 'all'); tot = {s: dict(snr2=0.0, zero=0.0, taper=0.0, gated=0.0) for s in SETS}
    for ifo in ifos:
        sel = ifo.frequency_mask[M0]; ki = kidx[sel]
        h = ifo.get_detector_response(pol, q, frequencies=FR)[sel]; S = ifo.power_spectral_density_array[ifo.frequency_mask]; rho2 = float(4*df*np.sum(np.abs(h)**2/S))
        Hw = np.zeros(nf, complex); Hw[ki] = h/np.sqrt(S); e = np.fft.irfft(Hw, n=N)**2; E = e.sum(); Hc = np.zeros(nf, complex); Hc[ki] = h; hct = np.fft.irfft(Hc, n=N)
        out[ifo.name] = dict(snr2=rho2)
        for s in SETS:
            cen = (list(GATES.get(ifo.name, [])) if s != 'cat2' else []) + (list(CAT2.get(ifo.name, [])) if s != 'glitch' else [])
            wt, zero = gate_weights(t, cen, GH, GT); fz = float(e[zero].sum()/E) if E > 0 else 0.0; ft = float(np.sum((1 - wt**2)*e)/E) if E > 0 else 0.0
            hg = hct
            for tc in cen: hg = EP.gate(hg, FS, tc)
            Hg = np.fft.rfft(hg)[ki]; rho2g = float(4*df*np.sum(np.abs(Hg)**2/S))
            out[ifo.name][s] = dict(centres=cen, frac_zeroed=fz, frac_taper_weighted=ft, gated_template_snr2=rho2g, loss_gated_template=1 - rho2g/rho2 if rho2 > 0 else 0.0)
            tot[s]['snr2'] += rho2; tot[s]['zero'] += fz*rho2; tot[s]['taper'] += ft*rho2; tot[s]['gated'] += rho2g
        # every gate on its own (same gate shape, same zeroed-fraction convention; reuses e, E, rho2 - no extra FFT; the totals above are unchanged and
        # use the union of the gates, so the individual shares of overlapping gates add up to more than the total)
        gsh = []
        for cat, cs in (('glitch', GATES.get(ifo.name, [])), ('cat2', CAT2.get(ifo.name, []))):
            for tc in cs:
                i0 = max(int(np.searchsorted(t, tc - GH - GT)) - 1, 0); i1 = min(int(np.searchsorted(t, tc + GH + GT, side='right')) + 1, len(t)); tl, el = t[i0:i1], e[i0:i1]   # local slice (views) around this gate and its taper; outside it weight 1, not zeroed
                wg1, zg1 = gate_weights(tl, [tc], GH, GT); fz1 = float(el[zg1].sum()/E) if E > 0 else 0.0; ft1 = float(np.sum((1 - wg1**2)*el)/E) if E > 0 else 0.0
                gsh.append(dict(category=cat, centre=tc, frac_zeroed=fz1, frac_taper_weighted=ft1, snr2_zeroed=fz1*rho2, snr2_taper_weighted=ft1*rho2))
        out[ifo.name]['gate_shares'] = gsh
        d = out[ifo.name]
        print('RESULT gate check %s: optimal SNR^2 %.3f | fraction inside the zeroed gates: glitch %.5f, CBC_CAT2 %.5f, all %.5f | all gates: taper-weighted %.5f, gated-template loss %.5f'
              % (ifo.name, rho2, d['glitch']['frac_zeroed'], d['cat2']['frac_zeroed'], d['all']['frac_zeroed'], d['all']['frac_taper_weighted'], d['all']['loss_gated_template']), flush=True)
        for g1 in gsh:
            print('RESULT gate share %s %s gate at %s: fraction of the detector SNR^2 inside the zeroed gate %.5f (SNR^2 %.3f), taper-weighted %.5f (this gate alone; totals above use the union)'
                  % (ifo.name, g1['category'], _g(g1['centre']), g1['frac_zeroed'], g1['snr2_zeroed'], g1['frac_taper_weighted']), flush=True)
    if not tot['all']['snr2'] > 0: refuse('gate check: the signal has no SNR^2 at the point (cannot form shares)')
    net = {}
    for s in SETS:
        loss_s, exc_s = _gate_loss(tot[s]['snr2'], tot[s]['gated'])
        net[s] = dict(frac_zeroed=tot[s]['zero']/tot[s]['snr2'], frac_taper_weighted=tot[s]['taper']/tot[s]['snr2'],
                      snr2=tot[s]['snr2'], gated_template_snr2=tot[s]['gated'], loss_gated_template=loss_s, exceeds_1pct=exc_s)
    net['snr2'] = tot['all']['snr2']
    print('RESULT gate check network %s: optimal SNR^2 %.3f (multibanded %.3f) | fraction inside the zeroed gates: glitch %.5f, CBC_CAT2 %.5f, all %.5f | all gates: taper-weighted %.5f, gated-template loss %.5f'
          ' | glitch-gate loss of the signal %s | glitch-gate power %s -> %s, > 1%%: %s%s' % (B['result']['label'], net['snr2'], snrs(B, p)[1], net['glitch']['frac_zeroed'], net['cat2']['frac_zeroed'], net['all']['frac_zeroed'], net['all']['frac_taper_weighted'],
          net['all']['loss_gated_template'], _g(net['glitch']['loss_gated_template']), _g(net['glitch']['snr2']), _g(net['glitch']['gated_template_snr2']), net['glitch']['exceeds_1pct'], _bind(B)), flush=True)
    return dict(point_source=src, point=p, lnl_result=Lg, lnl_without_glitch_gates=Lu, detectors=out, network=net, gates=GATES, cat2_gates=CAT2, gate_half_width=GH, gate_taper=GT), None
KAPPA_FILE = os.path.join(HERE, 'kappa_ht_ratio.json')
def do_kappa(a, B, post, keys, n):
    if B['settings']['model'] != 'NS': refuse('kappa: the check applies to results of the NS hypothesis only')
    if not str(B.get('engine', '')).startswith('event_protocol'): refuse('kappa: the result was not rebuilt by the event protocol (engine %r); the kappa hook would not reach its waveform' % B.get('engine'))
    K = json.load(open(a.kappa_file or KAPPA_FILE)); cv = K['curve']; xl = np.log(np.asarray(cv['lambda_'], float)); rr = np.asarray(cv['ratio'], float)
    SEEN = []
    def scale(L): SEEN.append(float(L)); return float(np.interp(np.log(L), xl, rr, left=rr[0], right=rr[-1])) if L > 0 else 1.0
    like = B['like']; wg = like.waveform_generator; idx = np.random.default_rng(2).choice(n, size=a.nkappa, replace=False) if 0 < a.nkappa < n else np.arange(n); out = []; big = 0
    p0 = point(post, keys, idx[0])
    try:
        EP.KAPPA_SCALE = None; wg._cache['parameters'] = None; like.parameters.update(p0); q0 = float(like.log_likelihood_ratio())
        EP.KAPPA_SCALE = lambda L: 2.0; wg._cache['parameters'] = None; like.parameters.update(p0); q2 = float(like.log_likelihood_ratio())
    finally:
        EP.KAPPA_SCALE = None; wg._cache['parameters'] = None
    if q2 == q0: refuse('kappa: a scale of 2 does not change the likelihood at the first sample; the hook does not reach the waveform')
    try:
        for i in idx:
            p = point(post, keys, i)
            EP.KAPPA_SCALE = None; wg._cache['parameters'] = None; like.parameters.update(p); l0 = float(like.log_likelihood_ratio())
            SEEN.clear(); EP.KAPPA_SCALE = scale; wg._cache['parameters'] = None; like.parameters.update(p); l1 = float(like.log_likelihood_ratio()); big += int(bool(SEEN) and max(SEEN) > 1e8)
            out.append((float(post['log_likelihood'][i]), l0, l1))
    finally:
        EP.KAPPA_SCALE = None; wg._cache['parameters'] = None
    o = np.array(out); chk = float(np.max(np.abs(o[:, 1] - o[:, 0])))
    if not chk < 1e-6: refuse('kappa: the likelihood without the scaling differs from the stored values by %.3e' % chk)
    dl = o[:, 2] - o[:, 1]; mx = float(dl.max()); ww = np.exp(dl - mx); lz = float(np.log(np.mean(ww)) + mx); se = float(np.std(ww)/np.sqrt(len(ww))/np.mean(ww)); ess, ess_ok = _ess_check(ww)
    wmax = float(ww.max()/ww.sum()); halves = _halves_diff(dl, ww, mx)
    why = [x for x, c in (('effective size %.0f < 100' % ess if (not math.isfinite(ess) or ess < ESS_MIN) else 'effective size < 100 (below 100 before rounding)', not ess_ok), ('largest normalised weight %.3f >= 0.05' % wmax, not wmax < 0.05), ('halves differ by %.3f >= 0.05' % halves, not halves < 0.05)) if c]
    print('RESULT kappa %s: %d random samples, ratio of %s (%s) | fit minus stored max |%.3e| | lnL change: mean %+.5f, sd %.5f, range %+.4f..%+.4f | Delta ln Z = %+.5f +- %.5f | ESS %.0f | share with Lambda > 1e8: %.3f'
          % (B['result']['label'], len(o), K['used'], os.path.basename(a.kappa_file or KAPPA_FILE), chk, dl.mean(), dl.std(), dl.min(), dl.max(), lz, se, ess, big/len(o)), flush=True)
    print('RESULT quadrupole %s: n %d | delta ln Z = %s +- %s, ess %s, largest weight %s, halves %s -> %s%s' % (B['result']['label'], len(o), _sg(lz), _g(se), _ess_txt(ess, ess_ok), _g(wmax), _g(halves),
          'VALID' if not why else 'NOT VALID', _bind(B)), flush=True)
    return dict(nkappa=int(len(o)), ratio_eos=K['used'], ratio_file=os.path.abspath(a.kappa_file or KAPPA_FILE), ratio_file_sha256=sha256_file(a.kappa_file or KAPPA_FILE), fit_minus_stored_max_abs=chk,
                dlnl_mean=float(dl.mean()), dlnl_sd=float(dl.std()), dlnl_min=float(dl.min()), dlnl_max=float(dl.max()), delta_ln_z=lz, delta_ln_z_err=se, ess=ess, ess_ok=bool(ess_ok), share_lambda_above_1e8=big/len(o), scale2_check=dict(lnl=q0, lnl_scale2=q2),
                wmax=wmax, halves_diff=halves, valid=not why, invalid_reasons=why,
                method='kappa of each NS times the Hartle-Thorne/fit ratio at its Lambda (mean of the five injected EOSs); Delta ln Z = ln E_post[exp(lnL_HT - lnL_fit)]'), dict(idx=idx, lnl_stored=o[:, 0], lnl_fit=o[:, 1], lnl_ht=o[:, 2])
ENDSIG = ('endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn', 'endsig_fmax1024')
def do_endsig(a, B, post, keys, n, cname):
    st = B['settings']; model = st['model']
    if cname in EP.NS_ONLY_CHANGES and model != 'NS': refuse('%s: the change acts on the NS waveform only (a black-hole result has a zero entry in the final decision)' % cname)
    if not str(B.get('engine', '')).startswith('event_protocol'): refuse('%s: the result was not rebuilt by the event protocol (engine %r)' % (cname, B.get('engine')))
    d = EP.parse_label(B['result']['label']); tag = d['tag'].rsplit('_epf', 1)[0]; chi = float(st['spin_bound']); tb = (a.table or TABLE_DEFAULT) if model == 'NS' else None
    like1, _, _, R1 = EP.build(a.rawdirs, a.work, tag, model, chi, tb, R=dict(B['R'], CHANGE=cname)); like0 = B['like']; label = B['result']['label']
    p0 = point(post, keys, 0); like0.parameters.update(p0); l00 = float(like0.log_likelihood_ratio()); like1.parameters.update(p0); l10 = float(like1.log_likelihood_ratio())
    if cname == 'endsig_fmax1024':
        f0 = sorted({float(i.maximum_frequency) for i in like0.interferometers}); f1 = sorted({float(i.maximum_frequency) for i in like1.interferometers})
        c0 = sorted({float(i.calibration_model.maximum_frequency) for i in like1.interferometers})
        if not (f1 == [EP.FMAX_CUT] and f0 == [float(st['fmax'])] and c0 == [float(st['fmax'])]): refuse('%s: the band is not cut as planned (run %s Hz, changed %s Hz, calibration %s Hz)' % (cname, f0, f1, c0))
        ctest = dict(kind='detector band ends', run_hz=f0, changed_hz=f1, calibration_hz=c0, lnl_first_sample=(l00, l10))
    else:
        if l10 == l00: refuse('%s: the change does not change the likelihood at the first sample (%.6f): it does not reach the waveform' % (cname, l00))
        ctest = dict(kind='likelihood at the first sample', run=l00, changed=l10)
    dl = np.empty(n)
    for i in range(n):
        p = point(post, keys, i); like0.parameters.update(p); a0 = float(like0.log_likelihood_ratio()); like1.parameters.update(p); dl[i] = float(like1.log_likelihood_ratio()) - a0
    W = rw_stats(dl, seed=6)
    print('RESULT %s %s: n %d | delta ln Z = %s +- %s, ess %s, largest weight %s, halves %s -> %s%s' % (cname, label, W['n'], _sg(W['delta_ln_z']), _g(W['delta_ln_z_err']), _ess_txt(W['ess'], W['ess_ok']), _g(W['max_weight']), _g(W['halves_diff']),
          'VALID' if W['valid'] else 'NOT VALID (%s): repeat the runs with the change (EP_CHANGE=%s)' % ('; '.join(W['invalid_reasons']), cname), _bind(B)), flush=True)
    return dict(W, check=cname, change_test=ctest, change_settings=R1.get('settings', {}).get('change'), method=W['method'].replace('ln L_full - ln L_MB', 'ln L_changed - ln L_run')), dict(dlnl=dl)
def do_specscale(a, B, post, keys, n):
    import tempfile, shutil
    st = B['settings']; d = EP.parse_label(B['result']['label']); tag = d['tag'].rsplit('_epf', 1)[0]; src = os.path.join(a.work, tag); seg = json.load(open(os.path.join(src, 'segment.json')))
    fac = {}
    for det, x in seg['detectors'].items():
        rb = x.get('rescaled_spectrum_bands') or []
        if rb: bands = [tuple(b) for b in x['psd']['bands']]; fac[det] = [(lo, hi, float(x['rescale_factors'][bands.index(tuple(b))])) for b in rb for lo, hi in [b]]
    label = B['result']['label']
    if not fac:
        print('RESULT specscale %s: no band to rescale -> delta ln Z = +0.0 +- 0.0, ess inf, largest weight 0.0, halves 0.0 -> VALID%s' % (label, _bind(B)), flush=True)
        return dict(bands={}, delta_ln_z=0.0, delta_ln_z_err=0.0, valid=True), None
    tmp = tempfile.mkdtemp(prefix='specscale_', dir=os.environ.get('SCR') or None); dst = os.path.join(tmp, tag); os.makedirs(dst)
    for f in os.listdir(src):
        if f.endswith('_offsource_psd.txt') and f.split('_')[0] in fac:
            P = np.loadtxt(os.path.join(src, f)); c = np.ones(len(P))
            for lo, hi, v in fac[f.split('_')[0]]: c[(P[:, 0] >= lo) & (P[:, 0] < hi)] = v
            np.savetxt(os.path.join(dst, f), np.c_[P[:, 0], P[:, 1]*c])
        else: os.symlink(os.path.abspath(os.path.join(src, f)), os.path.join(dst, f))
    model, chi = st['model'], float(st['spin_bound']); tb = (a.table or TABLE_DEFAULT) if model == 'NS' else None
    R2 = EP.resolve(a.rawdirs, tmp, tag, model, chi, tb); like2, _, _, _ = EP.build(a.rawdirs, tmp, tag, model, chi, tb, R=R2)
    idx = np.random.default_rng(3).choice(n, size=a.npost, replace=False) if 0 < a.npost < n else np.arange(n); dl = []
    for i in idx:
        p = point(post, keys, i); B['like'].parameters.update(p); l1 = float(B['like'].log_likelihood_ratio()); like2.parameters.update(p); dl.append(float(like2.log_likelihood_ratio()) - l1)
    dl = np.asarray(dl, float); S = rw_stats(dl, seed=4, nboot=400)
    lz, eb, ess, ess_ok, wmax, halves, why = S['delta_ln_z'], S['delta_ln_z_err'], S['ess'], S['ess_ok'], S['max_weight'], S['halves_diff'], S['invalid_reasons']
    print('RESULT specscale %s: bands %s | delta ln Z = %s +- %s, ess %s, largest weight %s, halves %s -> %s%s' % (label, json.dumps({k: [[lo, hi, round(v, 4)] for lo, hi, v in x] for k, x in fac.items()}),
          _sg(lz), _g(eb), _ess_txt(ess, ess_ok), _g(wmax), _g(halves), 'VALID' if not why else 'NOT VALID (%s): repeat the run with the rescaled spectra' % '; '.join(why), _bind(B)), flush=True)
    shutil.rmtree(tmp, ignore_errors=True)
    return dict(bands={k: [[lo, hi, v] for lo, hi, v in x] for k, x in fac.items()}, n=int(len(dl)), delta_ln_z=lz, delta_ln_z_err=eb, ess=ess, ess_ok=bool(ess_ok), max_weight=wmax, halves_diff=halves, valid=not why, invalid_reasons=why), dict(dlnl=dl)
def main():
    ap = argparse.ArgumentParser(description='post checks of the event analysis (calibration sampled)'); ap.add_argument('check', choices=('calibration', 'restricted', 'gatecheck', 'rotation', 'rotation_bs', 'kappa', 'mbfull', 'specscale') + ENDSIG); ap.add_argument('result')
    ap.add_argument('--rawdirs', default=''); ap.add_argument('--work', default=''); ap.add_argument('--out', required=True); ap.add_argument('--table')
    ap.add_argument('--cal', choices=('envelope', 'o4', 'flat'), default='flat')
    ap.add_argument('--ncal', type=int, default=1000); ap.add_argument('--ngrid', type=int, default=200); ap.add_argument('--seed', type=int, default=20261207); ap.add_argument('--nboot', type=int, default=1000)
    ap.add_argument('--npost', type=int, default=0); ap.add_argument('--nprior', type=int, default=20000); ap.add_argument('--point'); ap.add_argument('--nrot', type=int, default=800); ap.add_argument('--other'); ap.add_argument('--nkappa', type=int, default=0); ap.add_argument('--kappa-file', dest='kappa_file')
    ap.add_argument('--if-needed', dest='if_needed', action='store_true')
    a = ap.parse_args()
    if a.check == 'rotation_bs':
        if not a.other: refuse('rotation_bs needs --other B.json (the low-spin fit)')
        d, e = rotation_bs(a.result, a.other); json.dump(dict(check='rotation_bs', a=a.result, b=a.other, delta_ln_bs=d, delta_ln_bs_err=e), open(a.out + '.json', 'x'), indent=1); return
    if a.check == 'calibration' and a.cal != 'flat': refuse('the calibration uncertainty is fitted in every run of event_protocol r10 (its evidences include it); the post-hoc '
                                                            'reweighting with --cal %s is retired. Only --cal flat (labelled sensitivity test, enters no verdict) remains' % a.cal)
    if a.if_needed and current(a):
        print('UP TO DATE %s: the outputs of check %s for %s are complete and current (result and script sha256); not recomputed' % (a.out, a.check, a.result), flush=True); return
    if a.if_needed: move_aside(a.out)
    for ext in ('.json', '.npz', '.log'):
        if os.path.exists(a.out + ext): refuse('%s exists; not overwritten (give --if-needed to skip current outputs and move stale ones aside)' % (a.out + ext))
    tee(a.out + '.log')
    t0 = time.time(); B = rebuild(a.result, a.rawdirs, a.work, a.table); r, post = load_posterior(a.result); keys = param_keys(B, post); n = len(post['log_likelihood'])
    B['result_sha256'] = sha256_file(a.result)
    idx = np.random.default_rng(1).choice(n, size=a.npost, replace=False) if 0 < a.npost < n else np.random.default_rng(1).permutation(n); dchk = check_stored(B, post, keys, idx[:20])
    print('INPUT %s | check %s | %d posterior samples | run ID %s' % (a.result, a.check, n, B['run_id']), flush=True)
    if a.check == 'calibration': res, arr = do_calibration(a, B, post, keys, n)
    elif a.check == 'restricted': res, arr = do_restricted(a, B, post, keys, n, idx)
    elif a.check == 'rotation': res, arr = do_rotation(a, B, post, keys, n)
    elif a.check == 'mbfull': a.static_only = True; res, arr = do_rotation(a, B, post, keys, n)
    elif a.check == 'specscale': res, arr = do_specscale(a, B, post, keys, n)
    elif a.check == 'kappa': res, arr = do_kappa(a, B, post, keys, n)
    elif a.check in ENDSIG: res, arr = do_endsig(a, B, post, keys, n, a.check)
    else: res, arr = do_gatecheck(a, B, post, keys, a.rawdirs, a.work, a.table)
    summ = dict(script='an earlier program', engine=B.get('engine'), script_sha256=sha256_file(os.path.abspath(__file__)), protocol_code_sha256=sha256_file(EP.__file__), check=a.check, result=os.path.abspath(a.result),
                result_sha256=sha256_file(a.result), label=r['label'], run_id=B['run_id'], log_evidence=float(r['log_evidence']), stored_lnl_check_max_abs=dchk, output=res, seconds=time.time() - t0)
    with open(a.out + '.json', 'x') as fh: json.dump(summ, fh, indent=1, default=float)
    if arr: np.savez(a.out + '.npz', **arr)
    print('WROTE %s.json (%.0f s)' % (a.out, time.time() - t0), flush=True)
class _Tee:
    def __init__(self, fh, orig): self.fh, self.orig = fh, orig
    def write(self, x): self.orig.write(x); self.fh.write(x); return len(x)
    def flush(self): self.orig.flush(); self.fh.flush()
def tee(path):
    sys.stdout = _Tee(open(path, 'x', buffering=1), sys.stdout)
def current(a):
    try:
        J = json.load(open(a.out + '.json')); L = open(a.out + '.log', errors='replace').read()
    except (OSError, ValueError): return False
    return (J.get('check') == a.check and J.get('result_sha256') == sha256_file(a.result) and J.get('script_sha256') == sha256_file(os.path.abspath(__file__))
            and ('WROTE %s.json' % a.out) in L)
def move_aside(prefix):
    st = time.strftime('%Y%m%dT%H%M%S')
    for ext in ('.json', '.npz', '.log'):
        if os.path.exists(prefix + ext):
            k = 0; dst = '%s%s.stale-%s' % (prefix, ext, st)
            while os.path.exists(dst): k += 1; dst = '%s%s.stale-%s-%d' % (prefix, ext, st, k)
            os.rename(prefix + ext, dst); print('MOVED ASIDE %s -> %s (incomplete or not current)' % (prefix + ext, dst), flush=True)
if __name__ == '__main__':
    main()
