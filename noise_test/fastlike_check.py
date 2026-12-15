"""Start-up check of the fast likelihood (fastlike.py) before a noise-test run samples with it.

startup_points(like, priors, fiducial, n_prior=150, n_near=50, seed=0): parameter dictionaries exactly as bilby's
dynesty wrapper passes them: n_prior points from the run's own prior transform at uniform draws of a private random
generator (bilby's global generator is not touched) and n_near points around the fiducial point (in the H1-L1 frame
when the run samples the sky there).
startup_check(fast, points, tol=1e-9): the fast likelihood against bilby's at every point, and the waveform against the
run code's source function bit for bit; it passes if the largest difference is below tol, with no non-finite mismatch
and every waveform identical. The result goes into the run's log and summary; a failure stops the run.
Imported by ssm200308_noise_test.py (SSM_FASTLIKE=1); it has no command line of its own.
"""
import copy
import numpy as np
import bilby
from bilby_cython.geometry import rotation_matrix_from_delta, time_delay_from_geocenter
from bilby_cython.time import greenwich_mean_sidereal_time

VERSION = 'fastlike_check'


def sampler_parameters(priors):
    fixed = {}
    for k in priors:
        if isinstance(priors[k], (float, int)): fixed[k] = bilby.core.prior.DeltaFunction(priors[k]).sample()
        elif isinstance(priors[k], bilby.core.prior.DeltaFunction): fixed[k] = priors[k].sample()
    keys = [k for k in priors if isinstance(priors[k], bilby.core.prior.Prior) and priors[k].is_fixed is False]
    return fixed, keys


def frame_coordinates(like, ra, dec, geocent_time):
    fr = like.reference_frame; dx = fr[0].geometry.vertex - fr[1].geometry.vertex
    Rm = np.asarray(rotation_matrix_from_delta(dx)); v = like.reference_ifo.geometry.vertex
    t = geocent_time
    for _ in range(6): t = geocent_time + time_delay_from_geocenter(v, ra, dec, t)
    th, ph = np.pi/2 - dec, ra - greenwich_mean_sidereal_time(t)
    o = Rm.T @ np.array([np.sin(th)*np.cos(ph), np.sin(th)*np.sin(ph), np.cos(th)])
    z, a = float(np.arccos(np.clip(o[2], -1, 1))), float(np.arctan2(o[1], o[0]) % (2*np.pi))
    back = like.get_sky_frame_parameters({'zenith': z, 'azimuth': a, '%s_time' % like.time_reference: float(t)})
    err = max(abs(((back['ra'] - ra + np.pi) % (2*np.pi)) - np.pi), abs(back['dec'] - dec), abs(back['geocent_time'] - geocent_time))
    return z, a, float(t), float(err)


def startup_points(like, priors, fiducial, n_prior=150, n_near=50, seed=0):
    fixed, keys = sampler_parameters(priors)
    rng = np.random.default_rng(seed); pts = []
    for _ in range(n_prior):
        x = priors.rescale(keys, rng.uniform(size=len(keys)))
        p = copy.deepcopy(fixed); p.update({k: np.float64(v) for k, v in zip(keys, x)}); pts.append(p)
    frame = not isinstance(like.reference_frame, str)
    tkey = '%s_time' % like.time_reference
    if frame: z0, a0, t0, err = frame_coordinates(like, fiducial['ra'], fiducial['dec'], fiducial['geocent_time'])
    else: err = 0.0
    amax = float(getattr(priors['chi_1'], 'maximum', 1.0)) if 'chi_1' in priors else 1.0
    for _ in range(n_near):
        q = {k: float(fiducial[k]) for k in ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'theta_jn', 'psi')}
        q['chirp_mass'] += 2e-5*rng.standard_normal(); q['mass_ratio'] = float(np.clip(q['mass_ratio'] + 0.03*rng.standard_normal(), 0.13, 1.0))
        for k in ('chi_1', 'chi_2'): q[k] = float(np.clip(q[k] + 0.05*rng.standard_normal(), -0.99*amax, 0.99*amax))
        q['theta_jn'] = float(np.clip(q['theta_jn'] + 0.2*rng.standard_normal(), 0.01, 3.13)); q['psi'] = float((q['psi'] + 0.2*rng.standard_normal()) % np.pi)
        if frame:
            q['zenith'] = float(np.clip(z0 + 0.05*rng.standard_normal(), 1e-3, np.pi - 1e-3)); q['azimuth'] = float((a0 + 0.05*rng.standard_normal()) % (2*np.pi))
            q[tkey] = t0 + 5e-4*rng.standard_normal()
        else:
            q['ra'] = float((fiducial['ra'] + 0.05*rng.standard_normal()) % (2*np.pi)); q['dec'] = float(np.clip(fiducial['dec'] + 0.05*rng.standard_normal(), -1.5, 1.5))
            q['geocent_time'] = float(fiducial['geocent_time']) + 5e-4*rng.standard_normal()
        p = copy.deepcopy(fixed); p.update({k: np.float64(q[k]) for k in keys}); pts.append(p)
    return pts, dict(frame_round_trip_error=err, n_prior=n_prior, n_near=n_near, seed=seed, keys=keys, fixed=fixed)


def startup_check(fast, points, tol=1e-9):
    r = fast.check_against_reference(points, compare_waveform=True)
    j = r['argmax']; nw_checked = sum(x[3] is not None for x in r['rows'])
    lnl = [x[1] for x in r['rows'] if np.isfinite(x[1])]
    out = dict(version=VERSION, fast=getattr(fast, 'loop_note', None), n=r['n'], max_abs_diff=float(r['max_abs_diff']), n_bit_identical=r['n'] - r['n_not_bit_identical'],
               n_nonfinite_mismatch=r['n_nonfinite_mismatch'], waveform_checked=nw_checked, waveform_not_bit_identical=r['n_waveform_mismatch'], tolerance=tol,
               lnL_range=[float(min(lnl)), float(max(lnl))] if lnl else None,
               worst=dict(index=j, fast=float(r['rows'][j][0]), bilby=float(r['rows'][j][1]), parameters={k: float(v) for k, v in points[j].items()}) if j is not None else None)
    out['pass'] = bool(out['max_abs_diff'] < tol and out['n_nonfinite_mismatch'] == 0 and out['waveform_not_bit_identical'] == 0 and nw_checked == r['n'])
    return out
