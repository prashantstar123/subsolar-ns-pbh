"""Analysis plan of the sub-solar candidate S251112cm, fixed in advance: every step of the analysis as one command.

The commands are run in order by run_s251112cm.sh (same folder); each prints readable lines and one JSON line.
  prepare RAWDIRS WORK EVENT_T DUR FLO TAG
      Segment of DUR s ending 2 s after EVENT_T, detectors H1, L1 and V1 only. A detector is used only if every second
      of the segment passes DATA and CBC_CAT1; seconds failing only CBC_CAT2 are gated. The spectrum method (median
      Welch with an FFT length equal to the segment, 256 s or 128 s, from the clean data within 12 h or within 1 h of
      the test segment) is chosen on held-out off-source segments before the analysed segment is used: the method
      whose held-out mean whitened power lies closest to 1.
      A whitening alarm compares the analysed segment with the held-out spread. Glitch gates: 0.5-s bins whose whitened
      band power exceeds 20 times the band median. Writes WORK/TAG/segment.json, gates.json, cat2_gates.json and the
      spectra <det>_offsource_psd.txt.
  pe RAWDIRS WORK TAG OUTDIR MODEL CHI NLIVE NPOOL SEED [TABLE] [test|id]
      One dynesty run with bilby's multibanded likelihood (phase marginalised, distance sampled, whole sky). MODEL NS
      (tides from the nucleonic table tables/lambda_table_nucleonic_stdcrust.npz, spin-induced quadrupole, cut-off where
      the stars touch or the lighter one fills its Roche lobe) or BH; CHI is the spin bound. The calibration of every
      detector is fitted with a cubic spline (prior from EP_CAL). Virgo's 49-51 Hz and 149-151 Hz bins are removed from
      the likelihood. Every walk attempt is recorded beside the result. 'test' runs the checks without sampling; 'id'
      prints the run identity and stops.
  windows MC_LO MC_HI FLO     the stage-1 windows of the chirp-mass range
  scan RESULT_JSON ...        the windows whose best run lies within 1 of the best log-likelihood, per hypothesis
  window RESULT_JSON ...      the stage-2 chirp-mass window from the stage-1 runs of both hypotheses
  edge RESULT_JSON ...        chirp-mass samples near the window edges (widen the window if more than 1 %)
  dmax WORK TAG MC_HI [RA DEC]   distance bound D_max = 2 x the SNR-6 reach at MC_HI, a multiple of 100 Mpc
  check WORK TAG RAWDIRS RESULT_JSON ...   the stage-1 reference log-likelihood for the second-stage test of 'decide'
  decide [EP_REF=<value>] RESULT_JSON ...   combined evidences per hypothesis, Bayes factors and verdicts
  mlpoint RAWDIRS WORK TAG OUT RESULT_JSON ...   maximum-likelihood point of a low-spin fit (the injection point)
  ntwindows RAWDIRS EVENT_T DUR DETS   the usable real-noise windows within 12 h of the event
  ntrepeats RESULT_JSON ...   the noise-test runs that fail the walk test and need their one repeat (seed + 100)
  ntstat OBS RESULT_JSON ...  noise-test count: exceedances of OBS, range of the Monte Carlo p-value, 95 % upper limit
  valcheck SCAN_OUTPUT POINT_JSON   the first stage selected a window that holds the injected chirp mass
Environment of 'pe': EP_MC_LO and EP_MC_HI (chirp-mass prior, required), EP_CAL (o4 or envelope:DIR, required) and
EP_ENVELOPES, EP_GATES (0: without the glitch gates), EP_DMAX (distance bound, default 300 Mpc), EP_FMAX (default
1600 Hz), EP_ROLLOFF (default 0.4 s), EP_CHANGE (a run repeated with the change of a check; the change 'quadrupole'
reads kappa_ht_ratio.json beside this file), EP_INJ_PARAMS (validation injection), EP_NT_MODE, EP_NT_SEED and
EP_NT_PARAMS (noise test). 'prepare' also reads EP_PSD_EXCLUDE and the injection settings; 'scan' and 'window' read
EP_WINDOWS and EP_SELECTED (the outputs of 'windows' and 'scan'); 'mlpoint' reads EP_MLPOINT_MODEL (BH or NS).
Walk test: at most 1 % of walks without an accepted step, at most 1 % cut short (at the limit of 5000000 proposals with
fewer than 60 accepted steps), a 10th percentile of accepted steps over the second half of the run in time of at least
30, and an attempt record that covers the run. A run that fails it is left out of every step.
Every number of 'decide' and 'ntstat' comes from the shared module evidence_combine.py (checksum pinned). Every run
writes <label>_config.json with its full identity and is never resumed with another configuration.
"""
import sys, os, json, glob, hashlib, re, math, numpy as np
FS_I = 4096; PAD = 64; BANDS = [(25, 40), (40, 60), (60, 100), (100, 200), (200, 500)]; THR = 20.0; GH, GT = 1.0, 0.5
FLAGS = ('DATA', 'CBC_CAT1', 'CBC_CAT2'); DROP_FLAGS = ('DATA', 'CBC_CAT1'); GATE_FLAG = 'CBC_CAT2'
PSD_SPAN = 43200; PSD_MARGIN = 16; PSD_EDGE = 16; PSD_ROLLOFF = 0.4; PSD_OVERLAP = 0.5; PSD_MIN_SEG = 8; PSD_MIN_FFT = 4; PSD_MIN_RUN = 64
AUTOGATE = dict(tzero=1.0, threshold=50.0, cluster_window=0.5, whiten=True); AUTOGATE_TPAD = 0.5
PIECE_MAX, PIECE_PAD = 16384, 64
DEC_FACTOR, DEC_CHUNK, DEC_MARGIN, FS_16K = 4, 4096, 16, 16384
DMIN = 5.0
TABLE_NUC = 'lambda_table_nucleonic_stdcrust.npz'
TABLE_NUC_SHA256 = '7d6fb0d6b385a0ea3a2373e40e9e239448b038ef5789ca43674017c066b8a342'
def _runs(mask):
    e = np.diff(np.r_[0, np.asarray(mask, int), 0]); return list(zip(np.where(e == 1)[0].tolist(), np.where(e == -1)[0].tolist()))
def files_for(rawdirs, det):
    out = {FS_I: {}, FS_16K: {}}
    for rd in rawdirs.split(':'):
        for f in glob.glob(os.path.join(rd, f'{det[0]}-{det}_GWOSC_*.hdf5')):
            b = os.path.basename(f); rate = FS_I if '_4KHZ_' in b else (FS_16K if '_16KHZ_' in b else 0)
            if rate: p = b.rsplit('.', 1)[0].split('-'); out[rate].setdefault(int(p[-2]), (int(p[-1]), f))
    rate = FS_I if out[FS_I] else FS_16K
    return [(s, d, f, rate) for s, (d, f) in sorted(out[rate].items())]
def _read_native(path, s, a, b, rate):
    import h5py
    with h5py.File(path, 'r') as h:
        st = h['strain/Strain']; assert abs(float(st.attrs['Xstart']) - s) < 1e-6 and round(1/float(st.attrs['Xspacing'])) == rate, path
        x = st[(a - s)*rate:(b - s)*rate].astype(float); dq = h['quality/simple/DQmask'][a - s:b - s]
        names = [n.decode() if isinstance(n, bytes) else n for n in h['quality/simple/DQShortnames'][:]]
    return x, dq, names
def decimate_4096(x16):
    from scipy.signal import decimate
    return decimate(x16, DEC_FACTOR, ftype='iir', zero_phase=True)
def read_span(rawdirs, det, t0, t1):
    fl = files_for(rawdirs, det); x = np.full((t1 - t0)*FS_I, np.nan); dq = np.zeros(t1 - t0, np.int64); names = None
    if not fl: return x, dq, names
    if fl[0][3] == FS_I:
        for s, d, f, _ in fl:
            a, b = max(t0, s), min(t1, s + d)
            if a >= b: continue
            xx, qq, names = _read_native(f, s, a, b, FS_I); x[(a - t0)*FS_I:(b - t0)*FS_I] = xx; dq[a - t0:b - t0] = qq
        return x, dq, names
    for c0 in range(t0, t1, DEC_CHUNK):
        c1 = min(t1, c0 + DEC_CHUNK); r0, r1 = c0 - DEC_MARGIN, c1 + DEC_MARGIN; y = np.full((r1 - r0)*FS_16K, np.nan)
        for s, d, f, _ in fl:
            a, b = max(r0, s), min(r1, s + d)
            if a >= b: continue
            xx, qq, nm = _read_native(f, s, a, b, FS_16K); y[(a - r0)*FS_16K:(b - r0)*FS_16K] = xx
            ia, ib = max(a, c0), min(b, c1)
            if ia < ib: dq[ia - t0:ib - t0] = qq[ia - a:ib - a]; names = nm
        z = np.full((r1 - r0)*FS_I, np.nan)
        for u0, u1 in _runs(np.isfinite(y.reshape(-1, FS_16K)).all(axis=1)): z[u0*FS_I:u1*FS_I] = decimate_4096(y[u0*FS_16K:u1*FS_16K])
        x[(c0 - t0)*FS_I:(c1 - t0)*FS_I] = z[(c0 - r0)*FS_I:(c1 - r0)*FS_I]
    return x, dq, names
def gate(x, fs, tc):
    a = np.abs(np.arange(len(x))/fs - tc); w = np.ones_like(x); w[a <= GH] = 0.0; m = (a > GH) & (a < GH + GT); w[m] = 0.5*(1 - np.cos(np.pi*(a[m] - GH)/GT)); return x*w
def psd_segments(stretches, L, start):
    S = int(PSD_OVERLAP*L); segs = []
    for a, b, k in stretches:
        n = (b - a - L)//S + 1 if b - a >= L else 0
        if n <= 0: continue
        segs += [(b - L - j*S, k) for j in range(n)][::-1] if b <= start else [(a + j*S, k) for j in range(n)]
    return sorted(segs)
def _psd_load(rawdirs, det, event_t, start, dur, tmpdir):
    import time
    from scipy.signal import butter, sosfiltfilt
    from gwpy.timeseries import TimeSeries
    t00 = time.time(); FS = FS_I; T_lo = int(np.floor(event_t)) - PSD_SPAN; T_hi = int(np.ceil(event_t)) + PSD_SPAN; spans = []
    for s, d, f, r in files_for(rawdirs, det):
        a, b = max(T_lo, s), min(T_hi, s + d)
        if a >= b: continue
        if spans and spans[-1][1] == a: spans[-1][1] = b
        else: spans.append([a, b])
    sos = butter(8, 15.0, btype='highpass', fs=FS, output='sos'); bufs, tmpf, autogates, stretches = [], [], [], []; nflag = nnan = nshort = npiece = 0
    for k, (a, b) in enumerate(spans):
        n = b - a
        if n > PIECE_MAX: fn = os.path.join(tmpdir, '.%s_psdbuf_%d.npy' % (det, a)); tmpf.append(fn); buf = np.lib.format.open_memmap(fn, mode='w+', dtype=float, shape=(n*FS,))
        else: buf = np.zeros(n*FS)
        okm = np.zeros(n, bool); edge = np.zeros(n, bool); m = int(np.ceil(n/PIECE_MAX)); bnd = [a + (n*j)//m for j in range(m + 1)]
        for p0, p1 in zip(bnd[:-1], bnd[1:]):
            npiece += 1; r0, r1 = max(a, p0 - PIECE_PAD), min(b, p1 + PIECE_PAD); x, dq, names = read_span(rawdirs, det, r0, r1)
            bit = {nm: j for j, nm in enumerate(names or [])}; good = np.ones(r1 - r0, bool)
            for nm in FLAGS: good &= ((dq >> bit[nm]) & 1).astype(bool) if nm in bit else False
            fin = np.isfinite(x.reshape(-1, FS)).all(axis=1); y = np.zeros_like(x); keep = np.zeros(r1 - r0, bool); I = slice(p0 - r0, p1 - r0)
            nnan += int((~fin)[I].sum()); nflag += int((fin & ~good)[I].sum())
            sec = np.arange(r0, r1); off = (sec < start - PSD_MARGIN) | (sec >= start + dur + PSD_MARGIN)
            if os.environ.get('EP_PSD_EXCLUDE', ''): xa, xb = (int(float(v)) for v in os.environ['EP_PSD_EXCLUDE'].split(',')); off &= ~((sec >= xa - PSD_MARGIN) & (sec < xb + PSD_MARGIN))
            for u0, u1 in _runs(fin & good & off):
                if u1 - u0 < PSD_MIN_RUN: nshort += int(min(u1, p1 - r0) - max(u0, p0 - r0)) if min(u1, p1 - r0) > max(u0, p0 - r0) else 0; continue
                z = sosfiltfilt(sos, x[u0*FS:u1*FS]); ts = TimeSeries(z, t0=r0 + u0, sample_rate=FS)
                G = [[float(g0), float(g1)] for g0, g1 in ts.find_gates(tzero=AUTOGATE['tzero'], threshold=AUTOGATE['threshold'], cluster_window=AUTOGATE['cluster_window'], whiten=AUTOGATE['whiten'])]
                y[u0*FS:u1*FS] = ts.mask(deadtime=[tuple(g) for g in G], const=0, tpad=AUTOGATE_TPAD).value if G else z
                keep[u0:u1] = True; del z, ts
                autogates += [g for g in G if p0 <= 0.5*(g[0] + g[1]) < p1]
                if u0 > 0 or r0 == a: e0 = r0 + u0; edge[max(0, e0 - a):max(0, min(n, e0 + PSD_EDGE - a))] = True
                if u1 < r1 - r0 or r1 == b: e1 = r0 + u1; edge[max(0, e1 - PSD_EDGE - a):max(0, min(n, e1 - a))] = True
            buf[(p0 - a)*FS:(p1 - a)*FS] = y[I.start*FS:I.stop*FS]; okm[p0 - a:p1 - a] = (good & fin & keep)[I]; del x, y
        s = np.arange(a, b); use = okm & ~edge & ((s < start - PSD_MARGIN) | (s >= start + dur + PSD_MARGIN))
        if os.environ.get('EP_PSD_EXCLUDE', ''): xa, xb = (int(float(v)) for v in os.environ['EP_PSD_EXCLUDE'].split(',')); use &= ~((s >= xa - PSD_MARGIN) & (s < xb + PSD_MARGIN))
        stretches += [(a + i0, a + i1, k) for i0, i1 in _runs(use)]; bufs.append((a, buf))
    info = dict(span_gps=[T_lo, T_hi], extra_exclusion=os.environ.get('EP_PSD_EXCLUDE', '') or None, data_spans=spans, pieces=npiece, flagged_seconds=nflag, nonfinite_seconds=nnan,
                short_run_seconds=nshort, autogates=autogates, n_autogates=len(autogates), stretches=[[a, b] for a, b, k in stretches])
    return bufs, stretches, info, tmpf, t00
def psd_bilby_pipe(rawdirs, det, event_t, start, dur, tmpdir):
    import time
    from scipy.signal import butter, sosfiltfilt, get_window
    from scipy.signal._spectral_py import _median_bias
    from gwpy.timeseries import TimeSeries
    t00 = time.time(); FS = FS_I; T_lo = int(np.floor(event_t)) - PSD_SPAN; T_hi = int(np.ceil(event_t)) + PSD_SPAN; spans = []
    for s, d, f, r in files_for(rawdirs, det):
        a, b = max(T_lo, s), min(T_hi, s + d)
        if a >= b: continue
        if spans and spans[-1][1] == a: spans[-1][1] = b
        else: spans.append([a, b])
    sos = butter(8, 15.0, btype='highpass', fs=FS, output='sos'); bufs, tmpf, autogates, stretches = [], [], [], []; nflag = nnan = nshort = npiece = 0
    for k, (a, b) in enumerate(spans):
        n = b - a
        if n > PIECE_MAX: fn = os.path.join(tmpdir, '.%s_psdbuf_%d.npy' % (det, a)); tmpf.append(fn); buf = np.lib.format.open_memmap(fn, mode='w+', dtype=float, shape=(n*FS,))
        else: buf = np.zeros(n*FS)
        okm = np.zeros(n, bool); edge = np.zeros(n, bool); m = int(np.ceil(n/PIECE_MAX)); bnd = [a + (n*j)//m for j in range(m + 1)]
        for p0, p1 in zip(bnd[:-1], bnd[1:]):
            npiece += 1; r0, r1 = max(a, p0 - PIECE_PAD), min(b, p1 + PIECE_PAD); x, dq, names = read_span(rawdirs, det, r0, r1)
            bit = {nm: j for j, nm in enumerate(names or [])}; good = np.ones(r1 - r0, bool)
            for nm in FLAGS: good &= ((dq >> bit[nm]) & 1).astype(bool) if nm in bit else False
            fin = np.isfinite(x.reshape(-1, FS)).all(axis=1); y = np.zeros_like(x); keep = np.zeros(r1 - r0, bool); I = slice(p0 - r0, p1 - r0)
            nnan += int((~fin)[I].sum()); nflag += int((fin & ~good)[I].sum())
            for u0, u1 in _runs(fin):
                if u1 - u0 < PSD_MIN_RUN: nshort += int(min(u1, p1 - r0) - max(u0, p0 - r0)) if min(u1, p1 - r0) > max(u0, p0 - r0) else 0; continue
                z = sosfiltfilt(sos, x[u0*FS:u1*FS]); ts = TimeSeries(z, t0=r0 + u0, sample_rate=FS)
                G = [[float(g0), float(g1)] for g0, g1 in ts.find_gates(tzero=AUTOGATE['tzero'], threshold=AUTOGATE['threshold'], cluster_window=AUTOGATE['cluster_window'], whiten=AUTOGATE['whiten'])]
                y[u0*FS:u1*FS] = ts.mask(deadtime=[tuple(g) for g in G], const=0, tpad=AUTOGATE_TPAD).value if G else z
                keep[u0:u1] = True; del z, ts
                autogates += [g for g in G if p0 <= 0.5*(g[0] + g[1]) < p1]
                if u0 > 0 or r0 == a: e0 = r0 + u0; edge[max(0, e0 - a):max(0, min(n, e0 + PSD_EDGE - a))] = True
                if u1 < r1 - r0 or r1 == b: e1 = r0 + u1; edge[max(0, e1 - PSD_EDGE - a):max(0, min(n, e1 - a))] = True
            buf[(p0 - a)*FS:(p1 - a)*FS] = y[I.start*FS:I.stop*FS]; okm[p0 - a:p1 - a] = (good & fin & keep)[I]; del x, y
        s = np.arange(a, b); use = okm & ~edge & ((s < start - PSD_MARGIN) | (s >= start + dur + PSD_MARGIN))
        if os.environ.get('EP_PSD_EXCLUDE', ''): xa, xb = (int(float(v)) for v in os.environ['EP_PSD_EXCLUDE'].split(',')); use &= ~((s >= xa - PSD_MARGIN) & (s < xb + PSD_MARGIN))
        stretches += [(a + i0, a + i1, k) for i0, i1 in _runs(use)]; bufs.append((a, buf))
    counts = {}; F = dur
    while F >= PSD_MIN_FFT:
        counts[F] = len(psd_segments(stretches, F, start))
        if counts[F] >= PSD_MIN_SEG: break
        F //= 2
    info = dict(span_gps=[T_lo, T_hi], extra_exclusion=os.environ.get('EP_PSD_EXCLUDE', '') or None, data_spans=spans, pieces=npiece, flagged_seconds=nflag, nonfinite_seconds=nnan, short_run_seconds=nshort,
                autogates=autogates, n_autogates=len(autogates), stretches=[[a, b] for a, b, k in stretches], segments_by_fft_length={str(k): v for k, v in counts.items()})
    if F < PSD_MIN_FFT:
        for fn in tmpf: os.remove(fn)
        info['error'] = 'fewer than %d segments for every power-of-two FFT length from %d s down to %d s' % (PSD_MIN_SEG, dur, PSD_MIN_FFT); return None, None, info
    segs = psd_segments(stretches, F, start); N = F*FS; alpha = 2*PSD_ROLLOFF/F; w = get_window(('tukey', alpha), N); scale = 2.0/(FS*np.sum(w**2)); nb = N//2 + 1
    if len(segs)*nb*8 > 1.5e9: fn = os.path.join(tmpdir, '.%s_psdpers.npy' % det); tmpf.append(fn); pers = np.lib.format.open_memmap(fn, mode='w+', dtype=float, shape=(len(segs), nb))
    else: pers = np.empty((len(segs), nb))
    for i, (s0, k) in enumerate(segs):
        a, buf = bufs[k]; y = np.array(buf[(s0 - a)*FS:(s0 - a + F)*FS]); y = y - y.mean(); X = np.fft.rfft(y*w); p = (X.real**2 + X.imag**2)*scale; p[0] /= 2; p[-1] /= 2; pers[i] = p
    P = np.empty(nb); mb = float(_median_bias(len(segs)))
    for j in range(0, nb, 1 << 20): P[j:j + (1 << 20)] = np.median(pers[:, j:j + (1 << 20)], axis=0)/mb
    fF = np.arange(nb)/F; fD = np.arange(dur*FS//2 + 1)/dur; PD = P if F == dur else np.interp(fD, fF, P)
    del pers, bufs
    for fn in tmpf: os.remove(fn)
    info.update(fft_length_s=F, fallback_interpolated_to_1_over_D=(F != dur), n_segments=len(segs), segment_starts=[s0 for s0, k in segs], stride_s=int(PSD_OVERLAP*F),
                tukey_alpha=alpha, tukey_roll_off_s=PSD_ROLLOFF, median_bias=mb, seconds=round(time.time() - t00, 1))
    return fD, PD, info
HO_METHODS = dict(A=(None, None), B=(256, None), C=(256, 3600), D=(128, 3600), E=(128, None))
HO_MAXTEST, HO_MINSEG, HO_ROLLOFF, HO_FLOOR, HO_SDF = 40, 128, 0.4, 0.05, 3.0
HO_SCALE = 1e40
def ho_bands(fmax): return [(25, 40), (40, 60), (60, 100), (100, 200), (200, 500), (500, 1000), (1000, int(fmax))]
def _ho_pergrams(bufs, segs, L, f_lo, f_hi):
    from scipy.signal import get_window
    N = L*FS_I; w = get_window(('tukey', 2*HO_ROLLOFF/L), N); sc = 2.0/(FS_I*np.sum(w**2)); fr = np.arange(N//2 + 1)/L; m = (fr >= f_lo) & (fr <= f_hi)
    out = np.empty((len(segs), int(m.sum())), np.float32)
    for i, (s0, k) in enumerate(segs):
        a, buf = bufs[k]; y = np.array(buf[(s0 - a)*FS_I:(s0 - a + L)*FS_I]); y = y - y.mean(); X = np.fft.rfft(y*w); out[i] = ((X.real**2 + X.imag**2)*(sc*HO_SCALE))[m]
    return fr[m], out
def _ho_welch(bufs, stretches, L, start, dur, near=None):
    from scipy.signal import get_window
    from scipy.signal._spectral_py import _median_bias
    segs = psd_segments(stretches, L, start)
    if near: segs = [(s0, k) for s0, k in segs if s0 + L > start - PSD_MARGIN - near and s0 < start + dur + PSD_MARGIN + near]
    N = L*FS_I; w = get_window(('tukey', 2*HO_ROLLOFF/L), N); sc = 2.0/(FS_I*np.sum(w**2)); nb = N//2 + 1; P = np.empty(nb); mb = float(_median_bias(len(segs)))
    for j0 in range(0, nb, 1 << 18):
        j1 = min(nb, j0 + (1 << 18)); pc = np.empty((len(segs), j1 - j0))
        for i, (s0, k) in enumerate(segs):
            a, buf = bufs[k]; y = np.array(buf[(s0 - a)*FS_I:(s0 - a + L)*FS_I]); y = y - y.mean(); X = np.fft.rfft(y*w)[j0:j1]; pc[i] = (X.real**2 + X.imag**2)*sc
        P[j0:j1] = np.median(pc, axis=0)/mb
    P[0] /= 2; P[-1] /= 2; fF = np.arange(nb)/L; fD = np.arange(dur*FS_I//2 + 1)/dur
    return fD, (P if L == dur else np.interp(fD, fF, P)), len(segs), [s0 for s0, k in segs]
def _ho_whiten(bufs, s0, k, dur, f, S, bands, gates=(), excl=()):
    from scipy.signal import get_window
    a, buf = bufs[k]; y = np.array(buf[(s0 - a)*FS_I:(s0 - a + dur)*FS_I])
    for tc in gates: y = gate(y, FS_I, tc)
    y = y - y.mean(); w = get_window(('tukey', 2*HO_ROLLOFF/dur), dur*FS_I)
    D = np.fft.rfft(y*w)/FS_I; ft = np.fft.rfftfreq(dur*FS_I, 1/FS_I); r = 2*np.abs(D)**2/(np.interp(ft, f, S)*dur*np.mean(w**2))
    keep = np.ones(len(ft), bool)
    for lo_, hi_ in excl: keep &= ~((ft > lo_) & (ft < hi_))
    return [float(r[(ft >= lo) & (ft < hi) & keep].mean()) for lo, hi in bands]
def psd_heldout(rawdirs, dets, event_t, start, dur, fmax, tmpdir, gate_finder=None):
    import time
    bands = ho_bands(fmax); L = {k: (v[0] or dur) for k, v in HO_METHODS.items()}; loaded, summ, t00 = {}, {}, time.time()
    for det in dets:
        bufs, stretches, info, tmpf, _ = _psd_load(rawdirs, det, event_t, start, dur, tmpdir)
        tests = psd_segments(stretches, dur, start)
        if len(tests) > HO_MAXTEST: tests = [tests[int(round(j*(len(tests) - 1)/(HO_MAXTEST - 1)))] for j in range(HO_MAXTEST)]
        loaded[det] = (bufs, stretches, info, tmpf, tests)
        res = {k: [] for k in HO_METHODS}; nused = {k: [] for k in HO_METHODS}
        for k, (Lk, near) in HO_METHODS.items():
            segs = psd_segments(stretches, L[k], start)
            if not segs: continue
            fr, Pg = _ho_pergrams(bufs, segs, L[k], 25.0, float(fmax)); st = np.array([s0 for s0, kk in segs])
            from scipy.signal._spectral_py import _median_bias
            for s0, kb in tests:
                sel = (st + L[k] <= s0 - PSD_MARGIN) | (st >= s0 + dur + PSD_MARGIN)
                if near: sel &= (st + L[k] > s0 - PSD_MARGIN - near) & (st < s0 + dur + PSD_MARGIN + near)
                n = int(sel.sum())
                if n < 3: continue
                S = np.median(Pg[sel], axis=0).astype(float)/(float(_median_bias(n))*HO_SCALE); res[k].append(_ho_whiten(bufs, s0, kb, dur, fr, S, bands, excl=VIRGO_NOTCHES.get(det, ()))); nused[k].append(n)
            del Pg
        summ[det] = {k: dict(mean=np.mean(res[k], axis=0).round(4).tolist() if res[k] else None, sd=np.std(res[k], axis=0, ddof=1).round(4).tolist() if len(res[k]) > 1 else None,
                             n_tests=len(res[k]), nseg_median=int(np.median(nused[k])) if nused[k] else 0) for k in HO_METHODS}
        print('HELDOUT %s: %d test segments of %d s; %s (%.0f s)' % (det, len(tests), dur, '; '.join('%s %s' % (k, ' '.join('%.3f' % v for v in (summ[det][k]['mean'] or []))) for k in HO_METHODS), time.time() - t00), flush=True)
    hi = [j for j, (lo, up) in enumerate(bands) if lo >= 60]; worst, nev = {}, {}
    nevd = {d: {k: len([1 for s0, kk in psd_segments(loaded[d][1], L[k], start) if (not near) or (s0 + L[k] > start - PSD_MARGIN - near and s0 < start + dur + PSD_MARGIN + near)])
                    for k, (Lk, near) in HO_METHODS.items()} for d in dets}
    usable = {d: [k for k in HO_METHODS if summ[d][k]['mean'] is not None and summ[d][k]['sd'] is not None and nevd[d][k] >= HO_MINSEG] for d in dets}
    left = {}
    for d in dets:
        if not usable[d]: left[d] = ('fewer clean off-source data than every candidate spectrum method needs (two held-out test segments, each with at least three training '
                                     'segments, and %d averages): test segments %s, averages %s' % (HO_MINSEG, {k: summ[d][k]['n_tests'] for k in HO_METHODS}, nevd[d]))
    keep = [d for d in dets if d not in left]; common = [k for k in HO_METHODS if all(k in usable[d] for d in keep)]
    while keep and not common:
        d0 = min(keep, key=lambda d: (len(usable[d]), sum(nevd[d].values()))); keep.remove(d0)
        left[d0] = 'no candidate spectrum method that serves the other detectors has enough clean off-source data here (usable methods %s)' % usable[d0]
        common = [k for k in HO_METHODS if all(k in usable[d] for d in keep)]
    for d in sorted(left):
        print('HELDOUT %s LEFT OUT: %s' % (d, left[d]), flush=True)
        for fn in loaded[d][3]:
            try: os.remove(fn)
            except OSError: pass
    if not keep: raise SystemExit('psd_heldout: no detector has enough clean off-source data for any candidate spectrum method (%s)' % '; '.join('%s: %s' % kv for kv in sorted(left.items())))
    for k in common: worst[k] = max(abs(summ[d][k]['mean'][j] - 1) for d in keep for j in hi); nev[k] = min(nevd[d][k] for d in keep)
    choice = min(common, key=lambda k: worst[k]); print('HELDOUT CHOICE %s (largest |held-out mean - 1| from 60 Hz up: %s; event averages %s)' % (choice, {k: round(v, 4) for k, v in worst.items()}, nev), flush=True)
    per = {}
    for det in keep:
        bufs, stretches, info, tmpf, tests = loaded[det]; Lk, near = HO_METHODS[choice]
        fD, PD, nseg, starts = _ho_welch(bufs, stretches, L[choice], start, dur, near)
        mean, sd = summ[det][choice]['mean'], summ[det][choice]['sd']; gm = None
        gts = list(gate_finder(det, fD, PD)) if gate_finder else []
        if gts:
            from scipy.signal._spectral_py import _median_bias
            segs = psd_segments(stretches, L[choice], start); fr, Pg = _ho_pergrams(bufs, segs, L[choice], 25.0, float(fmax)); st = np.array([s0 for s0, kk in segs]); vals = []
            for s0, kb in tests:
                sel = (st + L[choice] <= s0 - PSD_MARGIN) | (st >= s0 + dur + PSD_MARGIN)
                if near: sel &= (st + L[choice] > s0 - PSD_MARGIN - near) & (st < s0 + dur + PSD_MARGIN + near)
                n = int(sel.sum())
                if n < 3: continue
                S = np.median(Pg[sel], axis=0).astype(float)/(float(_median_bias(n))*HO_SCALE); vals.append(_ho_whiten(bufs, s0, kb, dur, fr, S, bands, gates=gts, excl=VIRGO_NOTCHES.get(det, ())))
            del Pg
            if len(vals) >= 2: gm = dict(mean=np.mean(vals, axis=0).round(4).tolist(), sd=np.std(vals, axis=0, ddof=1).round(4).tolist(), n_tests=len(vals), gates=gts); mean, sd = gm['mean'], gm['sd']
        width = [max(HO_FLOOR, HO_SDF*v) for v in sd]
        info.update(method=choice, fft_length_s=L[choice], near_s=near, n_segments=nseg, segment_starts=starts, tukey_roll_off_s=HO_ROLLOFF, heldout=summ[det],
                    alarm_width=width, alarm_centre=mean, alarm_centre_ungated=summ[det][choice]['mean'], heldout_gated=gm, bands=bands, seconds=round(time.time() - t00, 1))
        per[det] = dict(f=fD, P=PD, info=info)
        for fn in tmpf:
            try: os.remove(fn)
            except OSError: pass
        print('HELDOUT %s: method %s, %d averages%s' % (det, choice, nseg, (' | held-out values gated like the analysed segment at %s s' % gts) if gm else ''), flush=True)
    return dict(method=choice, worst=worst, event_averages=nev, per_det=per, summaries=summ, bands=bands, left_out=left)
PSD_RULE_HELDOUT = dict(method=': chosen on held-out off-source D-segments among A = FFT length D, B = 256 s, C = 256 s within 3600 s, '
                    'D = 128 s within 3600 s, E = 128 s (median Welch, stride half the FFT length, Tukey roll-off 0.4 s): the smallest largest |held-out mean '
                    'whitened power - 1| over detectors and bands from 60 Hz up, at least 128 averages; whitening alarm = held-out mean +- max(0.05, 3 sd), '
                    'no detector dropped; alarmed bands and bands with width > 0.10 get the rescaled-spectrum analysis (post checks); the loud glitches of these data are searched only in '
                    'the seconds that are finite, pass the DATA, CBC_CAT1 and CBC_CAT2 checks and lie outside the analysed segment and the extra exclusion, each with its margin')
PSD_RULE = dict(method='bilby_pipe: median Welch, FFT length = segment duration D (if fewer than %d segments: the largest power of two <= D with >= %d, '
                'interpolated linearly to the 1/D grid), overlap %.1f, Tukey roll-off %.1f s, constant detrend, median bias correction' % (PSD_MIN_SEG, PSD_MIN_SEG, PSD_OVERLAP, PSD_ROLLOFF),
                data='all clean data within +-%d s of the event: DATA, CBC_CAT1 and CBC_CAT2 pass, finite, outside [start - %d, start + D + %d), %d s from data edges, '
                'runs >= %d s' % (PSD_SPAN, PSD_MARGIN, PSD_MARGIN, PSD_EDGE, PSD_MIN_RUN), highpass='Butterworth order 8, 15 Hz, sosfiltfilt per continuous run',
                autogating='gwpy TimeSeries.find_gates(tzero=1.0, threshold=50.0, cluster_window=0.5, whiten=True), TimeSeries.mask(const=0, tpad=0.5)',
                alignment='end-aligned before the event, start-aligned after it, stride FFT/2', pieces='continuous data > %d s in pieces with %d s overlap' % (PIECE_MAX, PIECE_PAD))
NT_SCHEMA = 'event_protocol noise test 1'
def nt_settings(seg):
    mode = os.environ.get('EP_NT_MODE', ''); others = sorted(k for k in os.environ if k.startswith('EP_NT_') and k != 'EP_NT_MODE' and os.environ[k] != '')
    if mode not in ('', 'gauss', 'real', 'zero'): raise SystemExit('ERROR: EP_NT_MODE must be gauss, real or zero, got %r' % mode)
    if not mode:
        if others: raise SystemExit('ERROR: %s set without EP_NT_MODE' % others)
        return None
    pf = os.environ.get('EP_NT_PARAMS', '')
    if not pf: raise SystemExit('ERROR: EP_NT_MODE=%s needs EP_NT_PARAMS' % mode)
    P = json.load(open(pf)); sky = os.environ.get('EP_NT_SKY', 'earthfixed')
    if sky not in ('earthfixed', 'radec'): raise SystemExit('ERROR: EP_NT_SKY must be earthfixed or radec')
    p = {k: float(P['params'].get(k, 0.0)) for k in ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'luminosity_distance', 'theta_jn', 'psi', 'ra', 'dec', 'geocent_time', 'phase')}
    shift = float(seg['start']) - float(P['onsource_start']); inj = dict(p, geocent_time=p['geocent_time'] + shift)
    if sky == 'earthfixed' and shift != 0.0:
        import lal
        inj['ra'] = float((p['ra'] + lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(inj['geocent_time'])) - lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(p['geocent_time']))) % (2*np.pi))
    if mode == 'gauss':
        s = os.environ.get('EP_NT_SEED', '')
        if not s.isdigit(): raise SystemExit('ERROR: gauss mode needs EP_NT_SEED = a non-negative integer')
        seed = int(s); nseeds = {d: int(hashlib.sha256(('ep_r8nt gauss noise|%d|%s' % (seed, d)).encode()).hexdigest()[:8], 16) % (2**31 - 1) for d in seg['used']}
        kind = {'kind': 'gauss', 'seed': seed}; tag = 'gauss_s%d' % seed
        if shift != 0.0: raise SystemExit('ERROR: gauss mode runs on the on-source tag (its spectra), not on a window')
    elif mode == 'zero':
        if os.environ.get('EP_NT_SEED', ''): raise SystemExit('ERROR: zero mode takes no seed')
        nseeds = None; kind = {'kind': 'zero'}; tag = 'zero'
    else:
        if os.environ.get('EP_NT_SEED', ''): raise SystemExit('ERROR: real mode takes no seed (the window is the work tag)')
        nseeds = None; kind = {'kind': 'real', 'gps': int(seg['start'])}; tag = 'real_t%d' % int(seg['start'])
    detail = dict(schema=NT_SCHEMA, mode=mode, noise_seeds=nseeds, sky=sky, shift_s=shift, injection_model='black hole (TaylorF2, Lambda 0, dQuadMon 0, f_ISCO taper) on [FLO, FMAX]',
                  injection_file=P['params'], injection=inj, fit=dict(model=P.get('model'), spin_bound=P.get('spin_bound'), log_likelihood_ratio=P.get('log_likelihood_ratio')),
                  noise=('bilby set_strain_data_from_power_spectral_density with the tag spectra, seeded per detector; full-band inverse FFT; no high-pass' if mode == 'gauss' else
                         'zero data' if mode == 'zero' else 'the real strain of the window (high-passed as the analysis)'))
    detail['injection_order'] = 'r20: the signal is added to the strain before the high-pass, the gates and the window (r8-r19: after them)'
    return dict(mode=mode, kind=kind, tag=tag, detail=detail, inj=inj, nseeds=nseeds, params_sha256=_sha256(pf), inj_model='BH')
def nt_noise(det, od, START, DUR, NT):
    import bilby
    if NT['mode'] == 'zero': return np.zeros(int(DUR*FS_I))
    e = bilby.gw.detector.get_empty_interferometer(det); P = np.loadtxt(os.path.join(od, f'{det}_offsource_psd.txt'))
    e.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
    bilby.core.utils.random.seed(NT['nseeds'][det]); e.set_strain_data_from_power_spectral_density(sampling_frequency=FS_I, duration=DUR, start_time=START)
    e.minimum_frequency = 0.0; e.maximum_frequency = FS_I/2; return bilby.core.utils.infft(e.strain_data.frequency_domain_strain, FS_I)
def nt_fp(a): return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
INJ_SCHEMA = 'event_protocol validation injection 1'
INJ_TABLE_MAX_NODES = 20001
def inj_table(inj, dmax=300.0):
    dl = float(inj['luminosity_distance']); dmax = float(dmax)
    if not (math.isfinite(dl) and dl >= DMIN): refuse('invalid injection luminosity_distance=%r (must be finite and >= %g Mpc)' % (inj.get('luminosity_distance'), DMIN))
    if not (math.isfinite(dmax) and dmax > DMIN): refuse('invalid recovery distance bound dmax=%r (must be finite and > %g Mpc)' % (dmax, DMIN))
    if dl <= dmax: return dmax, int(np.ceil(round((dmax - DMIN)/0.1, 6))) + 1
    dm = 1.01*dl; return dm, min(int(np.ceil(round((dm - DMIN)/0.1, 6))) + 1, INJ_TABLE_MAX_NODES)
def inj_settings(seg):
    pf = os.environ.get('EP_INJ_PARAMS', '')
    if not pf: return None
    P = json.load(open(pf)); m = P.get('model'); sky = os.environ.get('EP_INJ_SKY', 'earthfixed')
    if m not in ('BH', 'NS'): raise SystemExit('ERROR (r20): EP_INJ_PARAMS %s names no model BH or NS' % pf)
    if sky not in ('earthfixed', 'radec'): raise SystemExit('ERROR (r20): EP_INJ_SKY must be earthfixed or radec')
    keys = ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'luminosity_distance', 'theta_jn', 'psi', 'ra', 'dec', 'geocent_time', 'phase') + (('eos_index',) if m == 'NS' else ())
    p = {k: float(P['params'][k]) if k in ('chirp_mass', 'mass_ratio', 'luminosity_distance', 'geocent_time', 'eos_index') else float(P['params'].get(k, 0.0)) for k in keys}
    if P.get('onsource_event_t') is None: raise SystemExit('ERROR (r20): %s has no onsource_event_t (an injection point written by mlpoint of r20 is needed)' % pf)
    shift = float(seg['event_t']) - float(P['onsource_event_t']); inj = dict(p, geocent_time=p['geocent_time'] + shift)
    if sky == 'earthfixed' and shift != 0.0:
        import lal
        inj['ra'] = float((p['ra'] + lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(inj['geocent_time'])) - lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(p['geocent_time']))) % (2*np.pi))
    detail = dict(schema=INJ_SCHEMA, model=m, sky=sky, shift_s=shift, injection=inj, injection_file=P['params'], fit=dict(model=m, spin_bound=P.get('spin_bound'), log_likelihood_ratio=P.get('log_likelihood_ratio')),
                  order='added to the strain before the high-pass, the gates and the window, as a real signal')
    return dict(inj=inj, inj_model=m, detail=detail, params_sha256=_sha256(pf), tag='inj' + m, kind='validation injection')
def prep_injection(start, event_t):
    if os.environ.get('EP_INJ_PARAMS'): return inj_settings(dict(start=start, event_t=event_t))
    if os.environ.get('EP_NT_MODE', '') == 'real' and os.environ.get('EP_NT_PARAMS', ''): return dict(nt_settings(dict(start=start, used=[])), kind='noise test (real window)')
    if os.environ.get('EP_NT_MODE', ''): raise SystemExit('ERROR (r20): prepare adds only the real-window noise-test signal (EP_NT_MODE=real); gauss and zero modes run on the on-source tag')
    return None
def cmd_prepare(rawdirs, work, event_t, dur, flo, tag):
    from scipy.signal import butter, sosfiltfilt
    from scipy.signal.windows import tukey
    FS = FS_I; event_t, dur, flo = float(event_t), int(dur), float(flo); start = int(round(event_t + 2 - dur)); od = os.path.join(work, tag); os.makedirs(od, exist_ok=True)
    assert not os.path.exists(os.path.join(od, 'segment.json')), 'already prepared: ' + od
    info = {'event_t': event_t, 'start': start, 'dur': dur, 'flo': flo, 'code': 'event_protocol',
            'rule': {'bands': BANDS, 'threshold': THR, 'gate_half_width_s': GH, 'gate_taper_s': GT, 'bin_s': 0.5},
            'dq_rule': {'drop_detector_if_any_second_fails': list(DROP_FLAGS), 'gate_second_if_it_fails': GATE_FLAG, 'spectrum_data_require': list(FLAGS)},
            'psd_rule': PSD_RULE_HELDOUT, 'detectors': {}, 'used': []}; gates, cat2 = {}, {}
    if files_for(rawdirs, 'K1'): print('K1: KAGRA files are present; KAGRA data are not used (Table II of the paper)', flush=True)
    PI = prep_injection(start, event_t); SIGP = None
    if PI:
        SIGP = injection_signal(PI['inj'], PI['inj_model'], [d for d in ('H1', 'L1', 'V1') if files_for(rawdirs, d)], start, dur, flo, float(os.environ.get('EP_FMAX', 1600.0)), *inj_table(PI['inj'], float(os.environ.get('EP_DMAX', 300.0))))
        info['injection'] = dict(kind=PI['kind'], model=PI['inj_model'], params_sha256=PI['params_sha256'], injection=PI['inj'], order='added to the strain before the high-pass, the gates and the window')
        print('INJECTION (%s, %s) added to the analysed segment before the gates are looked for' % (PI['kind'], PI['inj_model']), flush=True)
    seg_data = {}
    for det in ('H1', 'L1', 'V1'):
        fl = files_for(rawdirs, det)
        if not fl: continue
        x, dq, names = read_span(rawdirs, det, start - PAD, start + dur + PAD)
        if names is None: continue
        bit = {n: j for j, n in enumerate(names)}; sec = slice(PAD, PAD + dur); missing = [n for n in FLAGS if n not in bit]
        bits = {n: bool(np.all((dq[sec] >> bit[n]) & 1)) for n in FLAGS if n in bit}; nan = int(np.isnan(x).sum())
        c2 = [int(k) for k in np.where(((dq[sec] >> bit[GATE_FLAG]) & 1) == 0)[0]] if GATE_FLAG in bit else []
        ok = not missing and all(bits[n] for n in DROP_FLAGS) and nan == 0
        d_info = {'input': '4096-Hz files' if fl[0][3] == FS_I else '16384-Hz files decimated to 4096 Hz', 'dq_bits': bits, 'missing_flag_names': missing,
                  'nan_or_missing_samples_in_padded_segment': nan, 'cat2_failing_seconds_after_start': c2, 'dq_ok': ok}
        if not ok: d_info['dropped'] = 'G3: ' + ('flag name missing: %s' % missing if missing else 'DATA or CBC_CAT1 fails in the segment' if not all(bits[n] for n in DROP_FLAGS) else 'missing or NaN samples')
        if ok and SIGP: x = x.copy(); x[PAD*FS:(PAD + dur)*FS] += SIGP['td'][det]
        info['detectors'][det] = d_info; seg_data[det] = (x, c2) if ok else None
    okdets = [d for d in ('H1', 'L1', 'V1') if seg_data.get(d) is not None]; FMAXP = float(os.environ.get('EP_FMAX', 1600.0)); GF = {}
    def find_gates(det, f, P):
        x, c2 = seg_data[det]; y = sosfiltfilt(butter(8, 15.0, btype='highpass', fs=FS, output='sos'), x); n = len(y)
        X = np.fft.rfft(y*tukey(n, 2*8/(dur + 2*PAD))); fr = np.fft.rfftfreq(n, 1/FS); Xw = X/np.sqrt(np.interp(fr, f, P)); ratios = []; flagged = set()
        for lo, hi in BANDS:
            m = (fr >= lo) & (fr < hi); z = np.fft.irfft(np.where(m, Xw, 0), n)[PAD*FS:(PAD + dur)*FS]
            p = (z**2).reshape(-1, FS//2).mean(axis=1); r = p/np.median(p); ratios.append(round(float(r.max()), 1)); flagged |= set(np.where(r > THR)[0].tolist())
        GF[det] = (y, sorted(0.5*k + 0.25 for k in flagged), [k + 0.5 for k in c2], ratios); return GF[det][1] + GF[det][2]
    HO = psd_heldout(rawdirs, okdets, event_t, start, dur, FMAXP, od, gate_finder=find_gates) if okdets else None
    if HO: info['psd_selection'] = dict(method=HO['method'], worst_by_method=HO['worst'], event_averages_by_method=HO['event_averages'], bands=HO['bands'], left_out=HO['left_out'],
                                         rule='smallest largest |held-out mean whitened power - 1| over detectors and bands from 60 Hz up; at least %d averages' % HO_MINSEG)
    for det in sorted((HO or {}).get('left_out', {})): info['detectors'][det]['dropped'] = 'r20 spectrum rule: ' + HO['left_out'][det]
    for det in [d for d in okdets if d in (HO or {}).get('per_det', {})]:
        x, c2 = seg_data[det]; d_info = info['detectors'][det]; ok = True
        f, P, pinfo = HO['per_det'][det]['f'], HO['per_det'][det]['P'], HO['per_det'][det]['info']; d_info['psd'] = pinfo
        if ok:
            np.savetxt(os.path.join(od, f'{det}_offsource_psd.txt'), np.c_[f, P])
            y, gates[det], cat2[det], ratios = GF[det] if det in GF else (None, [], [], [])
            if y is None: find_gates(det, f, P); y, gates[det], cat2[det], ratios = GF[det]
            asd = np.sqrt(np.interp([30, 100, 300], f, P)); info['used'].append(det)
            d_info.update({'max_band_ratio': ratios, 'gates': gates[det], 'cat2_gates': cat2[det], 'asd_30_100_300': ['%.3e' % a for a in asd]})
            yg = y[PAD*FS:(PAD + dur)*FS].copy()
            for tc in gates[det] + cat2[det]: yg = gate(yg, FS, tc)
            ev = _ho_whiten([(start, yg)], start, 0, dur, f, P, pinfo['bands'], excl=VIRGO_NOTCHES.get(det, ())); cen, wid = pinfo['alarm_centre'], pinfo['alarm_width']; cu = pinfo.get('alarm_centre_ungated') or cen
            alarm = [list(pinfo['bands'][j]) for j in range(len(ev)) if abs(ev[j] - cen[j]) > wid[j]]
            resc = [list(pinfo['bands'][j]) for j in range(len(ev)) if abs(ev[j] - cen[j]) > wid[j] or wid[j] > 0.10]
            fac = [ev[j]*cu[j]/cen[j] for j in range(len(ev))]
            d_info.update({'event_whitened_power': [round(v, 4) for v in ev], 'whitening_alarm_bands': alarm, 'rescaled_spectrum_bands': resc, 'rescale_factors': [round(v, 4) for v in fac]})
        info['detectors'][det] = d_info; print(det, json.dumps({k: v for k, v in d_info.items() if k != 'psd'}), flush=True)
        if 'psd' in d_info: print(det, 'PSD', json.dumps({k: v for k, v in d_info['psd'].items() if k not in ('autogates', 'segment_starts', 'stretches')}), flush=True)
    json.dump(info, open(os.path.join(od, 'segment.json'), 'w'), indent=1); json.dump(gates, open(os.path.join(od, 'gates.json'), 'w'), indent=1)
    json.dump(cat2, open(os.path.join(od, 'cat2_gates.json'), 'w'), indent=1)
    print('used detectors', info['used'], 'segment', start, start + dur, flush=True)
def _sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 22), b''): h.update(b)
    return h.hexdigest()
def _canon(x): return json.dumps(x, sort_keys=True, separators=(',', ':'), allow_nan=False)
VIRGO_NOTCHES = {'V1': ((49.0, 51.0), (149.0, 151.0))}
def notch_record(): return {d: [list(b) for b in v] for d, v in sorted(VIRGO_NOTCHES.items())}
def notched_bins(f, det):
    m = np.zeros(len(f), bool)
    for lo, hi in VIRGO_NOTCHES.get(det, ()): m |= (f > lo) & (f < hi)
    return m
CAL_NODES, CAL_FMIN = 10, 25.0
CAL_CONV_DEFAULT = dict(H1='data', L1='data', V1='template')
CAL_MAX_MATRIX = 1 << 20
CAL_SCHEMA = 'event_protocol run identity 2'
CAL_TAG = '_calS10'
def cal_refuse(msg):
    print('REFUSED (r10 calibration): ' + msg, flush=True); raise SystemExit(2)
MAX_REL_WIDTH = 0.5
def envelope_problem(a):
    f = a[:, 0]; bad = np.where(~(np.diff(f) > 0))[0]
    if bad.size: return ('frequencies not strictly increasing', float(f[bad[0] + 1]), None)
    for ok, name in ((a[:, 3] < a[:, 1], '-1 sigma < median fails for the magnitude'), (a[:, 1] < a[:, 5], 'median < +1 sigma fails for the magnitude'),
                     (a[:, 4] < a[:, 2], '-1 sigma < median fails for the phase'), (a[:, 2] < a[:, 6], 'median < +1 sigma fails for the phase'),
                     (a[:, 3] > 0, 'magnitude values must be > 0 (they are ratios; a bias given as an offset from 1 is not an envelope)')):
        bad = np.where(~ok)[0]
        if bad.size: return (name, float(f[bad[0]]), None)
    lo, hi = rel_widths(a); w = np.maximum(lo, hi); i = int(np.argmax(w))
    if w[i] >= MAX_REL_WIDTH: return ('relative 1-sigma magnitude width %s the median >= %.1f' % ('below' if lo[i] >= hi[i] else 'above', MAX_REL_WIDTH), float(f[i]), float(w[i]))
    return None
def rel_widths(a):
    return (a[:, 1] - a[:, 3]) / a[:, 1], (a[:, 5] - a[:, 1]) / a[:, 1]
def describe_problem(p):
    rule, fq, val = p
    return '%s at %.1f Hz%s' % (rule, fq, '' if val is None else ' (width %.3f)' % val)
def load_envelope(path):
    try: return np.loadtxt(path, ndmin=2)
    except (ValueError, OSError) as e: return np.zeros((0, 0))
def envelope_form(a):
    m3, m5 = a[:, 3], a[:, 5]
    if np.all(np.abs(m3) < 0.5) and np.all(np.abs(m5) < 0.5): return 'offsets'
    if np.all(m5 > 0.5) and np.all(m3 > 0): return 'absolute'
    return None
def read_envelope_info(path):
    a = load_envelope(path)
    if a.ndim != 2 or a.shape[1] != 7 or a.shape[0] < 10:
        return 'not_envelope', None, 'not a 7-column envelope (shape %s)' % (a.shape,), dict(rule='not a 7-column envelope', frequency_hz=None, width=None)
    if not np.all(np.isfinite(a)):
        i = int(np.where(~np.all(np.isfinite(a), axis=1))[0][0]); fq = float(a[i, 0]) if np.isfinite(a[i, 0]) else None
        return 'bad', None, 'non-finite values in row %d%s' % (i, '' if fq is None else ' (%.1f Hz)' % fq), dict(rule='non-finite values', frequency_hz=fq, width=None)
    form = envelope_form(a)
    if form is None:
        m3, m5, f = a[:, 3], a[:, 5], a[:, 0]; no = np.where(~((np.abs(m3) < 0.5) & (np.abs(m5) < 0.5)))[0][0]; na = np.where(~((m5 > 0.5) & (m3 > 0)))[0][0]
        note = ('ambiguous form: not offsets at %.1f Hz (-1 sigma %.3f, +1 sigma %.3f: offsets need both below 0.5 in size) and not absolute at %.1f Hz (-1 sigma %.3f, '
                '+1 sigma %.3f: absolute needs +1 sigma > 0.5 and -1 sigma > 0)' % (f[no], m3[no], m5[no], f[na], m3[na], m5[na]))
        return 'bad', None, note, dict(rule='ambiguous form', frequency_hz=float(f[na]), width=None)
    if form == 'offsets': a = envelope_columns_from_offsets(a[:, 0], a[:, 1], a[:, 2], a[:, 5], a[:, 3], a[:, 6], a[:, 4])
    p = envelope_problem(a)
    if p is not None: return 'bad', None, describe_problem(p) + ' (%s form)' % form, dict(rule=p[0], frequency_hz=p[1], width=p[2])
    return 'ok', a, form, None
def read_envelope(path):
    st, a, note, info = read_envelope_info(path)
    return st, a, note
SITE_NAMES = {'H1': ('LHO', 'HANFORD'), 'L1': ('LLO', 'LIVINGSTON'), 'V1': ('VIRGO',), 'K1': ('KAGRA',)}
def detectors_named(path):
    out = set()
    for tok in re.split(r'[^A-Za-z0-9]+', path):
        if not tok: continue
        up = tok.upper()
        for d, names in SITE_NAMES.items():
            if up in names: out.add(d)
        if re.fullmatch(r'(?:H1|L1|V1|K1)+', tok): out.update(re.findall(r'H1|L1|V1|K1', tok))
    return out
def nearest_envelopes(dirpath, dets, trig, explicit=None):
    out = {}
    for d, p in (explicit or {}).items():
        named = detectors_named(os.path.basename(p))
        if named and d not in named: cal_refuse('explicit envelope for %s: its file name names %s: %s' % (d, sorted(named), p))
        if not os.path.isfile(p): cal_refuse('explicit envelope for %s does not exist: %s' % (d, p))
        out[d] = p
    for d in dets:
        if d in out: print('ENVELOPE %s: %s (given explicitly)' % (d, out[d]), flush=True); continue
        if d not in SITE_NAMES: cal_refuse('unknown detector %s' % d)
        if not dirpath: out[d] = None; print('ENVELOPE %s: no released envelope found for %s under (no envelope folder given) -> O4 fallback' % (d, d), flush=True); continue
        cand = []
        for root, dirs, files in os.walk(dirpath):
            dirs.sort()
            for f in sorted(files):
                p = os.path.join(root, f); rel = os.path.relpath(p, dirpath); named = detectors_named(rel)
                if d not in named: continue
                m = re.findall(r'(\d{9,10})', f)
                if not m: continue
                if len(named) > 1: cal_refuse('%s (below %s) names two detectors %s: give the files with EP_ENVELOPES=DET=FILE' % (rel, dirpath, sorted(named)))
                st, arr, note = read_envelope(p)
                if st == 'not_envelope': print('ENVELOPE %s: skipped %s (%s)' % (d, rel, note), flush=True); continue
                if st == 'bad': print('ENVELOPE %s: candidate %s is a 7-column file but not a usable envelope (%s)' % (d, rel, note), flush=True)
                g = min((abs(int(x) - trig), int(x)) for x in m); cand.append((g[0], g[1], p, st, note))
        if not cand: out[d] = None; print('ENVELOPE %s: no released envelope found for %s under %s -> O4 fallback (a file without a GPS number is given with EP_ENVELOPES=%s=FILE)' % (d, d, dirpath, d), flush=True); continue
        cand.sort(key=lambda c: (c[0], c[1], c[2])); best = cand[0]
        if len(cand) > 1 and cand[1][0] == best[0]: cal_refuse('envelope tie for %s: %s and %s are both %d s from the trigger' % (d, best[2], cand[1][2], best[0]))
        nbad = sum(c[3] == 'bad' for c in cand)
        out[d] = best[2]; print('ENVELOPE %s: %s (GPS %d, %d s from the trigger; the nearest of %d 7-column candidates%s)' % (d, best[2], best[1], best[0], len(cand), ', %d of them not usable' % nbad if nbad else ''), flush=True)
        if best[3] == 'bad': print('ENVELOPE %s: the nearest file is not a usable envelope (%s); no farther file replaces it, and %s gets the O4 fallback values' % (d, best[4], d), flush=True)
    return out
def check_prior(pri, det):
    bad = [k for k, v in pri.items() if hasattr(v, 'sigma') and not (v.sigma > 0)]
    if bad: cal_refuse('calibration prior of %s has node sigma <= 0: %s' % (det, bad[:6]))
    refl = [k for k, v in pri.items() if getattr(v, 'boundary', None) is not None]
    if refl: cal_refuse('calibration prior of %s has a boundary (%s): %s' % (det, sorted(set(str(pri[k].boundary) for k in refl)), refl[:6]))
O4_ENVELOPE = {
    'H1': dict(broad=(0.133, 0.174533), covered=(20.0, 2000.0), bands=[],
               quote='arXiv:2608.23477v1 Sec. II.E Table II: "Maximum strain calibration uncertainties at 68% credible level (CL) ... for O4b and O4c1" (LHO 13.3 % in O4c1); '
                     'arXiv:2411.14607v1 Sec. II.A: "For O4, the strain calibration uncertainty was measured to be 10% in magnitude and 10 deg in phase from 20 Hz to 2 kHz"'),
    'L1': dict(broad=(0.133, 0.174533), covered=(20.0, 2000.0), bands=[],
               quote='as H1 (the largest LIGO values over detectors and sub-runs; LLO maxima 4.1 %/5.1 deg O4a, 4.0 %/2.9 deg O4b, 1.9 %/1.2 deg O4c1)'),
    'V1': dict(broad=(0.03, 0.040), covered=(10.0, 2000.0), bands=[], timing_s=5e-6,
               quote='arXiv:2607.19273v1 abstract: "around 2-3% in amplitude and below 30 mrad in phase in the 10-2000 Hz frequency band, with the exception of larger '
                     'uncertainties around 50 Hz and 150 Hz"; Sec. 9: "typically at the level of 2.5% in modulus, below 40 mrad in phase"; Sec. 7.4: "The uncertainties in the '
                     'vicinity of 50 Hz (49-51 Hz) and 150 Hz (149-151 Hz) were increased ... reaching 20%/50 mrad and 4%/20 mrad respectively" and "In practice, the LVK parameter '
                     'estimation analyses completely remove these two frequency bands from their analysis" (r24: removed here too, VIRGO_NOTCHES); Sec. 7.4: "below 40 mrad in phase, then increasing at high frequency '
                     'due to the timing uncertainty", with "5 us in timing" (r13: 5 us added in quadrature to the phase at each spline node)'),
}
def envelope_columns_from_offsets(freq, mag_bias, phase_bias, mag_plus, mag_minus, phase_plus, phase_minus):
    f = np.asarray(freq, float); mb = np.asarray(mag_bias, float); pb = np.asarray(phase_bias, float)
    return np.c_[f, mb, pb, mb - np.abs(np.asarray(mag_minus, float)), pb - np.abs(np.asarray(phase_minus, float)), mb + np.abs(np.asarray(mag_plus, float)), pb + np.abs(np.asarray(phase_plus, float))]
def o4_bands(det, fmin, fmax, coverage=None):
    sp = O4_ENVELOPE[det]; c0, c1 = coverage or sp['covered']; om = []
    if fmin < c0: om.append((fmin, min(c0, fmax)))
    if fmax > c1: om.append((max(c1, fmin), fmax))
    return sp['broad'], [b for b in sp['bands'] if b[1] > fmin and b[0] < fmax], om
def o4_prior(d, cov, fmax):
    from bilby.gw.prior import CalibrationPriorDict
    br, bands, om = o4_bands(d, CAL_FMIN, fmax, cov.get(d)); P = CalibrationPriorDict.constant_uncertainty_spline(br[0], br[1], CAL_FMIN, fmax, CAL_NODES, d, boundary=None); check_prior(P, d)
    tm = float(O4_ENVELOPE[d].get('timing_s', 0.0))
    if tm > 0:
        from bilby.core.prior import Gaussian
        for i in range(CAL_NODES):
            fk, pk = 'recalib_%s_frequency_%d' % (d, i), 'recalib_%s_phase_%d' % (d, i)
            if fk not in P or pk not in P: raise SystemExit('ERROR (r13): calibration prior of %s lacks %s or %s' % (d, fk, pk))
            P[pk] = Gaussian(mu=P[pk].mu, sigma=math.sqrt(br[1]**2 + (2*math.pi*float(P[fk].peak)*tm)**2), name=pk, latex_label=P[pk].latex_label, boundary=None)
        check_prior(P, d)
    ex = [(f1, f2, math.sqrt(max(A*A - br[0]**2, 0.0)), math.sqrt(max(Pp*Pp - br[1]**2, 0.0))) for f1, f2, A, Pp in bands]; omd = [(f1, f2, br[0], br[1]) for f1, f2 in om]
    rec = dict(broadband=dict(amplitude=br[0], phase_rad=br[1]), narrow_bands=[dict(f1=f1, f2=f2, amplitude=A, phase_rad=Pp) for f1, f2, A, Pp in bands], coverage=list(cov.get(d) or O4_ENVELOPE[d]['covered']),
               omitted=[[f1, f2] for f1, f2 in om], quote=O4_ENVELOPE[d]['quote'], timing_s=(float(O4_ENVELOPE[d].get('timing_s', 0.0)) or None))
    line = 'broadband %.3f / %.4f rad; narrow bands %s; %s' % (br[0], br[1], ', '.join('%g-%g Hz %.3f / %.3f rad' % b for b in bands) or 'none',
            ('OMITTED BAND(S) WITHOUT A PUBLISHED BOUND: ' + ', '.join('%g-%g Hz' % b for b in om)) if om else 'no omitted band')
    if tm > 0: line += '; phase with %.1f us timing in quadrature (%.4f rad at %.0f Hz)' % (tm*1e6, math.sqrt(br[1]**2 + (2*math.pi*fmax*tm)**2), fmax)
    return P, ex, omd, rec, line
def released_prior(d, path, conv_d, cov, fmax):
    import tempfile
    from bilby.gw.prior import CalibrationPriorDict
    st, arr, note, info = read_envelope_info(path)
    if st == 'ok':
        offs = note == 'offsets'; fn = path
        if offs: fd, fn = tempfile.mkstemp(suffix='_%s_envelope.txt' % d); os.close(fd); np.savetxt(fn, arr)
        try: P = CalibrationPriorDict.from_envelope_file(fn, CAL_FMIN, fmax, CAL_NODES, d, correction_type=conv_d, boundary=None)
        finally:
            if offs: os.remove(fn)
        badn = [k for k, v in P.items() if hasattr(v, 'sigma') and not (v.sigma > 0)]
        if not badn:
            lo, hi = rel_widths(arr); w = np.maximum(lo, hi); i = int(np.argmax(w))
            rec = dict(file=path, sha256=_sha256(path), convention=conv_d, offsets_converted=offs, used=True, max_rel_width=float(w[i]), max_rel_width_hz=float(arr[i, 0]))
            return P, [], [], rec, 'ENVELOPE %s: %s used (%s form, convention %s; largest relative 1-sigma magnitude width %.3f at %.1f Hz)' % (d, path, note, conv_d, w[i], arr[i, 0])
        st, note, info = 'bad', 'node sigma <= 0 in the prior built from it: %s' % badn[:3], dict(rule='node sigma <= 0', frequency_hz=None, width=None)
    P, ex, omd, orec, line = o4_prior(d, cov, fmax)
    rec = dict(file=path, sha256=_sha256(path), used=False, reason=note, rule=info['rule'], frequency_hz=info['frequency_hz'], width=info['width'], fallback='O4'); rec.update(orec)
    return P, ex, omd, rec, 'ENVELOPE %s NOT USED: %s: %s -> %s gets the O4 fallback values (%s)' % (d, path, note, d, line)
def missing_prior(d, dirpath, cov, fmax):
    P, ex, omd, orec, line = o4_prior(d, cov, fmax); where = dirpath or '(no envelope folder given)'
    rec = dict(file=None, sha256=None, used=False, reason='no released envelope found for %s under %s' % (d, where), rule='no released envelope', frequency_hz=None, width=None, fallback='O4'); rec.update(orec)
    return P, ex, omd, rec, 'ENVELOPE %s NOT USED: no released envelope found for %s under %s -> O4 fallback values for %s (%s)' % (d, d, where, d, line)
def cal_classes():
    g = globals()
    if 'FastCubicSpline' in g: return g['FastCubicSpline'], g['BandedCubicSpline']
    from bilby.gw.detector.calibration import CubicSpline
    class FastCubicSpline(CubicSpline):
        def _matrix(self, f):
            c = getattr(self, '_spline_cache', None)
            if c is not None and c[0].shape == f.shape and np.array_equal(c[0], f): return c[1]
            l = (np.log10(f) - self.log_spline_points[0]) / self.delta_log_spline_points
            prev = np.clip(np.floor(l).astype(int), a_min=0, a_max=self.n_points - 2); b = l - prev; a = 1 - b; cc = (a**3 - a) / 6; d = (b**3 - b) / 6
            E = np.eye(self.n_points); C = self.nodes_to_spline_coefficients
            M = a[:, None] * E[prev] + b[:, None] * E[prev + 1] + cc[:, None] * (E[prev] @ C) + d[:, None] * (E[prev + 1] @ C)
            self._spline_cache = (np.array(f, copy=True), M); return M
        def _deltas(self, f, **params):
            if f.ndim != 1: raise ValueError('FastCubicSpline (r10): the frequency array must be one-dimensional, got shape %s' % (f.shape,))
            if f.size > CAL_MAX_MATRIX:
                l = (np.log10(f) - self.log_spline_points[0]) / self.delta_log_spline_points
                prev = np.clip(np.floor(l).astype(int), a_min=0, a_max=self.n_points - 2); b = l - prev; a = 1 - b; cc = (a**3 - a) / 6; d = (b**3 - b) / 6
                self.set_calibration_parameters(**params)
                return self._evaluate_spline('amplitude', a, b, cc, d, prev), self._evaluate_spline('phase', a, b, cc, d, prev)
            M = self._matrix(f); self.set_calibration_parameters(**params)
            A = np.array([self.params['amplitude_%d' % i] for i in range(self.n_points)]); P = np.array([self.params['phase_%d' % i] for i in range(self.n_points)])
            return M @ A, M @ P
        def get_calibration_factor(self, frequency_array, **params):
            f = np.asarray(frequency_array); da, dp = self._deltas(f, **params)
            return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)
    class BandedCubicSpline(FastCubicSpline):
        def __init__(self, prefix, minimum_frequency, maximum_frequency, n_points, bands):
            super().__init__(prefix=prefix, minimum_frequency=minimum_frequency, maximum_frequency=maximum_frequency, n_points=n_points)
            self.bands = [(float(f1), float(f2), ka, kp) for f1, f2, ka, kp in bands]
        def __repr__(self):
            return self.__class__.__name__ + "(prefix='%s', minimum_frequency=%s, maximum_frequency=%s, n_points=%s, bands=%s)" % (self.prefix, self.minimum_frequency,
                   self.maximum_frequency, self.n_points, self.bands)
        def get_calibration_factor(self, frequency_array, **params):
            f = np.asarray(frequency_array); da, dp = self._deltas(f, **params)
            for f1, f2, ka, kp in self.bands:
                m = (f >= f1) & (f <= f2)
                if ka: da = da + m * self.params[ka]
                if kp: dp = dp + m * self.params[kp]
            return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)
    for c in (FastCubicSpline, BandedCubicSpline): c.__module__ = __name__; c.__qualname__ = c.__name__; g[c.__name__] = c
    return FastCubicSpline, BandedCubicSpline
def cal_band_keys(d, f1, f2):
    return 'nb%gto%g_amplitude' % (f1, f2), 'nb%gto%g_phase' % (f1, f2)
def cal_resolve(used, trig, fmax):
    spec = os.environ.get('EP_CAL', ''); expl_s = os.environ.get('EP_ENVELOPES', ''); conv_s = os.environ.get('EP_CAL_CONVENTION', '')
    if not (spec == 'o4' or spec.startswith('envelope:')): cal_refuse('EP_CAL must be envelope:DIR (the released envelopes nearest the event, O4 fallback per detector '
                                                                      'without one) or o4 (the O4 fallback for every detector), got %r' % spec)
    if spec == 'o4' and expl_s: cal_refuse('EP_ENVELOPES is set but EP_CAL=o4')
    try: expl = dict(x.split('=', 1) for x in expl_s.split(',') if x.strip()); conv = dict(CAL_CONV_DEFAULT); conv.update(dict(x.split(':', 1) for x in conv_s.split(',') if x.strip()))
    except ValueError: cal_refuse('EP_ENVELOPES must be DET=FILE[,DET=FILE] and EP_CAL_CONVENTION DET:data|template[,...], got %r and %r' % (expl_s, conv_s))
    bad = [k for k in list(expl) + list(conv) if k not in SITE_NAMES]; badc = {k: v for k, v in conv.items() if v not in ('data', 'template')}
    if bad: cal_refuse('unknown detector(s) %s in EP_ENVELOPES / EP_CAL_CONVENTION' % bad)
    if badc: cal_refuse('unknown correction convention(s) %s in EP_CAL_CONVENTION (data or template)' % badc)
    dirpath = spec[len('envelope:'):] if spec != 'o4' else None
    if dirpath is not None and not dirpath and not expl: cal_refuse('EP_CAL=envelope: needs a folder or EP_ENVELOPES')
    if dirpath and not os.path.isdir(dirpath): cal_refuse('envelope folder %s does not exist' % dirpath)
    env = nearest_envelopes(dirpath or None, used, trig, explicit=expl or None) if dirpath is not None else {}
    per, rec_id, sha = {}, {}, {}
    for d in used:
        if dirpath is not None and env.get(d) is not None:
            if d not in conv: cal_refuse('no correction convention for %s (EP_CAL_CONVENTION)' % d)
            P, ex, om, rec, line = released_prior(d, env[d], conv[d], {}, fmax)
        else:
            if d not in O4_ENVELOPE: cal_refuse('%s has no usable released envelope and the plan has no O4 fallback values for it (H1, L1, V1 only)' % d)
            if dirpath is not None: P, ex, om, rec, line = missing_prior(d, dirpath, {}, fmax)
            else: P, ex, om, rec, line = o4_prior(d, {}, fmax); line = 'O4 ENVELOPE %s: %s' % (d, line); rec = dict(rec, used=False, reason='EP_CAL=o4', fallback='O4')
        print(line, flush=True)
        if om: cal_refuse('the O4 fallback of %s has no published bound for %s Hz (inside %g-%g Hz)' % (d, ', '.join('%g-%g' % (a, b) for a, b, _, _ in om), CAL_FMIN, fmax))
        bands, bp, bd = [], {}, []
        for f1, f2, sa, sp in ex:
            ka, kp = cal_band_keys(d, f1, f2); ka, kp = (ka if sa > 0 else None), (kp if sp > 0 else None)
            if not (ka or kp): continue
            bands.append((f1, f2, ka, kp)); bd.append(dict(f1=f1, f2=f2, amplitude_parameter=('recalib_%s_%s' % (d, ka) if ka else None), amplitude_sigma=(sa if ka else None),
                                                         phase_parameter=('recalib_%s_%s' % (d, kp) if kp else None), phase_sigma=(sp if kp else None)))
            if ka: bp['recalib_%s_%s' % (d, ka)] = sa
            if kp: bp['recalib_%s_%s' % (d, kp)] = sp
        nodes = {q: [[float(P['recalib_%s_%s_%d' % (d, q, i)].mu), float(P['recalib_%s_%s_%d' % (d, q, i)].sigma)] for i in range(CAL_NODES)] for q in ('amplitude', 'phase')}
        if rec.get('used'):
            src = dict(source='released envelope', file=os.path.basename(rec['file']), convention=rec['convention'], form=('offsets, converted' if rec['offsets_converted'] else 'absolute'),
                       largest_relative_width=rec['max_rel_width'], largest_relative_width_hz=rec['max_rel_width_hz'])
        else:
            src = dict(source='O4 fallback', reason=(rec['reason'] if rec.get('file') or rec['reason'] == 'EP_CAL=o4' else 'no released envelope found'),
                       released_file_not_used=(os.path.basename(rec['file']) if rec.get('file') else None), broadband=rec['broadband'], narrow_bands=rec['narrow_bands'], quote=rec['quote'])
        rec_id[d] = dict(src, nodes_mu_sigma=nodes, narrow_band_parameters=bd); sha[d] = rec.get('sha256')
        per[d] = dict(prior=P, bands=bands, band_priors=bp, statement=line)
    settings = dict(sampled=True, boundary='none', nodes=CAL_NODES, fmin=CAL_FMIN, fmax=float(fmax),
                    model='cubic spline per detector, nodes spaced evenly in ln f (bilby CubicSpline, LIGO-T1400682; factor (1 + dA)(2 + i dphi)/(2 - i dphi)) evaluated by an exact '
                          'precomputed linear map (FastCubicSpline, as an earlier program); O4-fallback narrow bands as extra sampled boxcar terms (BandedCubicSpline)',
                    prior=('released envelopes nearest the event (bilby CalibrationPriorDict.from_envelope_file; LIGO data, Virgo template convention), O4 fallback per detector '
                           'without a usable one' if dirpath is not None else 'O4 fallback for every detector (EP_CAL=o4)'), detectors=rec_id)
    return per, settings, sha
def cal_zero(priors):
    return {k: 0.0 for k, v in priors.items() if k.startswith('recalib_') and hasattr(v, 'sigma')}
def cal_reference_factor(ifo_name, model, f, params):
    from bilby.gw.detector.calibration import CubicSpline
    K = CubicSpline(prefix='recalib_%s_' % ifo_name, minimum_frequency=model.minimum_frequency, maximum_frequency=model.maximum_frequency,
                    n_points=model.n_points).get_calibration_factor(f, **params)
    bands = getattr(model, 'bands', [])
    if not bands: return K
    da = np.abs(K) - 1; dp = 2 * np.tan(np.angle(K) / 2)
    for f1, f2, ka, kp in bands:
        m = (f >= f1) & (f <= f2)
        if ka: da = da + m * params['recalib_%s_%s' % (ifo_name, ka)]
        if kp: dp = dp + m * params['recalib_%s_%s' % (ifo_name, kp)]
    return (1 + da) * (2 + 1j * dp) / (2 - 1j * dp)
def cal_startup_check(like, priors):
    rng = np.random.default_rng(20261210); fb = np.asarray(like.banded_frequency_points, float); worst = 0.0; z = cal_zero(priors); one = True; nb = {}
    keys = [k for k in z]
    for j in range(3):
        p = {k: float(priors[k].mu + priors[k].sigma * rng.standard_normal()) for k in keys}
        for ifo in like.interferometers:
            m = ifo.calibration_model; q = {k: v for k, v in p.items() if k.startswith('recalib_%s_' % ifo.name)}
            worst = max(worst, float(np.max(np.abs(m.get_calibration_factor(fb, **q) - cal_reference_factor(ifo.name, m, fb, q)))))
    for ifo in like.interferometers:
        m = ifo.calibration_model; q = {k: v for k, v in z.items() if k.startswith('recalib_%s_' % ifo.name)}; K0 = m.get_calibration_factor(fb, **q)
        one = one and bool(np.array_equal(K0, np.ones_like(K0)))
        for f1, f2, ka, kp in getattr(m, 'bands', []): nb['%s %g-%g Hz' % (ifo.name, f1, f2)] = int(np.sum((fb >= f1) & (fb <= f2)))
    print('CALIBRATION CHECK (r10): %s; %d free calibration parameters; factor against bilby CubicSpline at 3 prior draws on the %d multibanded points: max |difference| %.2e; '
          'all parameters 0 -> factor exactly 1: %s%s' % (', '.join('%s %s' % (i.name, i.calibration_model.__class__.__name__) for i in like.interferometers), len(keys), len(fb), worst, one,
          ('; multibanded points inside the narrow bands: %s' % nb) if nb else ''), flush=True)
    if not (worst < 1e-12 and one): raise SystemExit('CALIBRATION CHECK FAILED (r10): max |difference| %.3e, factor 1 at zero: %s' % (worst, one))
    return dict(max_abs_diff=worst, zero_is_one=one, narrow_band_points=nb)
def cal_test(like, priors, n=20, seed=1):
    import bilby
    from bilby.core.utils import random as brandom
    class _Ref(bilby.gw.detector.calibration.Recalibrate):
        def __init__(self, name, model): super().__init__(prefix='recalib_%s_' % name); self._n, self._m = name, model
        def get_calibration_factor(self, frequency_array, **params):
            return cal_reference_factor(self._n, self._m, np.asarray(frequency_array), {k: v for k, v in params.items() if k.startswith(self.prefix)})
    ifos = like.interferometers; models = {i.name: i.calibration_model for i in ifos}; z = cal_zero(priors); brandom.seed(seed); d0, d1 = [], []
    try:
        for _ in range(n):
            s = priors.sample(); like.parameters.update(s); a = float(like.log_likelihood_ratio())
            for i in ifos: i.calibration_model = _Ref(i.name, models[i.name])
            b = float(like.log_likelihood_ratio())
            for i in ifos: i.calibration_model = models[i.name]
            like.parameters.update(z); c0 = float(like.log_likelihood_ratio())
            for i in ifos: i.calibration_model = bilby.gw.detector.calibration.Recalibrate()
            c1 = float(like.log_likelihood_ratio())
            for i in ifos: i.calibration_model = models[i.name]
            d1.append(abs(a - b)); d0.append(abs(c0 - c1))
    finally:
        for i in ifos: i.calibration_model = models[i.name]
    ok = max(d0) == 0.0 and max(d1) < 1e-9; band = any(getattr(m, 'bands', None) for m in models.values())
    print('TEST CAL (r10): %d prior draws: max |ln L(every calibration parameter 0) - ln L(no calibration model)| = %.3e (exact equality required); max |ln L(run models) - '
          'ln L(bilby CubicSpline%s)| = %.3e (< 1e-9) -> %s' % (n, max(d0), ' plus the narrow-band terms' if band else '', max(d1), 'PASSED' if ok else 'FAILED'), flush=True)
    return dict(ok=ok, max_zero_vs_none=max(d0), max_vs_bilby=max(d1))
def resolve(rawdirs, work, tag, model, chi, table=None):
    od = os.path.join(work, tag); seg = json.load(open(os.path.join(od, 'segment.json')))
    tg = json.load(open(os.path.join(od, 'gates.json'))) if os.environ.get('EP_GATES', '1') == '1' else {}; tg = {k: v for k, v in tg.items() if v}
    cf = os.path.join(od, 'cat2_gates.json'); c2 = json.load(open(cf)) if os.path.exists(cf) else {}; c2 = {k: v for k, v in c2.items() if v}
    NT = nt_settings(seg)
    INJ = inj_settings(seg)
    CHG = os.environ.get('EP_CHANGE', '') or None
    if CHG is not None:
        if CHG not in CHANGES: raise SystemExit('ERROR (r20): EP_CHANGE=%r is not a known change; give one of %s' % (CHG, ', '.join(CHANGES)))
        if CHG in NS_ONLY_CHANGES and model != 'NS': raise SystemExit('ERROR (r20): EP_CHANGE=%s changes only the neutron-star waveform; a %s run is unchanged by it (its check entry is zero)' % (CHG, model))
        if NT or INJ: raise SystemExit('ERROR (r20): EP_CHANGE is for the deciding runs only, not with an artificial signal')
        if CHG == 'specscale' and not specscale_factors(seg): raise SystemExit('ERROR (r20): EP_CHANGE=specscale: segment.json of %s lists no band to rescale' % tag)
    if INJ and NT: raise SystemExit('ERROR (r20): a validation injection and a noise-test injection cannot be combined')
    prep = seg.get('injection')
    want = INJ or (NT if (NT and NT['mode'] == 'real') else None)
    if (prep or None) and not want: raise SystemExit('ERROR (r20): %s was prepared with an artificial signal (%s); its runs must add the same signal' % (tag, prep.get('kind')))
    if want and (not prep or prep.get('params_sha256') != want['params_sha256']):
        raise SystemExit('ERROR (r20): the signal of this run must also be added when %s is prepared (EP_INJ_PARAMS, or EP_NT_MODE=real with EP_NT_PARAMS, at prepare), so that its gates are found with the signal present' % tag)
    TRIG, DUR, FLO, START = seg['event_t'], seg['dur'], seg['flo'], seg['start']
    MC_LO, MC_HI = float(os.environ['EP_MC_LO']), float(os.environ['EP_MC_HI']); amax = float(chi); assert model in ('NS', 'BH') and 0 < amax < 1 and 0 < MC_LO < MC_HI
    DMAX = float(os.environ.get('EP_DMAX', 300.0)); assert DMIN < DMAX < np.inf, 'need 5 < EP_DMAX < inf'
    FMAX = float(os.environ.get('EP_FMAX', 1600.0)); assert FLO < FMAX <= 2048.0
    if CHG == 'endsig_fmax1024' and not FMAX > FMAX_CUT: raise SystemExit('ERROR (r20): EP_CHANGE=endsig_fmax1024 needs f_max above %g Hz, got %g Hz' % (FMAX_CUT, FMAX))
    ROLLOFF = float(os.environ.get('EP_ROLLOFF', 0.4)); assert 0 <= ROLLOFF < DUR/2, 'roll-off outside [0, DUR/2)'
    assert model == 'BH' or amax <= 0.7, 'NS spin bound above the declared NS spin prior bound 0.7'
    tsha = None
    if model == 'NS':
        assert table and os.path.basename(table) == TABLE_NUC, 'NS runs use only the nucleonic table %s, got %r' % (TABLE_NUC, table)
        tsha = _sha256(table); assert tsha == TABLE_NUC_SHA256, '%s differs from the expected table (sha256 %s)' % (table, tsha)
    NDL = int(np.ceil(round((DMAX - DMIN)/0.1, 6))) + 1; used = list(seg['used']); fl = {det: files_for(rawdirs, det) for det in used}
    CAL, cal_set, cal_sha = cal_resolve(used, TRIG, FMAX)
    strain = None if (NT and NT['mode'] in ('gauss', 'zero')) else {det: [[os.path.basename(f), _sha256(f)] for s, d, f, r in fl[det] if s < START + DUR + PAD and s + d > START - PAD] for det in used}
    settings = dict(code='event_protocol', model=model, spin_bound=amax, fmax=FMAX, flo=FLO, fs=4096.0, dur=DUR, start=START, trig=TRIG, mc_lo=MC_LO, mc_hi=MC_HI,
        q_min=0.125, q_max=1.0, dmin=DMIN, dmax=DMAX, z_table=dict(cosmology='Planck15', nodes=NDL, method='bilby luminosity_distance_to_redshift at the nodes, linear interpolation, error outside'),
        detectors=used, input_rate={det: fl[det][0][3] for det in used}, decimation=('scipy.signal.decimate q=4, IIR order-8 Chebyshev I, zero phase' if any(fl[det][0][3] != FS_I for det in used) else None),
        transient_gates=(tg or None), cat2_gates=(c2 or None), gate_half_width=GH, gate_taper=GT, gate_shape='inverse Tukey: zero within the half-width, cosine taper over the taper width',
        rolloff=ROLLOFF, highpass='Butterworth order 8, 15 Hz, sosfiltfilt', psd_rule=seg.get('psd_rule'), bilby_incorrect_psd_normalization=os.environ.get('BILBY_INCORRECT_PSD_NORMALIZATION', ''),
        likelihood='MBGravitationalWaveTransient, phase marginalised, reference_chirp_mass = mc_lo, distance sampled (UniformSourceFrame, Planck15), detector calibration sampled (cubic spline, %d nodes per detector)' % CAL_NODES, time_prior='trig +- 0.1 s',
        mass_prior='UniformInComponentsChirpMass, UniformInComponentsMassRatio', spin_prior='AlignedSpin, a uniform on [0, spin_bound]',
        waveform='TaylorF2; NS: Lambda_i from the table at source-frame masses, dQuadMon_i = kappa(Lambda_i) - 1 passed explicitly, Roche/contact 2 % tanh taper, eos_valid constraint; '
                 'BH: Lambda 0, dQuadMon 0, f_ISCO 2 % tanh taper', calibration=cal_set)
    inputs = dict(code_sha256=_sha256(os.path.abspath(__file__)), eos_indexed_sha256=(_sha256(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'eos_indexed.py')) if model == 'NS' else None),
        table_sha256=tsha, psd_sha256={det: _sha256(os.path.join(od, f'{det}_offsource_psd.txt')) for det in used}, strain_sha256=strain, calibration_envelope_sha256=cal_sha)
    if NT: settings['noise_test'] = NT['kind']; settings['noise_test_detail'] = NT['detail']; inputs['noise_test'] = dict(params_sha256=NT['params_sha256'])
    if INJ: settings['validation_injection'] = INJ['detail']; inputs['validation_injection'] = dict(params_sha256=INJ['params_sha256'])
    if CHG:
        settings['change'] = CHG; inputs['change_input_sha256'] = ({KAPPA_HT_FILE: KAPPA_HT_SHA256} if CHG == 'quadrupole' else {'segment.json': _sha256(os.path.join(od, 'segment.json'))} if CHG == 'specscale' else {})
    label = f'{tag}' + ('_nt' + NT['tag'] if NT else '') + ('_' + INJ['tag'] if INJ else '') + f'_epf{FMAX:g}' + CAL_TAG + f'_{model}_chi{amax}' + (('_' + os.path.basename(table).replace('lambda_table_', '').replace('.npz', '')) if model == 'NS' else '') + ('' if tg else '_nogates') + f'_dmax{DMAX:g}' + f'_mc{MC_LO:.5f}-{MC_HI:.5f}' + (f'_chg-{CHG}' if CHG else '')
    return dict(NT=NT, INJ=INJ, CHANGE=CHG, od=od, seg=seg, GATES=tg, CAT2=c2, TRIG=TRIG, DUR=DUR, FLO=FLO, START=START, MC_LO=MC_LO, MC_HI=MC_HI, amax=amax, DMAX=DMAX, FMAX=FMAX, ROLLOFF=ROLLOFF, NDL=NDL,
                settings=settings, inputs=inputs, label=label, model=model, table=table, CAL=CAL)
def identity(R, nlive, npool, seed):
    import scipy, h5py, astropy, bilby, dynesty, lal, lalsimulation as ls
    st = dict(R['settings'], sampler='dynesty', sample='acceptance-walk', naccept=60, maxmcmc=MAXMCMC, walks=WALKS_START, nlive=int(nlive), npool=int(npool), notch_list=notch_record(),
              check_point_delta_t=900, check_point_plot=False, seed=int(seed))
    ver = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__, h5py=h5py.__version__, astropy=astropy.__version__, bilby=bilby.__version__,
               dynesty=dynesty.__version__, lal=lal.__version__, lalsimulation=ls.__version__)
    ident = dict(schema=CAL_SCHEMA, settings=st, inputs=R['inputs'], versions=ver)
    return ident, hashlib.sha256(_canon(ident).encode()).hexdigest()[:12], repeat_key_of(ident)
def repeat_key_of(ident): return hashlib.sha256(_canon(dict(ident, settings=dict(ident['settings'], seed=None, npool=None))).encode()).hexdigest()[:12]
def _diff(a, b, p=''):
    if isinstance(a, dict) and isinstance(b, dict): return [x for k in sorted(set(a) | set(b)) for x in _diff(a.get(k, '<missing>'), b.get(k, '<missing>'), p + '/' + str(k))]
    return [] if a == b else [p or '/']
def config_check(outdir, label, cfg_path, cfg_text, write):
    if os.path.exists(cfg_path):
        old = open(cfg_path).read()
        if old != cfg_text:
            try: why = 'differs at ' + ', '.join(_diff(json.loads(old), json.loads(cfg_text))[:12])
            except ValueError as e: why = 'unreadable (%s)' % e
            raise SystemExit('ERROR: %s exists and %s; refusing to run or resume this label: start a separately named run' % (cfg_path, why))
        print('CONFIG %s exists and matches this configuration exactly' % cfg_path, flush=True); return
    old = [x for x in ('_resume.pickle', '_dynesty.pickle', '_result.json', '_checkpoint_resume.pickle') if os.path.exists(os.path.join(outdir, label + x))]
    if old: raise SystemExit('ERROR: %s holds %s of this label but no %s: the configuration cannot be checked; refusing to resume' % (outdir, old, os.path.basename(cfg_path)))
    if not write: print('CONFIG %s not present (written just before sampling)' % cfg_path, flush=True); return
    os.makedirs(outdir, exist_ok=True)
    try:
        with open(cfg_path, 'x') as fh: fh.write(cfg_text)
    except FileExistsError: return config_check(outdir, label, cfg_path, cfg_text, False)
    print('CONFIG written %s' % cfg_path, flush=True)
CHANGES = ('quadrupole', 'endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn', 'endsig_fmax1024', 'specscale')
NS_ONLY_CHANGES = ('quadrupole', 'endsig_cut0.8', 'endsig_cut1.2', 'endsig_taper0.10', 'endsig_tidal6pn')
NOISE_CHANGES = ('specscale', 'endsig_fmax1024')
FMAX_CUT = 1024.0
KAPPA_HT_FILE, KAPPA_HT_SHA256 = 'kappa_ht_ratio.json', 'e13e955374d895d0f90a00683de75b19d2e623efc0c8eca85d45f15244bc6331'
def kappa_ht_ratio():
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), KAPPA_HT_FILE)
    if _sha256(p) != KAPPA_HT_SHA256: raise SystemExit('ERROR (r20): %s does not have the pinned sha256 %s' % (p, KAPPA_HT_SHA256))
    K = json.load(open(p)); cv = K['curve']; xl = np.log(np.asarray(cv['lambda_'], float)); rr = np.asarray(cv['ratio'], float)
    return lambda L: float(np.interp(np.log(L), xl, rr, left=rr[0], right=rr[-1])) if L > 0 else 1.0
def _wave_sources(model, TAB, DMAX, NDL, change=None):
    import bilby, lal, lalsimulation as ls
    Rtab = TAB.R if TAB is not None else None
    _DL = np.linspace(DMIN, DMAX, NDL); _Z = bilby.gw.conversion.luminosity_distance_to_redshift(_DL)
    def z_of_dl(d):
        if not (_DL[0] <= d <= _DL[-1]): raise ValueError('z_of_dl: d_L = %r Mpc is outside the z(d_L) table [%r, %r] Mpc' % (d, _DL[0], _DL[-1]))
        return float(np.interp(d, _DL, _Z))
    def f_isco(m_total_det): return 1.0/(6**1.5*np.pi*m_total_det*lal.MTSUN_SI)
    def ns_lambdas(eos_index, mass_1, mass_2, luminosity_distance):
        z = z_of_dl(luminosity_distance); s1, s2 = mass_1/(1 + z), mass_2/(1 + z); return z, s1, s2, TAB.lam(eos_index, s1), TAB.lam(eos_index, s2)
    def kappa(L): return 1.0 if L <= 0 else float(ls.SimUniversalRelationQuadMonVSlambda2Tidal(L))
    def f_contact_or_rl(m1, m2, R1, R2):
        q = m2/m1; rl = 0.49*q**(2/3)/(0.6*q**(2/3) + np.log(1 + q**(1/3))); a = max(R2/rl, R1 + R2)
        return 1/np.pi*np.sqrt(6.674e-11*(m1 + m2)*1.98847e30/(a*1e3)**3)
    KR = kappa_ht_ratio() if change == 'quadrupole' else None; CUTF = {'endsig_cut0.8': 0.8, 'endsig_cut1.2': 1.2}.get(change, 1.0); TW = 0.10 if change == 'endsig_taper0.10' else 0.02
    GUARD = [0]
    def src_pbh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
        return src(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw)
    def src(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw):
        kw = dict(kw); fq = np.asarray(kw.get('frequencies', frequency_array)); fc = None; l1 = l2 = 0.0
        if model == 'NS':
            z, s1, s2, l1, l2 = ns_lambdas(eos_index, mass_1, mass_2, luminosity_distance)
            if not (np.isfinite(l1) and np.isfinite(l2)):
                GUARD[0] += 1
                if GUARD[0] <= 3: print('WARNING guard: NS waveform asked outside the EOS row range (count %d)' % GUARD[0], flush=True)
                return {k: np.zeros(len(fq), complex) for k in ('plus', 'cross')}
            r = TAB.rows[int(np.clip(np.floor(eos_index), 0, TAB.n() - 1))]; R1 = float(np.interp(s1, TAB.M, Rtab[r])); R2 = float(np.interp(s2, TAB.M, Rtab[r]))
            hi, lo = (s1, s2) if s1 >= s2 else (s2, s1); Rh, Rl = (R1, R2) if s1 >= s2 else (R2, R1); fc = CUTF*f_contact_or_rl(hi, lo, Rh, Rl)/(1 + z)
        else: fc = f_isco(mass_1 + mass_2)
        k1, k2 = kappa(l1), kappa(l2)
        if model == 'NS' and KR is not None: k1, k2 = k1*KR(l1), k2*KR(l2)
        if model == 'NS' and KAPPA_SCALE is not None: k1, k2 = k1*KAPPA_SCALE(l1), k2*KAPPA_SCALE(l2)
        kw['dQuadMon1'] = k1 - 1.0; kw['dQuadMon2'] = k2 - 1.0
        if model == 'NS' and change == 'endsig_tidal6pn': kw['pn_tidal_order'] = 12
        h = bilby.gw.source.binary_neutron_star_frequency_sequence(frequency_array, mass_1=mass_1, mass_2=mass_2, luminosity_distance=luminosity_distance, a_1=a_1, tilt_1=tilt_1,
                phi_12=phi_12, a_2=a_2, tilt_2=tilt_2, phi_jl=phi_jl, lambda_1=l1, lambda_2=l2, theta_jn=theta_jn, phase=phase, **kw)
        if fc is not None:
            W = 0.5*(1 - np.tanh((fq - fc)/((TW if model == 'NS' else 0.02)*fc)))
            for k in h: h[k] = h[k]*W
        return h
    return dict(src=src, src_pbh=src_pbh, ns_lambdas=ns_lambdas, z_of_dl=z_of_dl, f_isco=f_isco, kappa=kappa, DL=_DL, GUARD=GUARD)
def specscale_factors(seg):
    fac = {}
    for det, x in seg['detectors'].items():
        rb = x.get('rescaled_spectrum_bands') or []
        if rb: bands = [tuple(b) for b in x['psd']['bands']]; fac[det] = [(lo, hi, float(x['rescale_factors'][bands.index(tuple(b))])) for b in rb for lo, hi in [b]]
    return fac
def _check_inj_physical(inj, inj_model, TAB, WS):
    req = ('chirp_mass', 'mass_ratio', 'chi_1', 'chi_2', 'luminosity_distance', 'theta_jn', 'psi', 'ra', 'dec', 'geocent_time', 'phase') + (('eos_index',) if inj_model == 'NS' else ())
    for k in req:
        if k not in inj: refuse('invalid injection: missing parameter %s' % k)
        try: val = float(inj[k])
        except (TypeError, ValueError): refuse('invalid injection parameter %s=%r' % (k, inj.get(k)))
        if not math.isfinite(val): refuse('invalid injection parameter %s=%r' % (k, inj.get(k)))
    mc, q, dl = float(inj['chirp_mass']), float(inj['mass_ratio']), float(inj['luminosity_distance'])
    if not (mc > 0.0 and 0.125 <= q <= 1.0 and dl >= DMIN and abs(float(inj['chi_1'])) < 1.0 and abs(float(inj['chi_2'])) < 1.0):
        refuse('invalid injection physical parameters (chirp_mass=%r, mass_ratio=%r, luminosity_distance=%r, chi_1=%r, chi_2=%r)' % (mc, q, dl, inj['chi_1'], inj['chi_2']))
    if not (-math.pi/2 <= float(inj['dec']) <= math.pi/2 and 0.0 <= float(inj['theta_jn']) <= math.pi):
        refuse('invalid injection angles (dec=%r, theta_jn=%r)' % (inj['dec'], inj['theta_jn']))
    if inj_model == 'NS':
        e = float(inj['eos_index'])
        if not (0.0 <= e <= TAB.n()): refuse('invalid NS injection eos_index=%r outside [0, %d]' % (e, TAB.n()))
        m1 = mc*(1.0 + q)**0.2/q**0.6; m2 = q*m1
        z, s1, s2, l1, l2 = WS['ns_lambdas'](e, m1, m2, dl)
        if not (math.isfinite(l1) and math.isfinite(l2)):
            refuse('invalid NS injection outside the EOS mass domain (eos_index=%r, source masses %.4f, %.4f Msun, d_L=%g Mpc)' % (e, s1, s2, dl))
def injection_signal(inj, inj_model, dets, START, DUR, FLO, FMAX, DMAX, NDL):
    import bilby
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import eos_indexed as EI
    TAB = None
    if inj_model == 'NS':
        tp = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tables', TABLE_NUC)
        if not os.path.exists(tp) or _sha256(tp) != TABLE_NUC_SHA256: raise SystemExit('ERROR: the NS injection needs the nucleonic table beside the code: %s' % tp)
        TAB = EI.EOSTable(tp)
    WS = _wave_sources(inj_model, TAB, DMAX, NDL)
    _check_inj_physical(inj, inj_model, TAB, WS)
    def band(h, frequency_array, m):
        out = {}
        for k in h: out[k] = np.zeros(len(frequency_array), complex); out[k][m] = h[k]
        return out
    def band_src_bh(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **kw):
        m = (frequency_array >= FLO) & (frequency_array <= FMAX); fb = frequency_array[m]
        return band(WS['src_pbh'](fb, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, **dict(kw, frequencies=fb)), frequency_array, m)
    def band_src_ns(frequency_array, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=None, **kw):
        m = (frequency_array >= FLO) & (frequency_array <= FMAX); fb = frequency_array[m]
        return band(WS['src'](fb, mass_1, mass_2, luminosity_distance, a_1, tilt_1, phi_12, a_2, tilt_2, phi_jl, theta_jn, phase, eos_index=eos_index, **dict(kw, frequencies=fb)), frequency_array, m)
    wg = bilby.gw.waveform_generator.WaveformGenerator(duration=DUR, sampling_frequency=FS_I, start_time=START, frequency_domain_source_model=(band_src_ns if inj_model == 'NS' else band_src_bh),
            parameter_conversion=lambda p: bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(p)), waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
    pols = wg.frequency_domain_strain(dict(inj)); td, fd = {}, {}
    if WS['GUARD'][0] > 0: refuse('invalid NS injection triggered the EOS mass-domain guard')
    if not all(np.all(np.isfinite(pols[k])) for k in ('plus', 'cross')): refuse('invalid injection: non-finite waveform polarisations')
    if max(float(np.max(np.abs(pols[k]))) for k in ('plus', 'cross')) <= 0.0: refuse('invalid injection: zero waveform polarisations')
    for det in dets:
        e = bilby.gw.detector.get_empty_interferometer(det); e.set_strain_data_from_zero_noise(sampling_frequency=FS_I, duration=DUR, start_time=START)
        e.minimum_frequency = FLO; e.maximum_frequency = FMAX
        fd[det] = e.get_detector_response(pols, dict(inj)); td[det] = bilby.core.utils.infft(fd[det], FS_I)
    if not all(np.all(np.isfinite(fd[d])) and np.all(np.isfinite(td[d])) for d in dets): refuse('invalid injection: non-finite detector response')
    if dets and max(float(np.max(np.abs(fd[d]))) for d in dets) <= 0.0: refuse('invalid injection: zero detector response across %s' % dets)
    return dict(td=td, fd=fd, pols=pols, wg=wg, model=inj_model, sources=WS)
def build(rawdirs, work, tag, model, chi, table=None, R=None):
    import bilby, lal, lalsimulation as ls
    from scipy.signal import butter, sosfiltfilt
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import eos_indexed as EI
    if R is None: R = resolve(rawdirs, work, tag, model, chi, table)
    od, seg, GATES, CAT2 = R['od'], R['seg'], R['GATES'], R['CAT2']; TRIG, DUR, FLO, START = R['TRIG'], R['DUR'], R['FLO'], R['START']; FS = 4096.0
    MC_LO, MC_HI, amax, DMAX, FMAX, ROLLOFF = R['MC_LO'], R['MC_HI'], R['amax'], R['DMAX'], R['FMAX'], R['ROLLOFF']
    TAB = EI.EOSTable(table) if model == 'NS' else None; CHG = R.get('CHANGE')
    WS = _wave_sources(model, TAB, DMAX, R['NDL'], CHG)
    z_of_dl, ns_lambdas, f_isco, kappa, src, src_pbh, GUARD, _DL = (WS[k] for k in ('z_of_dl', 'ns_lambdas', 'f_isco', 'kappa', 'src', 'src_pbh', 'GUARD', 'DL'))
    INJ = R.get('NT') or R.get('INJ')
    SIG = injection_signal(INJ['inj'], INJ['inj_model'], seg['used'], START, DUR, FLO, FMAX, *inj_table(INJ['inj'], DMAX)) if INJ else None
    FAC = specscale_factors(seg) if CHG == 'specscale' else None
    ifos = bilby.gw.detector.InterferometerList([]); PARTS = {}
    for det in seg['used']:
        synth = bool(R.get('NT') and R['NT']['mode'] in ('gauss', 'zero'))
        if synth: raw = nt_noise(det, od, START, DUR, R['NT']); dt = 1/FS_I
        else: raw, dq, names = read_span(rawdirs, det, START - 64, START + DUR + 64); dt = 1/FS_I; assert not np.isnan(raw).any()
        def proc(x, quiet=True):
            if not synth:
                sos = butter(8, 15.0, btype='highpass', fs=1/dt, output='sos'); x = sosfiltfilt(sos, x); x = x[64*FS_I:(64 + DUR)*FS_I]
            for tc in CAT2.get(det, []): x = gate(x, round(1/dt), tc)
            if det in CAT2 and not quiet: print('%s CBC_CAT2 gates at t - START = %s s: %d samples zeroed' % (det, CAT2[det], int(np.sum(x == 0))), flush=True)
            for tc in GATES.get(det, []): x = gate(x, round(1/dt), tc)
            if det in GATES and not quiet: print('%s gated at t - START = %s s (half-width %.2f s, taper %.2f s): %d samples zeroed' % (det, GATES[det], GH, GT, int(np.sum(x == 0))), flush=True)
            return x
        sg = None
        if SIG:
            sg = np.zeros(len(raw)); o0 = 0 if synth else 64*FS_I; sg[o0:o0 + DUR*FS_I] = SIG['td'][det]
        xx = proc(raw + sg if SIG else raw, quiet=False)
        if SIG: PARTS[det] = (proc(raw), proc(sg))
        ifo = bilby.gw.detector.get_empty_interferometer(det); ifo.strain_data.roll_off = ROLLOFF
        ifo.strain_data.set_from_time_domain_strain(xx, sampling_frequency=round(1/dt), duration=DUR, start_time=START)
        P = np.loadtxt(os.path.join(od, f'{det}_offsource_psd.txt'))
        if FAC and det in FAC:
            c = np.ones(len(P))
            for lo, hi, v in FAC[det]: c[(P[:, 0] >= lo) & (P[:, 0] < hi)] = v
            P = np.c_[P[:, 0], P[:, 1]*c]
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
        ifo.minimum_frequency = FLO; ifo.maximum_frequency = (FMAX_CUT if CHG == 'endsig_fmax1024' else FMAX)
        ifo.strain_data.notch_list = [tuple(b) for b in VIRGO_NOTCHES.get(det, ())]; ifos.append(ifo)
    priors = bilby.gw.prior.BBHPriorDict(aligned_spin=True)
    for k in ('mass_1', 'mass_2', 'chi_1', 'chi_2', 'geocent_time'): priors.pop(k, None)
    priors['chirp_mass'] = bilby.gw.prior.UniformInComponentsChirpMass(minimum=MC_LO, maximum=MC_HI, name='chirp_mass')
    priors['mass_ratio'] = bilby.gw.prior.UniformInComponentsMassRatio(minimum=0.125, maximum=1.0, name='mass_ratio')
    for k in ('chi_1', 'chi_2'): priors[k] = bilby.gw.prior.AlignedSpin(a_prior=bilby.core.prior.Uniform(0, amax), name=k)
    priors['luminosity_distance'] = bilby.gw.prior.UniformSourceFrame(minimum=DMIN, maximum=DMAX, name='luminosity_distance', unit='Mpc')
    priors['geocent_time'] = bilby.core.prior.Uniform(TRIG - 0.1, TRIG + 0.1, name='geocent_time')
    if model == 'NS': priors['eos_index'] = bilby.core.prior.Uniform(0, TAB.n(), name='eos_index')
    def ns_constraint_conversion(sample):
        out = bilby.gw.prior.BBHPriorDict.default_conversion_function(priors, sample)
        if 'eos_index' in out:
            arr = [np.atleast_1d(out[k]) for k in ('eos_index', 'mass_1', 'mass_2', 'luminosity_distance')]
            v = np.array([float(all(np.isfinite(ns_lambdas(e, a, b, dl)[3:]))) for e, a, b, dl in zip(*np.broadcast_arrays(*arr))])
            out['eos_valid'] = v if np.ndim(out['eos_index']) else float(v[0])
        return out
    if model == 'NS':
        priors.conversion_function = ns_constraint_conversion; priors['eos_valid'] = bilby.core.prior.Constraint(minimum=0.5, maximum=1.5, name='eos_valid')
    wfg = bilby.gw.waveform_generator.WaveformGenerator(duration=DUR, sampling_frequency=FS, start_time=START, frequency_domain_source_model=(src if model == 'NS' else src_pbh),
            parameter_conversion=lambda p: bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(p)), waveform_arguments=dict(waveform_approximant='TaylorF2', reference_frequency=FLO))
    NTR = None
    if INJ:
        def fdom(x, ref):
            e = bilby.gw.detector.get_empty_interferometer(ref.name); e.strain_data.roll_off = ROLLOFF; e.strain_data.set_from_time_domain_strain(x, sampling_frequency=FS_I, duration=DUR, start_time=START)
            e.minimum_frequency = ref.minimum_frequency; e.maximum_frequency = ref.maximum_frequency; e.strain_data.notch_list = [(float(n.minimum_frequency), float(n.maximum_frequency)) for n in ref.strain_data.notch_list]; return e.frequency_domain_strain
        noise = {i.name: fdom(PARTS[i.name][0], i) for i in ifos}; sigg = {i.name: fdom(PARTS[i.name][1], i) for i in ifos}
        sumerr = max(float(np.max(np.abs(i.frequency_domain_strain - noise[i.name] - sigg[i.name])))/max(float(np.max(np.abs(i.frequency_domain_strain))), 1e-300) for i in ifos)
        if not sumerr < 1e-9: raise SystemExit('ERROR (r20): the injected data are not the noise plus the signal through the same chain (relative difference %.2e)' % sumerr)
        inj = dict(INJ['inj']); conv = bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters(dict(inj))[0]; fa = SIG['wg'].frequency_array; band = (fa >= FLO) & (fa <= FMAX); fb = fa[band]
        a = {k: conv[k] for k in ('mass_1', 'mass_2', 'luminosity_distance', 'a_1', 'tilt_1', 'phi_12', 'a_2', 'tilt_2', 'phi_jl', 'theta_jn', 'phase')}; wa = dict(frequencies=fb, waveform_approximant='TaylorF2', reference_frequency=FLO)
        same = 'not applicable (another recovery model)'; srd = None
        def _wf_norm(h):
            if not all(np.all(np.isfinite(h[k])) for k in ('plus', 'cross')): return float('nan')
            return max(float(np.max(np.abs(h[k]))) for k in ('plus', 'cross'))
        def _rel(h1, h2):
            n1, n2 = _wf_norm(h1), _wf_norm(h2)
            if not (math.isfinite(n1) and math.isfinite(n2) and n1 > 0.0 and n2 > 0.0):
                refuse('source comparison cannot be established on non-finite or zero waveforms (norms %r, %r)' % (n1, n2))
            return max(float(np.max(np.abs(h1[k] - h2[k])))/max(float(np.max(np.abs(h2[k]))), 1e-300) for k in ('plus', 'cross'))
        if INJ['inj_model'] == model == 'BH': hb = SIG['sources']['src_pbh'](fb, **a, **wa); hr = src_pbh(fb, **a, **wa); srd = _rel(hb, hr)
        elif INJ['inj_model'] == model == 'NS':
            g_inj0 = SIG['sources']['GUARD'][0]
            hb = SIG['sources']['src'](fb, **a, eos_index=inj['eos_index'], **wa)
            if SIG['sources']['GUARD'][0] != g_inj0: refuse('invalid NS injection triggered the EOS mass-domain guard in source comparison')
            need_ext = float(inj['luminosity_distance']) > DMAX
            if CHG is None and not need_ext: ws_rec = WS
            else:
                dm_r, ndl_r = inj_table(inj, DMAX) if need_ext else (DMAX, R['NDL'])
                ws_rec = _wave_sources(model, TAB, dm_r, ndl_r)
            g_rec0 = ws_rec['GUARD'][0]
            hr = ws_rec['src'](fb, **a, eos_index=inj['eos_index'], **wa)
            if ws_rec['GUARD'][0] != g_rec0: refuse('invalid NS injection triggered the recovery EOS mass-domain guard in source comparison')
            srd = _rel(hb, hr)
        if srd is not None: same = bool(srd <= 1e-9)
        if same is False: raise SystemExit('ERROR: the injection source differs from the recovery source at the injection point (largest relative difference %.2e)' % srd)
        NTR = dict(inj=inj, band=band, noise=noise, signal=SIG['fd'], signal_gated=sigg, same=same, source_relative_difference=srd, sum_relative_difference=sumerr, model=INJ['inj_model'])
    Fast, Banded = cal_classes(); CAL = R['CAL']
    for ifo in ifos:
        c = CAL[ifo.name]; kw = dict(prefix='recalib_%s_' % ifo.name, minimum_frequency=CAL_FMIN, maximum_frequency=FMAX, n_points=CAL_NODES)
        ifo.calibration_model = Banded(bands=c['bands'], **kw) if c['bands'] else Fast(**kw)
        priors.update(c['prior'])
        for k, s in c['band_priors'].items(): priors[k] = bilby.core.prior.Gaussian(mu=0.0, sigma=s, name=k, boundary=None)
    priors._resolve_conditions()
    rb = [k for k, v in priors.items() if k.startswith('recalib_') and getattr(v, 'boundary', None) is not None]
    if rb: raise SystemExit('ERROR (r14): calibration priors with a boundary: %s' % rb[:6])
    like = bilby.gw.likelihood.MBGravitationalWaveTransient(interferometers=ifos, waveform_generator=wfg, reference_chirp_mass=MC_LO, priors=priors, phase_marginalization=True)
    if not all(abs(i.strain_data.roll_off - ROLLOFF) < 1e-12 and abs(i.strain_data.alpha - 2*ROLLOFF/DUR) < 1e-15 for i in ifos): raise SystemExit('ERROR: roll-off not applied')
    print('ROLL-OFF: ' + ', '.join('%s %.3f s (Tukey alpha %.4e)' % (i.name, i.strain_data.roll_off, i.strain_data.alpha) for i in ifos), flush=True)
    R['CAL_ZERO'] = cal_zero(priors); R['CAL_CHECK'] = cal_startup_check(like, priors)
    R['z_of_dl'], R['DL'], R['guard'] = z_of_dl, _DL, GUARD
    if NTR and R.get('NT'): R['NT_CHECK'] = nt_checks(R, like, NTR, model)
    if NTR and R.get('INJ'):
        sn2 = {i.name: float(i.optimal_snr_squared(NTR['signal'][i.name]).real) for i in ifos}
        if not all(math.isfinite(v) and v >= 0.0 for v in sn2.values()): refuse('invalid validation injection: non-finite or negative optimal SNR^2 (%s)' % sn2)
        net_sn2 = sum(sn2.values())
        if not (math.isfinite(net_sn2) and net_sn2 > 0.0): refuse('invalid validation injection: zero network optimal SNR (%s)' % sn2)
        sn = {k: math.sqrt(v) for k, v in sn2.items()}; R['INJ_CHECK'] = dict(snr=sn, same=NTR['same'], sum_relative_difference=NTR['sum_relative_difference'])
        print('VALIDATION INJECTION (%s, added before the gates): optimal SNR %s, network %.4f | source equal to the recovery source: %s | data = noise + signal through the same chain: %.1e'
              % (NTR['model'], ' '.join('%s %.4f' % kv for kv in sn.items()), math.sqrt(net_sn2), NTR['same'], NTR['sum_relative_difference']), flush=True)
    return like, priors, R['label'], R

import glob as _wa_glob, time as _wa_time
REC = np.dtype([('t', '<f8'), ('walks', '<i4'), ('accept', '<i4')])
_ORIG = None; _OUTDIR = None
def _sample_logged(args):
    ret = _ORIG(args)
    ti = ret.tuning_info; a = int(ti['accept']); w = int(ti['accept'] + ti['reject'])
    if a < 0 or w < a: raise RuntimeError('walk recorder: invalid sampler walk counts (accepted %d, walk length %d); no record accepted' % (a, w))
    rec = np.array([(_wa_time.time(), w, a)], dtype=REC).tobytes()
    with open(os.path.join(_OUTDIR, 'walk_attempts_%d.bin' % os.getpid()), 'ab') as fh:
        if fh.write(rec) != len(rec): raise RuntimeError('walk recorder: incomplete attempt record written')
    # evaluation_history (every likelihood call of the walk, about 1.9 KB per call) is not used here: dynesty 3.1.0 drops it in sampler._new_point (save_evaluation_history is false), but a walk that waits in the queue
    # is written with it at every checkpoint. The walk returns without it; the walk record above and every other field are as they were.
    return ret._replace(evaluation_history=[])
def install(outdir):
    global _ORIG, _OUTDIR
    import bilby.core.sampler.dynesty3_utils as d3u
    if _ORIG is None: _ORIG = d3u.EnsembleWalkSampler.sample
    os.makedirs(outdir, exist_ok=True); _OUTDIR = outdir
    d3u.EnsembleWalkSampler.sample = staticmethod(_sample_logged)
def attempt_files(outdir):
    return sorted(_wa_glob.glob(os.path.join(outdir, 'walk_attempts_*.bin')))
NACCEPT = 60
WALK_GAP_MAX_S, WALK_SPAN_SLACK_S = 14400.0, 14400.0      # a walk is recorded when it ends, and one walk of up to 5,000,000 steps can take hours
SECOND_HALF_GAP_S = 1800.0      # in summary(): a distance above this between two neighbouring recorded walks counts as this long when the middle of the run is taken (a pause of hours would move the middle)
def result_sampling_time(result_file):
    try:
        v = json.load(open(result_file)).get('sampling_time')
        if isinstance(v, dict) and v.get('__timedelta__'): v = v.get('__total_seconds__')
        return float(v) if v is not None else None
    except (OSError, ValueError, TypeError, AttributeError): return None
def summary(outdir, limit, sampling_time=None):
    fs = attempt_files(outdir)
    if not fs: return dict(available=False, error='no attempt files')
    try:
        for f in fs:
            sz = os.path.getsize(f)
            if sz == 0: return dict(available=False, error='empty attempt file %s' % os.path.basename(f))
            if sz % REC.itemsize: return dict(available=False, error='truncated attempt file %s' % os.path.basename(f))
        r = np.concatenate([np.fromfile(f, dtype=REC) for f in fs])
    except (OSError, ValueError) as e: return dict(available=False, error='unreadable attempt record: %s' % e)
    if len(r) == 0: return dict(available=False, error='empty attempt record')
    if not np.all(np.isfinite(r['t'])) or np.any(r['accept'] < 0) or np.any(r['walks'] < r['accept']): return dict(available=False, error='invalid attempt record')
    r = r[np.argsort(r['t'])]
    tc = r['t'] - np.concatenate(([0.0], np.cumsum(np.maximum(np.diff(r['t']) - SECOND_HALF_GAP_S, 0.0))))      # t' = t minus the parts above SECOND_HALF_GAP_S of the distances before it (without such a distance t' = t)
    tmid = 0.5*(float(tc[0]) + float(tc[-1])); h = r[tc >= tmid]
    return dict(available=True, attempts=int(len(r)), files=len(fs), share_zero_accepted=float(np.mean(r['accept'] == 0)),
                share_at_walk_limit=float(np.mean(r['walks'] >= limit)), share_cut_short=float(np.mean((r['walks'] >= limit) & (r['accept'] < NACCEPT))),
                n_cut_short=int(np.sum((r['walks'] >= limit) & (r['accept'] < NACCEPT))), walk_length_max=int(r['walks'].max()), walk_length_median_second_half=float(np.median(h['walks'])),
                accepted_median_second_half=float(np.median(h['accept'])), accepted_p10_second_half=float(np.percentile(h['accept'], 10)), walk_limit=int(limit),
                second_half='in time: attempts at or after the midpoint of the first and last recorded attempt, where every distance of more than %d s between two neighbouring recorded attempts counts as %d s' % (SECOND_HALF_GAP_S, SECOND_HALF_GAP_S), second_half_start_time=float(h['t'][0]), attempts_second_half=int(len(h)),
                max_gap_s=(float(np.max(np.diff(r['t']))) if len(r) > 1 else 0.0), span_s=float(r['t'][-1] - r['t'][0]),
                sampling_time_s=(float(sampling_time) if sampling_time is not None else None))
WALK_LIMIT_MIN = 100000
def walk_gate(s, final_adaptive_walk_length, rule='cut_short'):
    if not isinstance(s, dict) or not s.get('available'): return False, ((s.get('error') if isinstance(s, dict) else None) or 'no attempt record')
    try:
        key = 'share_cut_short' if rule == 'cut_short' else 'share_at_walk_limit'
        v = {k: float(s[k]) for k in ('attempts', 'share_zero_accepted', key, 'accepted_p10_second_half', 'walk_limit')}
        fw = float(final_adaptive_walk_length)
    except (KeyError, TypeError, ValueError): return False, 'incomplete walk summary or no final adaptive walk length'
    if not all(math.isfinite(x) for x in list(v.values()) + [fw]): return False, 'non-finite walk summary value or final adaptive walk length'
    why = []
    if not v['attempts'] >= 1: why.append('no recorded attempts')
    if not v['share_zero_accepted'] <= 0.01: why.append('zero-accept share %.4f > 0.01' % v['share_zero_accepted'])
    elif not v['share_zero_accepted'] >= 0: why.append('negative zero-accept share')
    if rule == 'cut_short':
        if not v[key] <= 0.01: why.append('cut short (at the limit with fewer than %d accepted steps): share %.4f > 0.01' % (NACCEPT, v[key]))
        elif not v[key] >= 0: why.append('negative share of walks cut short')
    elif not v[key] <= 0.01: why.append('share at the limit %.4f > 0.01' % v[key])
    elif not v[key] >= 0: why.append('negative share at the limit')
    if not v['accepted_p10_second_half'] >= 30: why.append('10th percentile of accepted steps %.1f < 30' % v['accepted_p10_second_half'])
    if not v['walk_limit'] >= WALK_LIMIT_MIN: why.append('walk limit %.0f below %d' % (v['walk_limit'], WALK_LIMIT_MIN))
    if not fw < v['walk_limit']: why.append('final adaptive walk length at the limit')
    elif not fw >= 0: why.append('negative final adaptive walk length')
    st, mg, sp = s.get('sampling_time_s'), s.get('max_gap_s'), s.get('span_s')
    if st is None or not math.isfinite(float(st)): why.append('result without sampling_time: the time coverage of the attempt record cannot be verified')
    elif mg is None or sp is None: why.append('walk summary without its time coverage')
    elif mg > WALK_GAP_MAX_S: why.append('attempt record has a gap of %.0f s (> %.0f s): attempts may be missing' % (mg, WALK_GAP_MAX_S))
    elif sp < float(st) - WALK_SPAN_SLACK_S: why.append('attempt record spans %.0f s of a %.0f s run (more than %.0f s missing): attempts may be missing' % (sp, float(st), WALK_SPAN_SLACK_S))
    return (not why), ('; '.join(why) if why else 'pass')
def run_walk_gate(att, wr, rule='cut_short'):
    if not isinstance(wr, dict) or wr.get('available') is not True or wr.get('error'):
        return False, 'sampler walk record not available (%s)' % ((wr.get('error') or 'not written') if isinstance(wr, dict) else 'none')
    return walk_gate(att, wr.get('final_adaptive_walk_length'), rule)
def _walk_record_inline(outdir, label, maxmcmc=None):
    try:
        import dill
        f = os.path.join(outdir, label + '_resume.pickle')
        if not os.path.isfile(f): return dict(available=False, error='no saved state')
        with open(f, 'rb') as fh: st = dill.load(fh)
        S = st[0] if isinstance(st, tuple) else st
        D = S.saved_run.D if hasattr(S.saved_run, 'D') else S.saved_run
        isamp = getattr(S, 'internal_sampler', None)
        walks_now = float(getattr(isamp, 'walks', float('nan'))) if isamp is not None else float('nan')
        return write_walk_record(outdir, label, D['scale'], D['nc'], walks_now, maxmcmc)
    except Exception as e:
        return dict(available=False, error=repr(e)[:300])
def write_walk_record(outdir, label, scale, nc, walks_now, maxmcmc=None):
    out = dict(available=False)
    try:
        acc = np.asarray(scale, float); nc = np.asarray(nc, float); n = len(acc)
        walk_phase = np.where(nc > 1)[0]; first = int(walk_phase[0]) if len(walk_phase) else n
        late = acc[first + (n - first)//2:] if n > first else acc[first:]
        out.update(iterations=n, first_walk_iteration=first, final_adaptive_walk_length=float(walks_now), walk_limit=maxmcmc,
                   walk_limit_reached_at_end=(bool(walks_now >= maxmcmc) if maxmcmc else None),
                   accepted_steps_median_second_half=float(np.median(late)) if len(late) else None,
                   accepted_steps_p10_second_half=float(np.percentile(late, 10)) if len(late) else None,
                   share_walk_points_with_zero_accepted=float(np.mean(acc[first:] == 0)) if n > first else None,
                   likelihood_calls_median_second_half=float(np.median(nc[first + (n - first)//2:])) if n > first else None)
        p = os.path.join(outdir, label + '_walk_record.npz')
        np.savez_compressed(p, accepted=acc.astype(np.int32), likelihood_calls=nc.astype(np.int64))
        with np.load(p) as z: back = (len(z['accepted']), len(z['likelihood_calls']))
        if back != (n, n): raise IOError('the saved walk record reads back with %s entries, not %d' % (back, n))
        out.update(record_file=os.path.basename(p), record_sha256=_sha256(p), available=True)
    except Exception as e:
        out.update(available=False, error=repr(e)[:300])
    return out
def write_walk_summary(outdir, label, walk_record, limit, result_file=None):
    rf = result_file if (result_file and os.path.isfile(result_file)) else None
    adir = os.path.join(outdir, label + '_walk_attempts'); att = summary(adir, limit, result_sampling_time(rf) if rf else None)
    doc = dict(label=label, walk_record=walk_record, walk_attempts=att, walk_attempt_directory=os.path.basename(adir),
               walk_attempt_files={os.path.basename(p): _sha256(p) for p in attempt_files(adir)}, walk_gate=list(run_walk_gate(att, walk_record)), walk_limit=int(limit),
               result_file=(os.path.basename(rf) if rf else None), result_sha256=(_sha256(rf) if rf else None))
    js = os.path.join(outdir, label + '_walk_summary.json')
    if os.path.exists(js): js = js.replace('.json', _wa_time.strftime('_%Y%m%dT%H%M%S.json'))
    with open(js, 'x') as fh: json.dump(doc, fh, indent=1)
    return js, doc
def validate_walk_record(outdir, label, limit, result_sha256=None):
    try:
        js = os.path.join(outdir, label + '_walk_summary.json')
        if not os.path.isfile(js): return False, 'no walk summary (%s)' % os.path.basename(js)
        with open(js) as fh: w = json.load(fh)
        if not isinstance(w, dict) or w.get('label') != label: return False, 'the walk summary belongs to another result'
        if result_sha256 is not None and w.get('result_sha256') != result_sha256: return False, 'the walk summary was written for another result file (sha256 %s...)' % str(w.get('result_sha256'))[:16]
        if w.get('walk_limit') != limit: return False, 'walk limit %r of the walk summary differs from %r of the run configuration' % (w.get('walk_limit'), limit)
        adir = os.path.join(outdir, label + '_walk_attempts')
        if w.get('walk_attempt_directory') != os.path.basename(adir): return False, 'the walk summary does not name the run\'s own attempt folder'
        hs = w.get('walk_attempt_files')
        if not isinstance(hs, dict) or not hs: return False, 'no attempt-file checksums in the walk summary'
        fs = attempt_files(adir)
        if not fs: return False, 'attempt folder %s missing or without attempt files' % os.path.basename(adir)
        if set(hs) != {os.path.basename(p) for p in fs}: return False, 'attempt files missing, added or renamed after the summary'
        for p in fs:
            sz = os.path.getsize(p)
            if sz == 0 or sz % REC.itemsize: return False, 'attempt file %s empty or truncated' % os.path.basename(p)
            if _sha256(p) != hs[os.path.basename(p)]: return False, 'attempt file %s changed after the summary' % os.path.basename(p)
        rfile = os.path.join(outdir, label + '_result.json')
        cur = summary(adir, limit, result_sampling_time(rfile) if os.path.isfile(rfile) else None)
        if not cur.get('available'): return False, 'attempt record not usable (%s)' % cur.get('error')
        sv = w.get('walk_attempts'); old = isinstance(sv, dict) and 'share_cut_short' not in sv and set(sv) <= set(cur)
        if ({k: cur[k] for k in sv} if old else cur) != sv: return False, 'the saved attempt summary differs from the recorded attempts'
        if cur['files'] != len(fs) or cur['attempts'] != sum(os.path.getsize(p) for p in fs)//REC.itemsize: return False, 'attempt counts inconsistent with the attempt files'
        wr = w.get('walk_record')
        if not isinstance(wr, dict) or wr.get('available') is not True or wr.get('error'):
            return False, 'sampler walk record not available (%s)' % ((wr.get('error') or 'not written') if isinstance(wr, dict) else 'none')
        if wr.get('walk_limit') != limit: return False, 'walk limit of the sampler walk record differs from the run configuration'
        rp = os.path.join(outdir, label + '_walk_record.npz')
        if wr.get('record_file') != os.path.basename(rp) or not os.path.isfile(rp) or _sha256(rp) != wr.get('record_sha256'): return False, 'saved sampler walk record missing or changed'
        with np.load(rp) as z: na, nl = len(z['accepted']), len(z['likelihood_calls'])
        if not (isinstance(wr.get('iterations'), int) and wr['iterations'] > 0 and na == nl == wr['iterations']): return False, 'saved sampler walk record does not hold one entry per iteration'
        g = run_walk_gate(cur, wr)
        if list(w.get('walk_gate') or []) != list(run_walk_gate(cur, wr, 'at_limit') if old else g): return False, 'the saved walk gate differs from the recomputed one'
        return g
    except Exception as e:
        return False, 'walk records cannot be verified (%s)' % repr(e)[:200]
def walk_check_result(p):
    try:
        lab = str(json.load(open(p))['label']); d = os.path.dirname(os.path.abspath(p))
        lim = json.load(open(os.path.join(d, lab + '_config.json')))['identity']['settings']['maxmcmc']
    except (OSError, ValueError, KeyError, TypeError) as e: return False, 'result or run configuration cannot be read (%s)' % e
    return validate_walk_record(d, lab, lim, result_sha256=_sha256(p))
def walk_usable(paths, what):
    keep = []
    for p in paths:
        ok, why = walk_check_result(p)
        if ok: keep.append(p)
        else: print('EXCLUDED %s: walk gate failed (%s); not used for %s' % (os.path.basename(p), why, what), flush=True)
    return keep

def cmd_pe(rawdirs, work, tag, outdir, model, chi, nlive, npool, seed, table=None, mode=None):
    import bilby
    if KAPPA_SCALE is not None: raise SystemExit('REFUSED: KAPPA_SCALE is set; it is for the kappa sensitivity check only, never for a run')
    R = resolve(rawdirs, work, tag, model, chi, table); ident, rid, rk = identity(R, nlive, npool, seed)
    label = R['label'] + '_seed%d_nl%d_id%s' % (int(seed), int(nlive), rid); cfg_path = os.path.join(outdir, label + '_config.json')
    cfg_text = json.dumps(dict(run_id=rid, repeat_key=rk, label=label, identity=ident), sort_keys=True, indent=1, allow_nan=False) + '\n'
    print('LABEL %s | RUN_ID %s | repeat_key %s' % (label, rid, rk), flush=True); print('IDENTITY ' + _canon(ident), flush=True)
    config_check(outdir, label, cfg_path, cfg_text, False)
    if mode == 'id': print('ID MODE: label %s, run ID %s; exit before reading strain' % (label, rid), flush=True); return
    if mode != 'test' and os.path.exists(os.path.join(outdir, label + '_result.json')):
        raise SystemExit('ERROR (r20): %s is finished (its result exists): a second call stops here and changes nothing, so the result and its walk record stay together' % label)
    like, priors, _, R = build(rawdirs, work, tag, model, chi, table, R=R)
    if mode == 'test':
        import time; from bilby.core.utils import random as brandom; brandom.seed(1); vals = []
        for _ in range(20): like.parameters.update(priors.sample()); vals.append(like.log_likelihood_ratio())
        if R.get('CHANGE'):
            like0, priors0, _, _ = build(rawdirs, work, tag, model, chi, table, R=dict(R, CHANGE=None)); brandom.seed(1); case0 = []
            for _ in range(20): like0.parameters.update(priors0.sample()); case0.append(like0.log_likelihood_ratio())
            nd = sum(1 for p_, q_ in zip(vals, case0) if p_ != q_); print('TEST CHANGE %s: the log-likelihood ratio differs from the run as planned at %d of 20 prior draws' % (R['CHANGE'], nd), flush=True)
            if nd == 0: raise SystemExit('TEST FAILED: the change %s does not act' % R['CHANGE'])
            brandom.seed(1)
            for _ in range(20): priors.sample()
        t0 = time.time()
        for _ in range(20): like.parameters.update(priors.sample()); like.log_likelihood_ratio()
        print('test %s: lnL ratio at 20 prior draws (bilby random seed 1): %s; %.4f s per call' % (label, ' '.join('%.10g' % v for v in vals), (time.time() - t0)/20), flush=True)
        CT = cal_test(like, priors)
        DL, zf = R['DL'], R['z_of_dl']; zr = np.random.default_rng(12345).uniform(DMIN, R['DMAX'], 200); zd = np.atleast_1d(bilby.gw.conversion.luminosity_distance_to_redshift(zr))
        zerr = float(np.max(np.abs(np.array([zf(x) for x in zr]) - zd))); zedge = all(np.isfinite(zf(x)) for x in (DMIN, R['DMAX'])); zout = []
        for x in (DMIN*(1 - 1e-9), R['DMAX']*(1 + 1e-9), float('nan')):
            try: zf(x); zout.append(False)
            except ValueError: zout.append(True)
        print('TEST distance table z(d_L): %d nodes on [%g, %g] Mpc (spacing %.5f); max |interpolated - direct| at 200 random d_L = %.2e; edges finite %s; outside/NaN raise %s'
              % (len(DL), DL[0], DL[-1], DL[1] - DL[0], zerr, zedge, zout), flush=True)
        rid2 = hashlib.sha256(_canon(json.loads(cfg_text)['identity']).encode()).hexdigest()[:12]
        ok = zerr < 1e-8 and zedge and all(zout) and DL[1] - DL[0] <= 0.1 + 1e-12 and rid2 == rid and label.endswith('_id' + rid) and CT['ok']
        print('TEST run identity identity: run ID %s, recomputed %s, label ends with it %s | TEST %s' % (rid, rid2, label.endswith('_id' + rid), 'PASSED' if ok else 'FAILED'), flush=True)
        if not ok: raise SystemExit('TEST FAILED')
        if R.get('NT'): print('TEST NT %s' % ('PASSED' if R.get('NT_CHECK') else 'FAILED'), flush=True)
        return
    config_check(outdir, label, cfg_path, cfg_text, True)
    install(os.path.join(outdir, label + '_walk_attempts'))
    from bilby.core.utils import random as brandom; brandom.seed(int(seed))
    res = bilby.run_sampler(likelihood=like, priors=priors, sampler='dynesty', nlive=int(nlive), npool=int(npool), outdir=outdir, label=label, sample='acceptance-walk', naccept=60, maxmcmc=MAXMCMC, walks=WALKS_START,
                            check_point_delta_t=900, check_point_plot=False, resume=True, seed=int(seed))
    print('RESULT %s: ln Z = %.3f +- %.3f, ln BF(signal/noise) = %.3f' % (label, res.log_evidence, res.log_evidence_err, res.log_bayes_factor), flush=True)
    try: _WALK = _walk_record_inline(outdir, label, maxmcmc=MAXMCMC)
    except Exception as _e: _WALK = dict(available=False, error=repr(_e)[:300])
    _js, _doc = write_walk_summary(outdir, label, _WALK, MAXMCMC, os.path.join(outdir, label + '_result.json'))
    print('WALK ATTEMPTS %s: %s | WALK GATE %s | %s' % (label, json.dumps(_doc['walk_attempts']), json.dumps(_doc['walk_gate']), os.path.basename(_js)), flush=True)
def cmd_dmax(work, tag, mc_hi, ra=None, dec=None):
    import bilby, lal
    from scipy.optimize import minimize
    od = os.path.join(work, tag); seg = json.load(open(os.path.join(od, 'segment.json')))
    DUR, FLO, START, TRIG = int(seg['dur']), float(seg['flo']), int(seg['start']), float(seg['event_t']); FMAX = float(os.environ.get('EP_FMAX', 1600.0)); mc = float(mc_hi); D0 = 100.0
    m = mc*2**0.2; fi = 1.0/(6**1.5*np.pi*2*m*lal.MTSUN_SI); ifos, A, chk = [], {}, {}
    for det in seg['used']:
        ifo = bilby.gw.detector.get_empty_interferometer(det); P = np.loadtxt(os.path.join(od, f'{det}_offsource_psd.txt'))
        ifo.power_spectral_density = bilby.gw.detector.PowerSpectralDensity(frequency_array=P[:, 0], psd_array=P[:, 1])
        ifo.set_strain_data_from_zero_noise(sampling_frequency=FS_I, duration=DUR, start_time=START); ifo.minimum_frequency = FLO; ifo.maximum_frequency = FMAX
        f = ifo.frequency_array; msk = ifo.frequency_mask; S = ifo.power_spectral_density_array
        h = bilby.gw.source.lal_binary_neutron_star(f, mass_1=m, mass_2=m, luminosity_distance=D0, a_1=0., tilt_1=0., phi_12=0., a_2=0., tilt_2=0., phi_jl=0., theta_jn=0., phase=0.,
                lambda_1=0., lambda_2=0., waveform_approximant='TaylorF2', reference_frequency=FLO, minimum_frequency=FLO, maximum_frequency=FMAX)
        W = 0.5*(1 - np.tanh((f - fi)/(0.02*fi))); hp, hx = np.nan_to_num(h['plus'])*W, np.nan_to_num(h['cross'])*W
        ip = lambda u, v: float(np.real(4/DUR*np.sum(u[msk]*np.conj(v[msk])/S[msk])))
        A[det] = ip(hp, hp); chk[det] = dict(hx_over_hp=ip(hx, hx)/A[det], cross_over_hp=ip(hp, hx)/A[det]); ifos.append((ifo, hp, hx))
    def net(r, d): return sum((ifo.antenna_response(r, d, TRIG, 0.0, 'plus')**2 + ifo.antenna_response(r, d, TRIG, 0.0, 'cross')**2)*A[ifo.name] for ifo, hp, hx in ifos)
    N = 20000; i = np.arange(N) + 0.5; dg = np.arcsin(1 - 2*i/N); rg = (np.pi*(1 + 5**0.5)*i) % (2*np.pi); vals = np.array([net(r, d) for r, d in zip(rg, dg)]); j = int(np.argmax(vals))
    opt = minimize(lambda v: -net(v[0], v[1]), [rg[j], dg[j]], method='Nelder-Mead', options=dict(xatol=1e-7, fatol=1e-10)); best = (opt.x[0], opt.x[1]) if -opt.fun > vals[j] else (rg[j], dg[j])
    rho2 = max(vals[j], -opt.fun); R6 = D0*np.sqrt(rho2)/6.0; DM = 100.0*np.ceil(round(2*R6/100.0, 9))
    rr = []
    for psi in (0.3, 1.1):
        tot = 0.0
        for ifo, hp, hx in ifos:
            Fp, Fx = ifo.antenna_response(best[0], best[1], TRIG, psi, 'plus'), ifo.antenna_response(best[0], best[1], TRIG, psi, 'cross'); hd = Fp*hp + Fx*hx; msk = ifo.frequency_mask
            tot += float(np.real(4/DUR*np.sum(np.abs(hd[msk])**2/ifo.power_spectral_density_array[msk])))
        rr.append(tot/rho2 - 1)
    out = dict(tag=tag, mc_hi=mc, q=1.0, m_each=m, f_isco=fi, flo=FLO, fmax=FMAX, detectors=seg['used'], snr_face_on_overhead_at_100Mpc={k: float(np.sqrt(v)) for k, v in A.items()},
               reach_snr6_overhead_each={k: float(D0*np.sqrt(v)/6) for k, v in A.items()}, reach_snr6_rss_overhead_upper_bound=float(D0*np.sqrt(sum(A.values()))/6),
               reach_snr6_sky_max=float(R6), sky_max_at=dict(ra=float(best[0]), dec=float(best[1]), gps=TRIG), grid_points=N, grid_max_rho2=float(vals[j]), refined_rho2=float(-opt.fun),
               face_on_checks=chk, full_response_minus_formula=[float(x) for x in rr], D_max=float(DM), D_check=float(2*DM))
    if ra is not None: out['reach_snr6_at_given_sky'] = dict(ra=float(ra), dec=float(dec), reach=float(D0*np.sqrt(net(float(ra), float(dec)))/6))
    print('Face-on optimal SNR at 100 Mpc, overhead: %s; reach for SNR 6: sky maximum %.1f Mpc (root-sum-square of the overhead reaches %.1f Mpc)'
          % (', '.join('%s %.3f' % (k, np.sqrt(v)) for k, v in A.items()), R6, out['reach_snr6_rss_overhead_upper_bound']), flush=True)
    print('PROTOCOL G4: D_max = 2 x %.1f Mpc rounded up to 100 Mpc = %.0f Mpc; check fixed in advance at %.0f Mpc' % (R6, DM, 2*DM), flush=True)
    print('DMAX_JSON ' + json.dumps(out), flush=True)
def nt_checks(R, like, NTR, model):
    import bilby, lal, lalsimulation as ls
    from scipy.special import i0e
    ifos = like.interferometers; inj = NTR['inj']; b = NTR['band']; DUR = float(R['DUR']); FLO, FMAX = float(R['FLO']), float(R['FMAX']); T = DUR
    snr_b = {i.name: float(np.sqrt(i.optimal_snr_squared(NTR['signal'][i.name]).real)) for i in ifos}
    q, mc = inj['mass_ratio'], inj['chirp_mass']; m1 = mc*(1 + q)**0.2/q**0.6; m2 = q*m1; lp = lal.CreateDict()
    for fn, v in ((ls.SimInspiralWaveformParamsInsertPNSpinOrder, -1), (ls.SimInspiralWaveformParamsInsertPNTidalOrder, -1), (ls.SimInspiralWaveformParamsInsertPNPhaseOrder, -1),
                  (ls.SimInspiralWaveformParamsInsertPNAmplitudeOrder, 0)): fn(lp, v)
    hp, hc = ls.SimInspiralChooseFDWaveform(m1*lal.MSUN_SI, m2*lal.MSUN_SI, 0., 0., inj['chi_1'], 0., 0., inj['chi_2'], inj['luminosity_distance']*1e6*lal.PC_SI, inj['theta_jn'],
                                             inj['phase'], 0., 0., 0., 1.0/DUR, FLO, FMAX, FLO, lp, ls.TaylorF2)
    f = np.arange(hp.data.length)*hp.deltaF; fc = 1.0/(6**1.5*np.pi*(m1 + m2)*lal.MTSUN_SI); w = 0.5*(1 - np.tanh((f - fc)/(0.02*fc))); bb = (f >= FLO) & (f <= FMAX)
    gmst = lal.GreenwichMeanSiderealTime(lal.LIGOTimeGPS(inj['geocent_time'])); snr_l = {}
    for i in ifos:
        fp, fx = lal.ComputeDetAMResponse(lal.cached_detector_by_prefix[i.name].response, inj['ra'], inj['dec'], inj['psi'], gmst)
        bbi = bb & ~notched_bins(f, i.name)
        S = np.interp(f[bbi], i.power_spectral_density.frequency_array, i.power_spectral_density.psd_array); snr_l[i.name] = float(np.sqrt(4.0/DUR*np.sum(np.abs((fp*hp.data.data[bbi] + fx*hc.data.data[bbi])*w[bbi])**2/S)))
    rel = max(abs(snr_b[d]/snr_l[d] - 1) for d in snr_b)
    Bi = {i.name: b & i.frequency_mask for i in ifos}
    Sd = {i.name: i.power_spectral_density_array[Bi[i.name]] for i in ifos}; ip = lambda x, y, s: 4.0/T*np.sum(np.conj(x)*y/s)
    dh = complex(sum(ip(i.frequency_domain_strain[Bi[i.name]], NTR['signal'][i.name][Bi[i.name]], Sd[i.name]) for i in ifos)); hh = float(sum(ip(NTR['signal'][i.name][Bi[i.name]], NTR['signal'][i.name][Bi[i.name]], Sd[i.name]).real for i in ifos))
    dsg = complex(sum(ip(NTR['signal_gated'][i.name][Bi[i.name]], NTR['signal'][i.name][Bi[i.name]], Sd[i.name]) for i in ifos))
    lphase = float(np.log(i0e(abs(dh))) + abs(dh) - hh/2); nh = dh - dsg; lmb = None
    if model == 'BH': like.parameters.update(dict(inj, **R['CAL_ZERO'])); lmb = float(like.log_likelihood_ratio())
    dF = dT = None
    if R['NT']['detail']['sky'] == 'earthfixed' and R['NT']['detail']['shift_s'] != 0.0:
        p0 = R['NT']['detail']['injection_file']
        dF = max(abs(i.antenna_response(inj['ra'], inj['dec'], inj['geocent_time'], inj['psi'], m) - i.antenna_response(p0['ra'], p0['dec'], p0['geocent_time'], p0['psi'], m)) for i in ifos for m in ('plus', 'cross'))
        dT = max(abs(i.time_delay_from_geocenter(inj['ra'], inj['dec'], inj['geocent_time']) - i.time_delay_from_geocenter(p0['ra'], p0['dec'], p0['geocent_time'])) for i in ifos)
    fpn = {d: nt_fp(v) for d, v in NTR['noise'].items()}
    print('NT INJECTION (%s): optimal SNR bilby %s | independent LAL %s | max relative difference %.2e | source equal to src_pbh: %s | noise fingerprints %s'
          % (R['NT']['tag'], ' '.join('%s %.6f' % (d, v) for d, v in snr_b.items()), ' '.join('%s %.6f' % (d, v) for d, v in snr_l.items()), rel, NTR['same'], fpn), flush=True)
    print('NT LNL at the injection: MB %s | full grid %.4f | Re<n|h> %.6g | network SNR^2 %.4f | earth-fixed check: max |dF| %s, max |d delay| %s s' % ('%.4f' % lmb if lmb is not None else 'n/a', lphase,
          nh.real, hh, '%.2e' % dF if dF is not None else '-', '%.2e' % dT if dT is not None else '-'), flush=True)
    bad = []
    if not rel < 1e-3: bad.append('optimal SNR bilby vs LAL %.2e' % rel)
    if lmb is not None and not abs(lmb - lphase) < 0.05: bad.append('MB vs full-grid ln L %.4f' % (lmb - lphase))
    if R['NT']['mode'] == 'zero' and nh.real != 0.0: bad.append('zero mode Re<n|h> = %r' % nh.real)
    if dF is not None and not (dF < 1e-6 and dT < 1e-9): bad.append('earth-fixed antenna/delay differences %r %r' % (dF, dT))
    if bad: raise SystemExit('NT CHECK FAILED: ' + '; '.join(bad))
    print('NT CHECKS PASSED', flush=True)
    return dict(snr_bilby=snr_b, snr_lal=snr_l, rel=rel, lnl_mb=lmb, lnl_full=lphase, re_nh=nh.real, hh=hh, dF=dF, dT=dT, noise_fp=fpn)
def _network_signal_ok(like, params):
    like.parameters.update(params)
    pols = like.waveform_generator.frequency_domain_strain(dict(params))
    if not isinstance(pols, dict) or not all(k in pols for k in ('plus', 'cross')): return False, 0.0, 'waveform generator returned no plus/cross polarisations'
    if not all(np.all(np.isfinite(pols[k])) for k in ('plus', 'cross')): return False, 0.0, 'non-finite waveform polarisations'
    if max(float(np.max(np.abs(pols[k]))) for k in ('plus', 'cross')) <= 0.0: return False, 0.0, 'zero waveform polarisations'
    tot = 0.0
    for ifo in like.interferometers:
        s2 = float(np.real(like.calculate_snrs(pols, ifo).optimal_snr_squared))
        if not (math.isfinite(s2) and s2 >= 0.0): return False, 0.0, 'non-finite or negative optimal SNR^2 in %s (%r)' % (ifo.name, s2)
        tot += s2
    if not (math.isfinite(tot) and tot > 0.0): return False, 0.0, 'zero optimal network SNR^2 (%.6g)' % tot
    return True, math.sqrt(tot), ''
def cmd_mlpoint(rawdirs, work, tag, out, paths, nstart=40):
    from scipy.optimize import minimize
    if os.path.exists(out): raise SystemExit('ERROR: %s exists; the injection point is fixed' % out)
    MM = os.environ.get('EP_MLPOINT_MODEL', 'BH')
    if MM not in ('BH', 'NS'): refuse('EP_MLPOINT_MODEL must be BH or NS, got %r' % MM)
    paths = walk_usable(paths, 'the injection point')
    if not paths: refuse('mlpoint needs at least one on-source low-spin %s result that passes the walk gate' % MM)
    import bilby
    mtab = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'tables', TABLE_NUC) if MM == 'NS' else None
    like, priors, label, R = build(rawdirs, work, tag, MM, 0.05, mtab)
    keys = [k for k in priors.keys() if k != 'phase' and hasattr(priors[k], 'minimum') and not k.startswith('recalib_') and not isinstance(priors[k], bilby.core.prior.Constraint)]
    CAL0 = cal_zero(priors)
    effective_gated = bool(R['GATES'])
    for p in paths:
        d = parse_label(json.load(open(p))['label'])
        if CAL_TAG + '_' not in d['tag'] + '_': refuse('G6 mlpoint: %s is not a result of a run that fitted the calibration (no %s in its label)' % (p, CAL_TAG))
        if not (d['model'] == MM and d['chi'] == 0.05 and d['gated'] == effective_gated and not d.get('change') and (MM == 'BH' or (d['table'] or '').startswith('nuc'))):
            refuse('mlpoint: %s is not a low-spin %s result (as planned, nucleonic table for NS) with the effective gate setting of the rebuilt on-source likelihood (gated=%s)' % (p, MM, effective_gated))
    S = []
    for p in paths:
        c = json.load(open(p))['posterior']['content']; S += [({k: float(c[k][i]) for k in keys}, float(c['log_likelihood'][i])) for i in range(len(c['log_likelihood']))]
    S.sort(key=lambda x: -x[1]); starts = S[:int(nstart)]; lo = np.array([priors[k].minimum for k in keys], float); hi = np.array([priors[k].maximum for k in keys], float)
    if not starts: refuse('mlpoint: posterior contains no samples')
    PENALTY = 1e30
    def admissible(x):
        x = np.asarray(x, float)
        if x.shape != lo.shape or not np.all(np.isfinite(x)) or np.any(x < lo) or np.any(x > hi): return False
        cand = dict(zip(keys, [float(v) for v in x]), phase=0.0)
        try: cv = float(priors.evaluate_constraints(cand))
        except (ValueError, TypeError): return False
        return math.isfinite(cv) and cv > 0.0
    def eval_ll(x):
        if not admissible(x): return None
        g0 = R['guard'][0]
        like.parameters.update(dict(zip(keys, [float(v) for v in x]), phase=0.0, **CAL0))
        v = float(like.log_likelihood_ratio())
        if R['guard'][0] != g0 or not math.isfinite(v): return None
        return v
    def f(x):
        v = eval_ll(x)
        return (-v) if v is not None else PENALTY
    best = None; l0z = []; n_admissible_starts = 0; fail_msgs = []
    for p0, l0 in starts:
        x0 = np.array([p0[k] for k in keys], float)
        v0 = eval_ll(x0)
        if v0 is None: fail_msgs.append('inadmissible or non-finite start'); continue
        n_admissible_starts += 1; l0z.append(v0)
        r1 = minimize(f, x0, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-7, fatol=1e-6))
        x1 = r1.x if eval_ll(r1.x) is not None else x0
        r2 = minimize(f, x1, method='Nelder-Mead', options=dict(maxiter=1500, xatol=1e-8, fatol=1e-7))
        if not (bool(r2.success) and getattr(r2, 'status', 0) == 0):
            fail_msgs.append('pass 2 did not converge: %s (nit=%s)' % (getattr(r2, 'message', 'unknown'), getattr(r2, 'nit', '?')))
            continue
        v2 = eval_ll(r2.x)
        if v2 is None or not math.isfinite(float(r2.fun)) or abs((-v2) - float(r2.fun)) > 1e-6 * max(1.0, abs(v2)):
            fail_msgs.append('final point failed admissibility or finite likelihood check')
            continue
        g0 = R['guard'][0]
        sig_ok, _, sig_why = _network_signal_ok(like, dict(zip(keys, [float(v) for v in r2.x]), phase=0.0, **CAL0))
        if not sig_ok or R['guard'][0] != g0:
            fail_msgs.append('invalid or zero network signal (%s)' % (sig_why or 'EOS guard triggered'))
            continue
        if best is None or (-v2) < best[0]: best = (-v2, np.array(r2.x, float), l0, v2)
    if n_admissible_starts == 0:
        refuse('mlpoint: none of the %d starting posterior sample(s) satisfies the physical prior bounds and constraints with a finite likelihood' % len(starts))
    if best is None:
        refuse('mlpoint: optimisation did not converge to a finite admissible nonzero-signal optimum from any of %d admissible start(s) (%d total starts; last status: %s)' % (n_admissible_starts, len(starts), fail_msgs[-1] if fail_msgs else 'none'))
    pt = dict(zip(keys, [float(v) for v in best[1]]), phase=0.0)
    v_chk = eval_ll(best[1])
    if v_chk is None or abs(v_chk - best[3]) > 1e-6 * max(1.0, abs(best[3])):
        refuse('mlpoint: final optimum failed pre-save physical prior admissibility or finite likelihood verification')
    g0 = R['guard'][0]
    sig_ok, _, sig_why = _network_signal_ok(like, dict(pt, **CAL0))
    if not sig_ok or R['guard'][0] != g0:
        refuse('mlpoint: final optimum produces an invalid or zero network signal (%s)' % (sig_why or 'EOS guard triggered'))
    J = dict(model=MM, spin_bound=0.05, table=(TABLE_NUC if MM == 'NS' else None), table_sha256=(TABLE_NUC_SHA256 if MM == 'NS' else None),
             params=pt, log_likelihood_ratio=float(v_chk), best_start_log_likelihood=best[2], max_sample_log_likelihood=starts[0][1], nstart=len(starts), results=[os.path.basename(p) for p in paths],
             label=label, onsource_start=int(R['START']), onsource_event_t=float(R['TRIG']), method='Nelder-Mead twice from the %d highest-likelihood posterior samples, inside the prior bounds and constraints' % len(starts),
             calibration='every calibration parameter held at 0 (factor 1) in the optimisation; the injection carries no calibration error (r10)',
             max_start_log_likelihood_calibration0=float(max(l0z)))
    with open(out, 'x') as fh: json.dump(J, fh, indent=1, allow_nan=False)
    print('MLPOINT ln L %.4f at calibration 0 (largest start at calibration 0 %.4f; largest posterior sample %.4f and best start %.4f with their sampled calibration); written %s'
          % (float(v_chk), max(l0z), starts[0][1], best[2], out), flush=True)
def cmd_ntwindows(rawdirs, event_t, dur, dets):
    event_t, dur = float(event_t), int(dur); start = int(round(event_t + 2 - dur)); dets = dets.split(','); T_lo, T_hi = int(np.floor(event_t)) - PSD_SPAN, int(np.ceil(event_t)) + PSD_SPAN
    ok = {}
    for det in dets:
        fl = files_for(rawdirs, det); g = np.zeros(T_hi - T_lo, bool)
        for s, d, f, r in fl:
            a, b = max(T_lo, s), min(T_hi, s + d)
            if a >= b: continue
            import h5py
            with h5py.File(f, 'r') as h:
                q = h['quality/simple/DQmask'][a - s:b - s]; names = [n.decode() if isinstance(n, bytes) else n for n in h['quality/simple/DQShortnames'][:]]
            gg = np.ones(b - a, bool)
            for nm in FLAGS: gg &= ((q >> names.index(nm)) & 1).astype(bool) if nm in names else False
            g[a - T_lo:b - T_lo] = gg
        ok[det] = g
    W = []
    for k in list(range(-PSD_SPAN//dur, 0)) + list(range(1, PSD_SPAN//dur + 1)):
        t0 = start + k*dur
        if t0 - PAD < T_lo or t0 + dur + PAD > T_hi or not (t0 + dur <= start - 16 or t0 >= start + dur + 16): continue
        if all(ok[d][t0 - PAD - T_lo:t0 + dur + PAD - T_lo].all() for d in dets): W.append(t0)
    for t0 in W: print('NTWINDOW %d' % t0)
    print('NTWINDOWS_JSON ' + json.dumps(dict(start=start, dur=dur, detectors=dets, windows=W, rule='t0 = START + k DUR within +-%d s; DATA, CBC_CAT1, CBC_CAT2 pass with 64-s padding' % PSD_SPAN)), flush=True)
NT_N_GAUSS = 99
NT_REPEAT_OFFSET = 100
def cp_upper95(k, n):
    from scipy.stats import beta
    if n <= 0: return float('nan')
    if k >= n: return 1.0
    if k <= 0: return 1 - 0.05**(1.0/n)
    return float(beta.ppf(0.95, k + 1, n - k))
def nt_runs(paths):
    runs = {}; seen = set()
    for p in paths:
        rp = os.path.realpath(p)
        if rp in seen: continue
        seen.add(rp)
        d = parse_label(json.load(open(p))['label']); m = re.search(r'_nt(gauss_s(\d+)|real_t(\d+)|zero)$', d['tag'].rsplit('_epf', 1)[0])
        if not m: refuse('%s is not a noise-test result (no _nt<kind> in its tag)' % p)
        runs.setdefault(m.group(1), {}).setdefault(d['chi'], []).append((d['seed'], p))
    return runs
def nt_pick(lst, walk_test):
    lst = sorted(lst); s0, p0 = lst[0]; rep = [p for s, p in lst[1:] if s == s0 + NT_REPEAT_OFFSET]
    if len(lst) > 1 + len(rep) or len(rep) > 1: return None, 'runs other than the original (seed %d) and its repeat (seed %d)' % (s0, s0 + NT_REPEAT_OFFSET)
    if not walk_test or walk_check_result(p0)[0]: return p0, 'original'
    if not rep: return None, 'the run fails the walk test and its repeat (seed %d) is not available' % (s0 + NT_REPEAT_OFFSET)
    if walk_check_result(rep[0])[0]: return rep[0], 'repeat'
    return None, 'the run and its repeat both fail the walk test'
def cmd_ntrepeats(paths):
    for key, bychi in sorted(nt_runs(paths).items()):
        for chi, lst in sorted(bychi.items()):
            lst = sorted(lst); s0, p0 = lst[0]
            if len(lst) == 1 and not walk_check_result(p0)[0]:
                if key == 'zero': kind, r = 'zero', '-'
                else: kind, r = key.split('_', 1); r = r[1:]
                print('NTREPEAT %s %s %s %g %d' % (key, kind, r, chi, s0 + NT_REPEAT_OFFSET), flush=True)
def _nt_eval(key, bychi, walk_test, fixture_mode):
    pick, used_rep, errs = {}, [], []
    for chi in (0.9, 0.05):
        if chi not in bychi: errs.append('no run of PBH |chi| <= %g' % chi)
        else:
            p, what = nt_pick(bychi[chi], walk_test)
            if p is None: errs.append('PBH |chi| <= %g: %s' % (chi, what))
            else:
                pick[chi] = p
                if what == 'repeat': used_rep.append('%s PBH |chi| <= %g' % (key, chi))
    if errs: return None, '; '.join(errs), []
    try:
        H, info = load_results([pick[0.9], pick[0.05]], fixture_mode); ks = {info[k]['chi']: k for k in info}
        v = float(pair_bf(H, ks[0.9], ks[0.05], fixture_mode)[0])
        if not math.isfinite(v): raise ValueError('non-finite ln B_s')
        return v, None, used_rep
    except (SystemExit, Exception) as e:
        return None, 'no valid value (%s)' % (str(e) or type(e).__name__)[:160], []
def cmd_ntstat(obs, paths, fixture_mode=False, n_plan=None, walk_test=None):
    try: obs = float(obs)
    except (TypeError, ValueError): refuse('invalid observed ln B_s=%r (must be a finite number)' % (obs,))
    if not math.isfinite(obs): refuse('invalid observed ln B_s=%r (must be finite)' % (obs,))
    N = int(n_plan if n_plan is not None else os.environ.get('EP_NT_N', NT_N_GAUSS))
    walk_test = (not fixture_mode) if walk_test is None else bool(walk_test)
    runs = nt_runs(paths); zero_bychi = runs.pop('zero', None)
    planned = ['gauss_s%d' % i for i in range(1, N + 1)]
    extra = sorted(k for k in runs if k.startswith('gauss') and k not in planned)
    if extra: refuse('Gaussian realisations outside the planned noise seeds 1..%d: %s' % (N, ', '.join(extra)))
    value, why, repeats = {}, {}, []
    for key, bychi in sorted(runs.items()):
        v, w, rep = _nt_eval(key, bychi, walk_test, fixture_mode)
        if w is not None: why[key] = w
        else: value[key] = v; repeats.extend(rep)
    if zero_bychi is None: zero_val, zero_why, zero_reps = None, 'no run', []
    else: zero_val, zero_why, zero_reps = _nt_eval('zero', zero_bychi, walk_test, fixture_mode)
    for k in planned:
        if k not in value and k not in why: why[k] = 'no run'
    c = sum(1 for k in planned if k in value and value[k] >= obs); m = sum(1 for k in planned if k not in value)
    real = sorted(k for k in runs if k.startswith('real')); cr = sum(1 for k in real if k in value and value[k] >= obs); mr = sum(1 for k in real if k not in value)
    p_lo, p_hi = (c + 1)/(N + 1), (c + m + 1)/(N + 1); ul = cp_upper95(c + m, N)
    out = dict(observed_ln_bs=obs, n_gauss=N, denominator=N + 1, b=c, unresolved=m, p_mc_low=p_lo, p_mc=p_hi, upper_95=ul, upper_95_exceedances=c + m,
               unresolved_realisations={k: why[k] for k in planned if k not in value}, repeats_used=repeats, gauss={k: value[k] for k in planned if k in value},
               n_real=len(real), b_real=cr, unresolved_real=mr, real={k: value.get(k) for k in real}, real_unresolved={k: why[k] for k in real if k not in value},
               zero_ln_bs=zero_val, zero_unresolved=zero_why, zero_repeats_used=zero_reps)
    for k in planned:
        if k not in value: print('NTSTAT unresolved %s: %s (counted both ways)' % (k, why[k]), flush=True)
    if zero_val is not None:
        print('NTSTAT zero reference: ln B_s = %.6f (not counted in Gaussian or real-window totals)%s' % (zero_val, ('; repeats used: ' + ', '.join(zero_reps)) if zero_reps else ''), flush=True)
    else:
        print('NTSTAT zero reference unresolved: %s (not counted in Gaussian or real-window totals)' % zero_why, flush=True)
    print('NTSTAT %d of %d Gaussian realisations reach ln B_s = %.3f and %d are unresolved (counted both ways): p_MC from (c+1)/(N+1) = %.4f to (c+m+1)/(N+1) = %.4f, '
          'quoted %.4f (the largest end); one-sided 95 %% upper limit with %d exceedances of %d: %.4f; real windows: %d of %d reach it, %d unresolved%s'
          % (c, N, obs, m, p_lo, p_hi, p_hi, c + m, N, ul, cr, len(real), mr, ('; repeats used: ' + ', '.join(repeats)) if repeats else ''), flush=True)
    print('NTSTAT_JSON ' + json.dumps(out), flush=True)
def _load(p):
    r = json.load(open(p)); c = r['posterior']['content']
    if CAL_TAG + '_' not in str(r.get('label', '')): refuse('%s is not a result of a run that fitted the calibration (no %s in its label %r)' % (p, CAL_TAG, r.get('label')))
    return r, c, float(np.max(c['log_likelihood']))
def scan_windows(mc_lo, mc_hi, flo):
    import math
    MT = 4.925490947641267e-06
    def dur(mc): return 2**math.ceil(math.log2(1.25*5/256*(MT*mc)**(-5/3)*(math.pi*flo)**(-8/3) + 2))
    def mc_at(T): return (((T - 2)/1.25/(5/256)/(math.pi*flo)**(-8/3))**(-3/5))/MT
    edges = [mc_lo]
    T = dur(mc_lo)
    while T > 1:
        T //= 2; m = mc_at(T)
        if m >= mc_hi: break
        if m > edges[-1]: edges.append(m)
    edges.append(mc_hi); W = []
    for k in range(len(edges) - 1):
        lo, hi = edges[k], edges[k + 1]; W.append((k + 1, lo, min(mc_hi, 1.02*hi) if k < len(edges) - 2 else hi, dur(lo)))
    return W
def cmd_windows(mc_lo, mc_hi, flo):
    for k, lo, hi, D in scan_windows(float(mc_lo), float(mc_hi), float(flo)): print('WINDOW %d %.5f %.5f %d' % (k, lo, hi, D))
S1_HYPS = ('BH 0.9', 'NS 0.5')
def stage1_complete(paths, what, windows=None):
    have = {}
    for p in paths:
        d = parse_label(json.load(open(p))['label']); have.setdefault(d['mc'], set()).add('%s %g' % (d['model'], d['chi']))
    miss = ['window %s: no usable %s run' % (w, ', '.join(sorted(set(S1_HYPS) - h))) for w, h in sorted(have.items()) if not set(S1_HYPS) <= h]
    wf = os.environ.get('EP_WINDOWS', '')
    if wf:
        listed = ['%.5f-%.5f' % (float(x.split()[2]), float(x.split()[3])) for x in open(wf) if x.startswith('WINDOW ')]
        miss += ['window %s: no usable run of either hypothesis' % w for w in listed if w not in have]
    if miss: refuse('%s needs both hypotheses (%s) in every first-stage window: %s; run the missing runs (or their replacements) and repeat this step' % (what, ' and '.join(S1_HYPS), '; '.join(miss)))
def cmd_valcheck(scan_out, params_file):
    J = next((json.loads(l[len('SCAN_JSON '):]) for l in open(scan_out) if l.startswith('SCAN_JSON ')), None)
    if J is None: refuse('%s holds no SCAN_JSON line (did the scan stop?)' % scan_out)
    P = json.load(open(params_file)); mc = float(P['params']['chirp_mass']); sel = [(float(x['EP_MC_LO']), float(x['EP_MC_HI'])) for x in J['selected']]; inside = [w for w in sel if w[0] <= mc <= w[1]]
    print('VALCHECK %s injection (detector-frame chirp mass %.6f): selected windows %s -> %s' % (P.get('model'), mc, sel, 'PASSED' if inside else 'FAILED: the first stage misses the injected signal'), flush=True)
    print('VALCHECK_JSON ' + json.dumps(dict(model=P.get('model'), chirp_mass=mc, selected=sel, containing=inside, passed=bool(inside))), flush=True)
    if not inside: raise SystemExit(1)
def cmd_scan(paths):
    paths = walk_usable(paths, 'the window selection')
    if not paths: refuse('no scan run passes the walk gate')
    stage1_complete(paths, 'the window selection')
    W = {}
    for p in paths:
        r, c, mx = _load(p); d = parse_label(r['label']); lo, hi = (float(x) for x in d['mc'].split('-')); mc = np.array(c['chirp_mass']); hyp = '%s %g' % (d['model'], d['chi'])
        W.setdefault((hyp, lo, hi), []).append(dict(file=os.path.basename(p), lo=lo, hi=hi, maxL=mx, median=float(np.median(mc)), p5=float(np.percentile(mc, 5)), p95=float(np.percentile(mc, 95))))
    R = []
    for (hyp, lo, hi), xs in W.items():
        b = max(xs, key=lambda x: x['maxL']); R.append(dict(b, hyp=hyp, seeds=len(xs), maxLs=sorted(x['maxL'] for x in xs)))
    R.sort(key=lambda x: (x['hyp'], x['lo'])); sel, seen, byhyp = [], set(), {}
    for hyp in sorted({x['hyp'] for x in R}):
        Rh = [x for x in R if x['hyp'] == hyp]; bh = max(x['maxL'] for x in Rh); byhyp[hyp] = ['%.5f-%.5f' % (x['lo'], x['hi']) for x in Rh if x['maxL'] >= bh - 1]
        for x in Rh:
            if x['maxL'] >= bh - 1 and (x['lo'], x['hi']) not in seen: seen.add((x['lo'], x['hi'])); sel.append(x)
    sel.sort(key=lambda x: x['lo']); best = max(x['maxL'] for x in R)
    for x in R: print('%s: window %.5f-%.5f, %d seed(s) with max lnL %s, window max lnL %.2f, chirp mass median %.6f, 5-95 %% %.6f-%.6f%s' % (x['file'], x['lo'], x['hi'], x['seeds'], ', '.join('%.2f' % v for v in x['maxLs']), x['maxL'], x['median'], x['p5'], x['p95'], '  SELECTED' if x in sel else ''))
    print('SCAN_JSON ' + json.dumps({'best_max_lnL': best, 'selected_by_hypothesis': byhyp, 'selected': [{'EP_MC_LO': '%.5f' % x['lo'], 'EP_MC_HI': '%.5f' % x['hi'], 'max_lnL': x['maxL'], 'median': x['median'], 'hypothesis': x['hyp']} for x in sel]}))
    if len(sel) > 1: print('PROTOCOL: more than one window lies within 1 of the best scan run: measure every selected window (step 1b)', flush=True)
def cmd_edge(paths):
    lo, hi = float(os.environ['EP_MC_LO']), float(os.environ['EP_MC_HI']); w = hi - lo; out = []
    paths = walk_usable(paths, 'the edge test')
    if not paths: refuse('no second-stage run passes the walk gate')
    for p in paths:
        r, c, mx = _load(p); mc = np.array(c['chirp_mass']); fl, fh = float(np.mean(mc < lo + 0.05*w)), float(np.mean(mc > hi - 0.05*w))
        out.append(dict(file=os.path.basename(p), low_edge_fraction=fl, high_edge_fraction=fh)); print('%s: fraction within 5 %% of the window width of the lower edge %.4f, of the upper edge %.4f' % (os.path.basename(p), fl, fh))
    widen = any(max(x['low_edge_fraction'], x['high_edge_fraction']) > 0.01 for x in out); c0 = (lo + hi)/2
    print('EDGE_JSON ' + json.dumps({'window': [lo, hi], 'runs': out, 'widen': widen, 'EP_MC_LO_WIDE': c0 - (hi - lo), 'EP_MC_HI_WIDE': c0 + (hi - lo)}))
    if widen: print('PROTOCOL: more than 1 % of a run lies near a window edge: double the window around its centre and repeat the second stage once', flush=True)
def cmd_window(paths):
    G = {}
    for p in paths:
        d = parse_label(json.load(open(p))['label']); G.setdefault('%s %g' % (d['model'], d['chi']), []).append(p)
    U = {h: walk_usable(ps, 'the window of %s' % h) for h, ps in sorted(G.items())}
    if not any(U.values()): refuse('no stage-1 run passes the walk gate')
    lack = [h for h in S1_HYPS if not U.get(h)]
    sf = os.environ.get('EP_SELECTED', '')
    if not sf: refuse('EP_SELECTED=<the scan output with its SCAN_JSON line> is required: the window step checks every selected window')
    SJ = next((json.loads(l[len('SCAN_JSON '):]) for l in open(sf) if l.startswith('SCAN_JSON ')), None)
    if SJ is None: refuse('%s holds no SCAN_JSON line' % sf)
    have = {}
    for h_, ps_ in U.items():
        for p_ in ps_: have.setdefault(parse_label(json.load(open(p_))['label'])['mc'], set()).add(h_)
    miss = ['window %s-%s: no usable %s run' % (x['EP_MC_LO'], x['EP_MC_HI'], h_) for x in SJ['selected'] for h_ in S1_HYPS if h_ not in have.get('%s-%s' % (x['EP_MC_LO'], x['EP_MC_HI']), set())]
    if miss: refuse('the window step needs usable runs of both hypotheses in every window the scan selected before it narrows the mass prior: %s; run replacement fits there and repeat this step' % '; '.join(miss))
    if lack: refuse('the window step needs usable stage-1 runs of both hypotheses (%s); missing or failing the walk gate: %s' % (' and '.join(S1_HYPS), ', '.join(lack)))
    if len(G) == 1: return _window_one(next(iter(U.values())))
    outs = {}
    for h, ps in sorted(U.items()):
        if ps: outs[h] = _window_one(ps, quiet=False, tag=h)
        else: outs[h] = dict(stage1_runs_used=0, seed_medians_agree=False, note='no run of this hypothesis passes the walk gate'); print('WINDOW %s %s' % (h, json.dumps(outs[h])), flush=True)
    U2 = [o for o in outs.values() if o['stage1_runs_used']]
    lo, hi = min(o['EP_MC_LO'] for o in U2), max(o['EP_MC_HI'] for o in U2); agree = all(o['seed_medians_agree'] and o['stage1_runs_used'] >= 2 for o in outs.values())
    print('WINDOW_JSON ' + json.dumps({'per_hypothesis': outs, 'seed_medians_agree': bool(agree), 'EP_MC_LO': lo, 'EP_MC_HI': hi, 'rule': 'union of the windows of the hypotheses'}))
    if not agree: print('PROTOCOL: the stage-1 runs of a hypothesis do not agree (or fewer than two are usable): run two more stage-1 seeds of that hypothesis and repeat this step', flush=True)
def _window_one(paths, quiet=True, tag=''):
    R = [(p,) + _load(p) for p in paths]; best = max(x[3] for x in R); use = [x for x in R if x[3] >= best - 1]
    for p, r, c, mx in R:
        mc = np.array(c['chirp_mass']); print('%s: max lnL %.2f, chirp mass median %.6f, 5-95 %% %.6f-%.6f%s' % (os.path.basename(p), mx, np.median(mc), *np.percentile(mc, [5, 95]), '' if mx >= best - 1 else '  DROPPED (max lnL more than 1 below the best run)'))
    mc = np.concatenate([np.array(x[2]['chirp_mass']) for x in use]); med = float(np.median(mc)); lo, hi = np.percentile(mc, [5, 95]); hw = max(0.02*med, 10*(hi - lo)/2)
    meds = [float(np.median(x[2]['chirp_mass'])) for x in use]; hws = [float(np.diff(np.percentile(x[2]['chirp_mass'], [5, 95]))[0]/2) for x in use]
    agree = (max(meds) - min(meds)) <= max(hws)
    out = {'stage1_runs_used': len(use), 'stage1_median': med, 'stage1_5_95': [float(lo), float(hi)], 'seed_medians_agree': bool(agree), 'EP_MC_LO': med - hw, 'EP_MC_HI': med + hw}
    if quiet:
        print('WINDOW_JSON ' + json.dumps(out))
        if not agree or len(use) < 2: print('PROTOCOL: the stage-1 runs do not agree (or fewer than two are usable): run two more stage-1 seeds and repeat this step', flush=True)
    else: print('WINDOW %s %s' % (tag, json.dumps(out)), flush=True)
    return out
def cmd_check(work, tag, rawdirs, paths):
    paths = walk_usable(paths, 'the stage-1 reference')
    if not paths: refuse('no stage-1 run passes the walk gate: no stage-1 reference')
    like, priors, label, R = build(rawdirs, work, tag, 'BH', 0.9); Rs = [_load(p) for p in paths]; r, c, mx = max(Rs, key=lambda x: x[2]); i = int(np.argmax(c['log_likelihood']))
    p = {k: float(c[k][i]) for k in priors.keys() if k in c}
    fill = {k: (0.0 if hasattr(priors[k], 'sigma') else float(priors[k].peak)) for k in priors.keys() if k.startswith('recalib_') and k not in p}
    p.update(fill); assert set(priors.keys()) <= set(p), sorted(set(priors.keys()) - set(p))
    ok = all(priors[k].minimum <= p[k] <= priors[k].maximum for k in ('chirp_mass', 'mass_ratio', 'luminosity_distance', 'geocent_time'))
    like.parameters.update(p); v = like.log_likelihood_ratio()
    print('CHECK_JSON ' + json.dumps({'stage1_max_lnL': mx, 'stage1_ml_sample': p, 'inside_stage2_prior': bool(ok), 'stage2_BH0.9_lnL_at_stage1_ml_sample': float(v), 'calibration_filled_with_zero': sorted(fill)}))
def parse_label(label):
    key = label.rsplit('_seed', 1)[0]; core, change = (key.rsplit('_chg-', 1) if '_chg-' in key else (key, None))
    m = next(x for x in ('NS', 'BH') if f'_{x}_chi' in core); tag, rest = core.split(f'_{m}_chi', 1)
    rest, mc = rest.rsplit('_mc', 1); dmax = 300.0
    if '_dmax' in rest: rest, dm = rest.rsplit('_dmax', 1); dmax = float(dm)
    nog = rest.endswith('_nogates'); rest = rest[:-len('_nogates')] if nog else rest; chi, _, table = rest.partition('_')
    sm = re.match(r'(\d+)_nl(\d+)(?:_id([0-9a-f]{12}))?$', label.rsplit('_seed', 1)[1]) if '_seed' in label else None
    return dict(key=key, tag=tag, model=m, chi=float(chi), table=table or None, gated=not nog, mc=mc, dmax=dmax, seed=(int(sm.group(1)) if sm else None),
                nlive=(int(sm.group(2)) if sm else None), run_id=(sm.group(3) if sm else None), change=change, base_key=core)
LIGHT_MSUN = 0.10
_ZTAB = {}
def light_share(path, ident=None, label=''):
    try: c = json.load(open(path))['posterior']['content']
    except (OSError, ValueError, KeyError, TypeError) as e: return None, 0, 0, 'no posterior content (%s)' % e
    need = ('chirp_mass', 'mass_ratio', 'luminosity_distance')
    if not all(k in c for k in need): return None, 0, 0, 'the posterior has no %s' % ', '.join(k for k in need if k not in c)
    import bilby
    st = (ident or {}).get('settings') or {}
    dmin = float(st['dmin']) if st.get('dmin') is not None else DMIN; dmax = float(st['dmax']) if st.get('dmax') is not None else float(parse_label(label)['dmax'])
    nodes = int((st.get('z_table') or {}).get('nodes') or (int(np.ceil(round((dmax - dmin)/0.1, 6))) + 1))
    if (dmin, dmax, nodes) not in _ZTAB: DL = np.linspace(dmin, dmax, nodes); _ZTAB[(dmin, dmax, nodes)] = (DL, np.asarray(bilby.gw.conversion.luminosity_distance_to_redshift(DL), float))
    DL, Z = _ZTAB[(dmin, dmax, nodes)]
    dl = np.asarray(c['luminosity_distance'], float); mc = np.asarray(c['chirp_mass'], float); q = np.asarray(c['mass_ratio'], float)
    if dl.size == 0 or not np.all(np.isfinite(dl)) or np.any(dl < DL[0]) or np.any(dl > DL[-1]): return None, 0, 0, 'a posterior distance lies outside the z(d_L) table [%g, %g] Mpc' % (dmin, dmax)
    m1, m2 = bilby.gw.conversion.chirp_mass_and_mass_ratio_to_component_masses(mc, q); s = np.minimum(m1, m2)/(1 + np.interp(dl, DL, Z)); nb = int(np.sum(s < LIGHT_MSUN))
    return nb/s.size, nb, int(s.size), 'z(d_L) table of %d nodes on [%g, %g] Mpc' % (nodes, dmin, dmax)
def light_report(H, info, FX=''):
    out = {}
    for k in sorted(H):
        if info[k]['model'] != 'NS': continue
        for x in H[k]:
            ident = None
            if x.get('config'):
                try: ident = json.load(open(x['config'])).get('identity')
                except (OSError, ValueError): ident = None
            sh, nb, n, note = light_share(x['path'], ident, x['label']); out[x['label']] = sh
            print('RESULT light-star share %s: posterior fraction with either source-frame component mass below %.2f Msun = %s; enters no verdict%s'
                  % (x['label'], LIGHT_MSUN, ('%.4f (%d of %d samples; %s)' % (sh, nb, n, note)) if sh is not None else 'not available (%s)' % note, FX), flush=True)
    return out
EC_PATH = 'evidence_combine.py'
EC_SHA256 = '1577924918ad1c80ce82d9b7876eeec75229c721af955bdaab05c18ee3a3a9bd'
KAPPA_SCALE = None
def _ec():
    import importlib.util
    name = os.path.basename(EC_PATH)[:-3]
    if name in sys.modules: EC = sys.modules[name]
    else:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), EC_PATH)
        spec = importlib.util.spec_from_file_location(name, p); EC = importlib.util.module_from_spec(spec); sys.modules[name] = EC; spec.loader.exec_module(EC)
    if EC.MODULE_SHA256 != EC_SHA256: raise SystemExit('ERROR: %s has sha256 %s, expected %s' % (EC.MODULE_FILE, EC.MODULE_SHA256, EC_SHA256))
    return EC
def combine(v):
    r = _ec().combine([x['lnZ'] for x in v], [x['err'] for x in v])
    return r['log_evidence'], r['error'], r['propagated_error'], r['scatter_lnZ_error'] or 0.0, r['scatter_Z_error'] or 0.0
def refuse(msg):
    print('REFUSED: ' + msg, flush=True); raise SystemExit(2)
DATA_KEYS = ('start', 'dur', 'trig', 'flo', 'fmax', 'fs', 'detectors', 'input_rate', 'decimation', 'transient_gates', 'cat2_gates', 'rolloff', 'highpass', 'psd_rule')
MAXMCMC = 5000000      # longest walk in proposed steps; the article has 500000 (HOW_THE_RULES_ARE_CARRIED_OUT.md, Section 1)
WALKS_START = 20000      # length of the first walks; the default of bilby is 100, and most walks of 100 steps accept no step
PRIOR_KEYS = ('notch_list', 'mc_lo', 'mc_hi', 'q_min', 'q_max', 'dmin', 'dmax', 'z_table', 'trig', 'time_prior', 'mass_prior', 'flo', 'fmax', 'fs', 'likelihood', 'sampler', 'sample', 'naccept', 'maxmcmc', 'walks', 'nlive',
              'check_point_delta_t')
def allow_cfg(recs, fixture_mode):
    return bool(fixture_mode)
def load_results(paths, fixture_mode=False):
    EC = _ec(); H, info, seen, grp = {}, {}, {}, {}
    if fixture_mode: print('FIXTURE MODE: config and noise-evidence checks skipped (saved fixtures without run artefacts); not a protocol decision', flush=True)
    if not paths: refuse('no result files')
    for p in paths:
        try: rec = EC.load_result(p)
        except (EC.EvidenceInputError, OSError) as e: refuse(str(e))
        if rec['sha256'] in seen: refuse('a result file is given twice (identical sha256): %s and %s' % (seen[rec['sha256']], p))
        seen[rec['sha256']] = p
        try: mx = float(np.max(json.load(open(p))['posterior']['content']['log_likelihood']))
        except (KeyError, TypeError, ValueError) as e: refuse('%s: no posterior log_likelihood (%s)' % (p, e))
        if not np.isfinite(mx): refuse('%s: non-finite largest log-likelihood' % p)
        lab = rec['label']
        try: d = parse_label(str(lab))
        except (StopIteration, ValueError, IndexError) as e: refuse('label %r of %s cannot be parsed (%s)' % (lab, p, e))
        if d['seed'] is None: refuse('label %r of %s has no _seed<S>_nl<N> suffix' % (lab, p))
        if rec['seed'] is not None and int(rec['seed']) != d['seed']: refuse('%s: sampler seed %s differs from the label seed %s' % (p, rec['seed'], d['seed']))
        rec.update(seed=d['seed'], maxL=mx, file=os.path.basename(p), lnZ=rec['log_evidence'], err=rec['log_evidence_err'])
        if not fixture_mode:
            if rec['log_noise_evidence'] is None: refuse('%s: no log_noise_evidence' % p)
            if rec['config'] is None: refuse('%s: config file %s_config.json missing' % (p, lab))
            cfg = json.load(open(rec['config'])); ident = cfg.get('identity') or {}; rid = hashlib.sha256(_canon(ident).encode()).hexdigest()[:12]
            if ident.get('schema') != CAL_SCHEMA: refuse('%s: config %s was not written by event_protocol (identity schema %r; runs of earlier versions do not fit the calibration)' % (p, rec['config'], ident.get('schema')))
            if cfg.get('label') != lab or cfg.get('run_id') != rid or d['run_id'] != rid: refuse('%s: config %s does not belong to this result (label or run ID)' % (p, rec['config']))
            if cfg.get('repeat_key') != repeat_key_of(ident): refuse('%s: repeat key of %s does not match its identity' % (p, rec['config']))
            st, inp = ident['settings'], ident['inputs']
            if int(st.get('seed', -1)) != d['seed']: refuse('%s: config seed %s differs from the label seed %s' % (p, st.get('seed'), d['seed']))
            if st.get('model') == 'NS' and inp.get('table_sha256') != TABLE_NUC_SHA256: refuse('%s: NS table is not the expected nucleonic table' % p)
            rec['data'] = _canon(dict({k: st.get(k) for k in DATA_KEYS}, psd_sha256=inp.get('psd_sha256'), strain_sha256=inp.get('strain_sha256')))
            cal = st.get('calibration')
            if not (isinstance(cal, dict) and cal.get('sampled') is True): refuse('%s: the run did not fit the calibration uncertainty (no calibration settings in %s)' % (p, rec['config']))
            if cal.get('boundary') != 'none' or not (isinstance(st.get('maxmcmc'), int) and st['maxmcmc'] >= 100000):
                refuse('%s: a run of r14 or older (calibration boundary %r, longest walk %r): the paper needs r15 runs (the runs of this analysis have no boundary and a walk limit of %d)' % (p, cal.get('boundary'), st.get('maxmcmc'), MAXMCMC))
            rec['prior'] = _canon(dict({k: st.get(k) for k in PRIOR_KEYS}, calibration=cal, calibration_envelope_sha256=inp.get('calibration_envelope_sha256')))
        info[d['key']] = d; H.setdefault(d['key'], []).append(rec); grp.setdefault((d['tag'], d['gated'], d['change']), []).append(rec)
    for k, v in H.items():
        try: EC.combine_records(v, allow_missing_config=allow_cfg(v, fixture_mode), allow_missing_seed=False)
        except EC.EvidenceInputError as e: refuse('hypothesis %s: %s' % (k, e))
    if not fixture_mode:
        for g, v in grp.items():
            if all(x.get('data_key') for x in v): continue
            nz = [x['log_noise_evidence'] for x in v]
            if max(nz) - min(nz) > 1e-6: refuse('inconsistent data in %s: noise evidences differ (%s)' % (g, sorted({round(x, 6) for x in nz})))
            if len({x['data'] for x in v}) != 1: refuse('inconsistent data in %s: data identities differ between results (segment, gates, spectra or strain)' % (g,))
    return H, info
def classify(lb, s):
    if lb - 2*s > 3: return 'strong for the first'
    if lb + 2*s < -3: return 'strong for the second'
    if (lb - 2*s <= 3 <= lb + 2*s) or (lb - 2*s <= -3 <= lb + 2*s): return MARGINAL_ADD
    return 'inconclusive'
EXTRA_SEEDS, MAX_RUNS = (2003, 2004), 4
MARGINAL_ADD = 'marginal (add the extra seeds 2003 and 2004 once per hypothesis, to four runs; if it remains, report marginal)'
MARGINAL_FINAL = 'marginal (reported as marginal: the extra seeds were added once)'
def extras_added(recs):
    return any(x.get('seed') is not None and int(x['seed']) in EXTRA_SEEDS for x in recs)
def check_max_runs(H, refuse_fn=None):
    for k, v in sorted(H.items()):
        if len(v) > MAX_RUNS: (refuse_fn or refuse)('hypothesis %s has %d runs: the extra seeds are added once, to four runs per hypothesis' % (k, len(v)))
def pair_bf(H, a, b, fixture_mode=False):
    EC = _ec()
    try: pr = EC.pair_records(H[a], H[b], allow_missing_config=allow_cfg(H[a] + H[b], fixture_mode), allow_missing_seed=False)
    except EC.EvidenceInputError as e: refuse('pair %s / %s: %s' % (a, b, e))
    if not fixture_mode:
        for what, key in (('data identity', 'data'), ('common prior', 'prior')):
            if len({r[key] for r in H[a] + H[b]}) != 1:
                ra, rb = json.loads(H[a][0][key]), json.loads(H[b][0][key])
                refuse('pair %s / %s: second guard (r7): the %s differs (%s)' % (a, b, what, ', '.join(('%s differs at %s' % (k, ', '.join(_diff(ra.get(k), rb.get(k))[:6]))) if isinstance(ra.get(k), dict) and isinstance(rb.get(k), dict)
                       else '%s %r vs %r' % (k, ra.get(k), rb.get(k)) for k in sorted(set(ra) | set(rb)) if ra.get(k) != rb.get(k)) or 'within a group'))
    return pr['ln_BF_A_over_B'], pr['error']
def hypothesis_status_full(v, c):
    st = _ec().unresolved_status(v, c)
    for x in v:
        if abs(st['max_log_likelihood'][str(x['label'])] - x['maxL']) > 1e-9: refuse('%s: the largest log-likelihood differs between two reads' % x['file'])
    return st
def hypothesis_status(v, c):
    st = hypothesis_status_full(v, c); return st['unresolved'], st['reasons']
UNRES_ACTION = 'add the extra seeds 2003 and 2004 once (four runs); if it remains, every verdict that uses this hypothesis is inconclusive'
UNRES_ACTION_DONE = 'the extra seeds were added once: every verdict that uses this hypothesis is inconclusive'
def cmd_decide(paths, ref=None, fixture_mode=False, refgiven=False):
    if not fixture_mode: paths = walk_usable(paths, 'this decision')
    chg = [p for p in paths if parse_label(json.load(open(p))['label'])['change']]
    if chg: print('NOT USED HERE (%d run(s) repeated with the change of a check; they enter only the final decision): %s' % (len(chg), ', '.join(os.path.basename(p) for p in chg[:4])), flush=True); paths = [p for p in paths if p not in chg]
    if not paths: refuse('no result left for this decision')
    H, info = load_results(paths, fixture_mode); EC = _ec(); S = {}; NV = set(); FX = ' [FIXTURE MODE]' if fixture_mode else ''
    H_KEYS0 = set(H)
    for k in sorted(list(H)):
        v = H[k]; note = ''
        if refgiven and ref is None and info[k]['model'] == 'BH' and info[k]['chi'] == 0.9: NV.add(k); note += '  NOT VALID: stage-1 reference missing (the outcome is inconclusive)'
        if ref is not None and info[k]['model'] == 'BH' and info[k]['chi'] == 0.9:
            bad = [x for x in v if x['maxL'] < ref - 1]; good = [x for x in v if x['maxL'] >= ref - 1]
            if bad: note += '  runs below the stage-1 reference %.2f minus 1 (replace each by a run with a new seed, at most twice): %s' % (ref, ', '.join(str(x['label']) for x in bad))
            if not good:
                H.pop(k); NV.add(k)
                note += '  (0 valid runs)  NOT VALID: fewer than two runs reach the stage-1 reference minus 1 (if the replacements fail too, the outcome is inconclusive)'
                print('%-100s repeats 0  ln Z_j none  combined n/a  max lnL none  FLAGS: none%s%s' % (k, note, FX))
                continue
            if len(good) < 2: NV.add(k); note += '  NOT VALID: fewer than two runs reach the stage-1 reference minus 1 (if the replacements fail too, the outcome is inconclusive)'
            if bad: v = good; H[k] = good; note += '  (combined from the %d valid runs only)' % len(v)
        c = EC.combine_records(v, allow_missing_config=allow_cfg(v, fixture_mode), allow_missing_seed=False); st = hypothesis_status_full(v, c); unres, why = st['unresolved'], st['reasons']
        if len(v) > MAX_RUNS: refuse('hypothesis %s has %d runs: the extra seeds are added once, to four runs per hypothesis' % (k, len(v)))
        if unres: note += '  UNRESOLVED (%s): %s' % ('; '.join(why), UNRES_ACTION_DONE if extras_added(v) else UNRES_ACTION)
        elif st['unresolved_without_weight_condition']: note += '  [information, enters no verdict: unresolved without the weight condition of Sec. II D: %s]' % '; '.join(st['reasons_without_weight_condition'])
        if len(v) < 2: note += '  FEWER THAN TWO RUNS: every verdict that uses this hypothesis is inconclusive until its second seed is run'
        S[k] = (c['log_evidence'], c['error'], unres, why, len(v))
        print('%-100s repeats %d  ln Z_j %s  combined %.3f +- %.3f (propagated %.3f, ln Z scatter %s, s_Z %s; quoted %s)  max lnL %s  FLAGS: %s%s%s' % (k, len(v), ' '.join('%.3f' % x['lnZ'] for x in v),
              c['log_evidence'], c['error'], c['propagated_error'], '%.3f' % c['scatter_lnZ_error'] if len(v) > 1 else 'n/a', '%.3f' % c['scatter_Z_error'] if len(v) > 1 else 'n/a',
              c['quoted'], ' '.join('%.2f' % x['maxL'] for x in v), ('; '.join(c['flags']) if c['flags'] else 'none'), note, FX))
    NOB9 = bool(refgiven) and not any(info[k]['model'] == 'BH' and info[k]['chi'] == 0.9 for k in H_KEYS0)
    if NOB9: print('NOT VALID: no PBH |chi| <= 0.9 second-stage result among these results (the outcome is inconclusive)%s' % FX)
    light_report(H, info, FX)
    def same(a, b): return all(info[a][x] == info[b][x] for x in ('tag', 'gated', 'mc', 'dmax'))
    def verdict(a, b, lb, e, first, second):
        if NV or NOB9: return 'inconclusive (the second stage did not reach the best point of the first stage)'
        if S[a][4] < 2 or S[b][4] < 2: return 'inconclusive (fewer than two runs: %s)' % ', '.join(x for x in (a, b) if S[x][4] < 2)
        if S[a][2] or S[b][2]: return 'inconclusive (unresolved hypothesis: %s)' % '; '.join(['%s: %s' % (x, ', '.join(S[x][3])) for x in (a, b) if S[x][2]])
        v_ = classify(lb, e)
        if v_ == MARGINAL_ADD and extras_added(H[a]) and extras_added(H[b]): v_ = MARGINAL_FINAL
        return v_.replace('the first', first).replace('the second', second)
    print('\nBayes factors (full prior; combined evidences of %s; strong = ln B beyond 3 with its +-2 s numerical interval)%s:' % (os.path.basename(EC_PATH), FX))
    for nk in [k for k in S if info[k]['model'] == 'NS']:
        for bk in [k for k in S if info[k]['model'] == 'BH' and info[k]['chi'] == 0.05 and same(k, nk)]:
            lb, e = pair_bf(H, nk, bk, fixture_mode); what = 'decisive pair' if info[nk]['chi'] == 0.05 else 'young neutron stars'
            print('  [%s, %s] ln B(%s / %s) = %+.2f +- %.2f -> %s%s' % (what, 'gated' if info[nk]['gated'] else 'ungated', nk, bk, lb, e, verdict(nk, bk, lb, e, 'neutron stars', 'black holes'), FX))
    for b9 in [k for k in S if info[k]['model'] == 'BH' and info[k]['chi'] == 0.9]:
        low = [k for k in S if same(k, b9) and info[k]['chi'] == 0.05 and (info[k]['model'] == 'BH' or (info[k]['table'] or '').startswith('nuc'))]
        vals = [(k,) + pair_bf(H, b9, k, fixture_mode) for k in low]
        for k, lb, e in vals: print('  [spin test, %s] ln B(%s / %s) = %+.2f +- %.2f -> %s%s' % ('gated' if info[b9]['gated'] else 'ungated', b9, k, lb, e, verdict(b9, k, lb, e, 'the first', 'the second'), FX))
        for k, lb, e in vals: print('SPINSTAT_JSON ' + json.dumps(dict(gate_setting=('gated' if info[b9]['gated'] else 'ungated'), high_spin=b9, low_spin=k, ln_b=float(lb), error=float(e))))
        if len(vals) == 2 and b9 not in NV and all(lb - 2*e > 3 and not (S[b9][2] or S[k][2]) and min(S[b9][4], S[k][4]) >= 2 for k, lb, e in vals):
            print('  -> spin preference over both low-spin hypotheses: run the noise test before interpreting it%s' % FX)
    if NV or NOB9: print('  -> the second stage did not reach the best point of the first stage: every verdict above is inconclusive (Appendix of the paper)%s' % FX)
if __name__ == '__main__':
    c = sys.argv[1] if len(sys.argv) > 1 else ''; a = sys.argv[2:]
    if c == 'prepare': cmd_prepare(*a[:6])
    elif c == 'pe':
        rest = a[9:]; mode = rest[-1] if rest and rest[-1] in ('test', 'id') else None; rest = rest[:-1] if mode else rest
        if len(rest) > 1: raise SystemExit('pe: unexpected arguments %r' % rest)
        cmd_pe(*a[:9], table=(rest[0] if rest and rest[0] not in ('-', '') else None), mode=mode)
    elif c == 'dmax': cmd_dmax(*a[:3], *a[3:5])
    elif c == 'mlpoint': cmd_mlpoint(a[0], a[1], a[2], a[3], a[4:], nstart=int(os.environ.get('EP_MLPOINT_NSTART', 40)))
    elif c == 'ntwindows': cmd_ntwindows(*a[:4])
    elif c == 'ntstat':
        fx = '--fixture-mode' in a; a = [x for x in a if x != '--fixture-mode']; cmd_ntstat(a[0], a[1:], fixture_mode=fx)
    elif c == 'ntrepeats': cmd_ntrepeats(a)
    elif c == 'valcheck': cmd_valcheck(a[0], a[1])
    elif c == 'windows': cmd_windows(*a[:3])
    elif c == 'scan': cmd_scan(a)
    elif c == 'window': cmd_window(a)
    elif c == 'edge': cmd_edge(a)
    elif c == 'check': cmd_check(a[0], a[1], a[2], a[3:])
    elif c == 'decide':
        fx = '--fixture-mode' in a; a = [x for x in a if x != '--fixture-mode']
        rg = bool(a) and a[0].startswith('EP_REF='); rv = a[0].split('=', 1)[1].strip() if rg else ''
        try: ref = float(rv) if rv else None
        except ValueError: refuse('EP_REF=%r is not a number' % rv)
        cmd_decide(a[1:] if rg else a, ref, fixture_mode=fx, refgiven=rg)
    else: raise SystemExit(__doc__)
