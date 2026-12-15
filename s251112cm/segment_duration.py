"""Segment duration of the S251112cm plan.

D is the smallest power of two with D >= 1.25 tau + 2 s, where tau is the leading-order time that a signal of
detector-frame chirp mass MC_LO spends above F_LOW: tau = (5/256) (G Mc/c^3)^(-5/3) (pi f)^(-8/3). If that D exceeds
DMAX (default 4096 s), the lower frequency is raised to the smallest multiple of 0.5 Hz for which
1.25 tau + 2 s <= DMAX, and D = DMAX. The segment ends 2 s after the trigger.
Usage: python segment_duration.py MC_LO F_LOW [DMAX]
Prints a summary line and SEGMENT_JSON {"duration": D, "f_low": f}.
"""
import sys, math, json
MTSUN = 4.925490947641267e-06
mc, f0 = float(sys.argv[1]), float(sys.argv[2]); dmax = int(sys.argv[3]) if len(sys.argv) > 3 else 4096
tau = lambda f: 5/256*(MTSUN*mc)**(-5/3)*(math.pi*f)**(-8/3)
f = f0; D = 2**math.ceil(math.log2(1.25*tau(f) + 2))
if D > dmax:
    f = math.ceil(2*f0)/2
    while 1.25*tau(f) + 2 > dmax: f += 0.5
    D = dmax
print('Mc %.5f, f_low %.1f Hz: tau %.1f s, 1.25 tau + 2 = %.1f s -> duration %d s%s' % (mc, f, tau(f), 1.25*tau(f) + 2, D, ' (f_low raised from %.1f Hz, the analysis plan)' % f0 if f != f0 else ''))
print('SEGMENT_JSON ' + json.dumps({'duration': D, 'f_low': f}))
