"""Equation-of-state prior for bilby: tidal deformabilities from a table of equations of state.

A sampled parameter eos_index (uniform over the rows of the table, each row repeated by its multiplicity) selects one
equation of state; Lambda_1 and Lambda_2 then follow from the source-frame component masses through the Lambda(M)
curve of that row (interpolated linearly in ln Lambda). Masses outside the mass range of the row give NaN and the flag
eos_ok = 0, so that a prior constraint removes them. The black-hole hypotheses do not use the table.
make_conversion and make_constraint_conversion return the conversion functions for bilby's waveform generator and
prior; add_lambdas_to_posterior adds Lambda_1 and Lambda_2 to a posterior.
Used by the S251112cm plan, the SSM200308 analysis, its noise test and the simulations, with the table
tables/lambda_table_nucleonic_stdcrust.npz.
Run 'python eos_indexed.py TABLE.npz' for a summary of a table and an example conversion.
"""
import numpy as np, bilby
from bilby.gw.conversion import (convert_to_lal_binary_neutron_star_parameters, generate_all_bns_parameters, luminosity_distance_to_redshift,
                                 chirp_mass_and_mass_ratio_to_component_masses)
class EOSTable:
    def __init__(self, path):
        d = np.load(path); self.M = d['M']; L = d['Lambda']; mult = d['multiplicity'] if 'multiplicity' in d.files else np.ones(len(L), int)
        ok = np.isfinite(L).sum(axis=1) > 10
        self.kept = np.where(ok)[0]; self.R = d['R_km'][ok] if 'R_km' in d.files else None
        self.L = L[ok]; self.mmax = np.array([self.M[np.isfinite(r)].max() for r in self.L]); self.mlow = np.array([self.M[np.isfinite(r)].min() for r in self.L])
        self.rows = np.repeat(np.arange(len(self.L)), mult[ok])
        self.logL = np.log(np.where(np.isfinite(self.L) & (self.L > 0), self.L, np.nan))
    def n(self): return len(self.rows)
    def lam(self, idx, m):
        r = self.rows[int(np.clip(np.floor(idx), 0, len(self.rows) - 1))]
        if not (self.mlow[r] <= m <= self.mmax[r]): return np.nan
        return float(np.exp(np.interp(m, self.M, self.logL[r])))
def source_masses(p):
    m1, m2 = chirp_mass_and_mass_ratio_to_component_masses(p['chirp_mass'], p['mass_ratio'])
    z = luminosity_distance_to_redshift(p['luminosity_distance']); return m1/(1 + z), m2/(1 + z)
def make_conversion(table):
    def conv(parameters):
        p = dict(parameters)
        if 'eos_index' in p and 'chirp_mass' in p:
            m1, m2 = source_masses(p)
            l1, l2 = table.lam(p['eos_index'], m1), table.lam(p['eos_index'], m2)
            p['lambda_1'] = l1 if np.isfinite(l1) else 0.0; p['lambda_2'] = l2 if np.isfinite(l2) else 0.0
            p['eos_ok'] = float(np.isfinite(l1) and np.isfinite(l2))
        return convert_to_lal_binary_neutron_star_parameters(p)
    return conv
def make_constraint_conversion(table):
    def cc(parameters):
        p = dict(parameters)
        if 'eos_index' in p:
            out = np.zeros(np.size(p['eos_index']))
            idx = np.atleast_1d(p['eos_index']); cm = np.atleast_1d(p['chirp_mass']); q = np.atleast_1d(p['mass_ratio']); dl = np.atleast_1d(p['luminosity_distance'])
            for j in range(len(idx)):
                m1, m2 = source_masses(dict(chirp_mass=cm[j], mass_ratio=q[j], luminosity_distance=dl[j]))
                out[j] = float(np.isfinite(table.lam(idx[j], m1)) and np.isfinite(table.lam(idx[j], m2)))
            p['eos_ok'] = out if np.size(p['eos_index']) > 1 else out[0]
        return p
    return cc
def add_lambdas_to_posterior(posterior, table):
    l1 = []; l2 = []
    for j in range(len(posterior)):
        m1, m2 = source_masses(dict(chirp_mass=posterior['chirp_mass'].iloc[j], mass_ratio=posterior['mass_ratio'].iloc[j], luminosity_distance=posterior['luminosity_distance'].iloc[j]))
        l1.append(table.lam(posterior['eos_index'].iloc[j], m1)); l2.append(table.lam(posterior['eos_index'].iloc[j], m2))
    posterior['lambda_1'] = l1; posterior['lambda_2'] = l2; return posterior
if __name__ == '__main__':
    import sys
    T = EOSTable(sys.argv[1]); print('rows', len(T.L), 'expanded', T.n(), 'M_max range', round(T.mmax.min(), 3), round(T.mmax.max(), 3), 'M_low range', round(T.mlow.min(), 3), round(T.mlow.max(), 3))
    conv = make_conversion(T)
    p = dict(chirp_mass=1.1975, mass_ratio=0.85, luminosity_distance=40.0, eos_index=0.5*T.n(), chi_1=0.0, chi_2=0.0, theta_jn=0.4, psi=0, phase=0, ra=3.446, dec=-0.408, geocent_time=0.)
    cp, added = conv(p); print('GW170817-like: m1,m2 source', [round(x, 3) for x in source_masses(p)], 'lambda_1,2', round(cp['lambda_1'], 1), round(cp['lambda_2'], 1), 'eos_ok', cp.get('eos_ok'))
    lt = [ (lambda c: bilby.gw.conversion.lambda_1_lambda_2_to_lambda_tilde(c['lambda_1'], c['lambda_2'], *source_masses(p)))(conv(dict(p, eos_index=k))[0]) for k in np.linspace(0, T.n() - 1, 400)]
    print('implied Lambda-tilde prior (GW170817 masses) 5/50/95:', np.round(np.percentile(lt, [5, 50, 95]), 1))
