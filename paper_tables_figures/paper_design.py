"""The design of the paper's tables and figures (binaries, rows, columns, labels), shared by the programs that write Table IV, Table V, Figure 1 and Figure 2.
"""
import hashlib, json, math, os, re, sys

KIND = 'paper_design_record_v1'
SIGNALS = ('NS', 'PBH')
COLLECTORS = {'collect_results_for_restricted_prior.py': '3071a89501f09fb41b41fcf269d108cc2d4455dd44dd27099ae82a86cefdd27d', 'collect_results.py': '8f42c4e98536ca0f0cbab0c1b2ab285a9a17d250cbe18c85f327de98292f800f'}
MBREP = dict(run_id='656dcec0d9cb', replaces='72ffc16b0f82', partner_run_id='2332d041a691', replacement_record_sha256='c97ebefbbd2d63fb6d12d60620c2915dde6fb4f1e10ccded55450c3d8011becb',
             pair='0.5+0.3', signal='PBH', seed=3, hypothesis='NSlow[nuc]')


class DesignError(Exception):
    pass


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def _no_constant(name):
    raise DesignError('the record holds %s; only finite numbers are allowed' % name)


def _num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _int_list(x, what):
    if not isinstance(x, list) or not x:
        raise DesignError('%s: a non-empty list of integers is needed, found %r' % (what, x))
    for v in x:
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise DesignError('%s: %r is not a positive integer' % (what, v))
    rep = sorted({v for v in x if x.count(v) > 1})
    if rep:
        raise DesignError('%s: repeated value(s) %s' % (what, rep))
    if x != sorted(x):
        raise DesignError('%s: not in ascending order: %s' % (what, x))
    return list(x)


def parse_spec(spec):
    out = []
    for part in str(spec).split(','):
        m = re.fullmatch(r'(\d+)(?:-(\d+))?', part.strip())
        if not m:
            raise DesignError('bad seed item %r in %r' % (part, spec))
        a = int(m.group(1)); b = int(m.group(2)) if m.group(2) else a
        if a < 1 or b < a:
            raise DesignError('bad seed range %r in %r (seeds start at 1, ranges ascend)' % (part, spec))
        out += list(range(a, b + 1))
    if len(set(out)) != len(out):
        raise DesignError('repeated seeds in %r' % spec)
    return out


def spec_of(seeds):
    parts, i = [], 0
    while i < len(seeds):
        j = i
        while j + 1 < len(seeds) and seeds[j + 1] == seeds[j] + 1:
            j += 1
        parts.append(str(seeds[i]) if i == j else '%d-%d' % (seeds[i], seeds[j]))
        i = j + 1
    return ','.join(parts)


def _unique_object(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise DesignError('duplicate JSON field: %s' % k)
        d[k] = v
    return d


def read_json(raw):
    try:
        return json.loads(raw, object_pairs_hook=_unique_object, parse_constant=_no_constant)
    except (ValueError, UnicodeError) as e:
        raise DesignError('invalid JSON: %s' % e)


def read_tidy(path):
    return read_json(open(path, 'rb').read())


def _finite_tree(x, name):
    if isinstance(x, float) and not math.isfinite(x):
        raise DesignError('%s is not finite' % name)
    if isinstance(x, dict):
        for k, v in x.items():
            _finite_tree(v, name + '.' + str(k))
    elif isinstance(x, list):
        for k, v in enumerate(x):
            _finite_tree(v, '%s[%d]' % (name, k))


def _require_number(x, name, low=None, high=None):
    if not _num(x) or (low is not None and x < low) or (high is not None and x > high):
        raise DesignError('%s is missing, invalid or outside its allowed range: %r' % (name, x))
    return x


def _same_number(x, y, name):
    _require_number(x, name)
    if not math.isclose(x, y, rel_tol=1e-10, abs_tol=1e-10):
        raise DesignError('%s = %r, expected %r from the values' % (name, x, y))


def _count(x, name, n):
    if type(x) is not int or not 0 <= x <= n:
        raise DesignError('%s must be an integer between 0 and %d' % (name, n))
    return x


def _models(x, name):
    if not isinstance(x, list) or not x or any(not isinstance(m, str) or not m for m in x) or len(set(x)) != len(x):
        raise DesignError('%s must contain distinct model names' % name)
    return x


def _check_record_models(D):
    _finite_tree(D, 'record')
    nt = D['noise_test']; ob = nt['observed_runs']
    models = _models(nt.get('models'), 'noise-test models')
    observed = _models(ob.get('models'), 'observed models')
    if observed != models or len(models) != 2:
        raise DesignError('the same ordered pair of models is required for the noise test and observed comparison')
    if type(ob['count']) is not int:
        raise DesignError('observed count must be an integer')


def _binomial_upper(k, n, alpha):
    if k == n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(70):
        p = (lo + hi)/2
        cdf = math.fsum(math.comb(n, j)*p**j*(1-p)**(n-j) for j in range(k+1))
        if cdf > alpha:
            lo = p
        else:
            hi = p
    return (lo + hi)/2


def _check_map_numbers(rows, need_restricted):
    import statistics
    for r in rows:
        name = '%g+%g %s' % (r['m1'], r['m2'], r['signal'])
        if not isinstance(r.get('pair'), str) or r['pair'].replace(' ', '') != '%g+%g' % (r['m1'], r['m2']):
            raise DesignError('%s: mass-pair label differs from the numeric masses' % name)
        _finite_tree({k:v for k,v in r.items() if need_restricted or k not in ('restricted', 'restricted_all')}, name)
        n, v, z = r['n'], r['values'], r['noise_free']
        if type(n) is not int or n < 2:
            raise DesignError('%s: at least two values are needed for the sample standard deviation' % name)
        e = r.get('value_errors')
        if not isinstance(e, list) or len(e) != n:
            raise DesignError('%s: an error is required for every value' % name)
        for x in e:
            _require_number(x, name + ' value error', 0)
        uz = _require_number(r.get('noise_free_err'), name + ' noise-free error', 0)
        sd = statistics.stdev(v)
        expected = dict(median=statistics.median(v), shift=math.fsum(x-z for x in v)/n,
                        shift_err=math.hypot(sd/math.sqrt(n), uz), shift_sd=sd,
                        shift_err_without_u_zero=sd/math.sqrt(n), min=min(v))
        for k, value in expected.items():
            _same_number(r.get(k), value, name + ' ' + k)
        counts = dict(strong=sum(x > 3 for x in v), below_zero=sum(x < 0 for x in v),
                      below_noise_free=sum(x < z for x in v), strong_other=sum(x < -3 for x in v))
        for k, value in counts.items():
            if _count(r.get(k), name + ' ' + k, n) != value:
                raise DesignError('%s: %s disagrees with the values' % (name, k))
        for field, count in [('strong_ci', counts['strong']), ('wrong_sign_ci', counts['below_zero'])]:
            ci = r.get(field)
            if not isinstance(ci, list) or len(ci) != 2:
                raise DesignError('%s: %s is missing' % (name, field))
            bounds = [0.0 if count == 0 else 1-_binomial_upper(n-count,n,0.025), _binomial_upper(count,n,0.025)]
            for value, want in zip(ci, bounds):
                _same_number(value, want, name + ' ' + field)


def _restricted_rows(S, D):
    rows = S.get('rows')
    if not isinstance(rows, list):
        raise DesignError('restricted summary has no rows')
    result = {}
    for r in rows:
        if not isinstance(r, dict):
            raise DesignError('invalid restricted row')
        key = (str(r.get('pair', '')).replace(' ', ''), r.get('signal'))
        if key in result:
            raise DesignError('duplicate restricted row %s' % (key,))
        result[key] = r
    want = {('%g+%g' % (r['m1'],r['m2']), r['signal']) for r in D['noise_maps']['rows']}
    if set(result) != want:
        raise DesignError('restricted row set differs from the design record')
    return result


def _check_restricted(T, D, rows):
    inp = T.get('inputs') or {}; path = inp.get('restricted_summary')
    if not isinstance(path,str) or not os.path.isfile(path):
        raise DesignError('restricted summary is missing')
    raw = open(path,'rb').read()
    if sha256_bytes(raw) != inp.get('restricted_summary_sha256'):
        raise DesignError('restricted summary checksum differs')
    summary = _restricted_rows(read_json(raw), D)
    for r in rows:
        key = (r['pair'].replace(' ', ''),r['signal']); q = summary[key]
        ws = sorted(r['seeds'])
        if q.get('seeds_used') != ws or q.get('seeds_expected') not in (ws, D['_seeds']):
            raise DesignError('restricted %s: seeds_used %r, seeds_expected %r; the row counts %s (record %s)' % (key, q.get('seeds_used'), q.get('seeds_expected'), ws, D['_seeds']))
        th = (q.get('th') or {}).get('6')
        if q.get('complete') is not True or not isinstance(th,dict) or th.get('complete') is not True or th.get('n') != len(ws):
            raise DesignError('restricted row incomplete: %s' % (key,))
        if q.get('missing_seeds') or th.get('missing_seeds') or th.get('undefined_seeds'):
            raise DesignError('restricted row has missing or undefined seeds: %s' % (key,))
        for a,b in [('mean','mean_delta'),('err','err_mean')]:
            _same_number(r['restricted'].get(a), _require_number(th.get(b),str(key)+' '+b),str(key)+' restricted '+a)


def _check_nt_details(T, D):
    nt = T['noise_test']; record = D['noise_test']; ob = record['observed_runs']; st = nt['statistic']
    _finite_tree(nt, 'noise_test')
    if nt.get('likelihood') != ob['likelihood']:
        raise DesignError('noise-test likelihood differs from the record')
    runs = T.get('runs')
    if not isinstance(runs, list) or any(not isinstance(r,dict) for r in runs):
        raise DesignError('per-run records are required')
    expected = {('gauss',s,m) for s in record['gaussian_seeds'] for m in record['models']}
    expected |= {('real',w,m) for w in record['real_windows_gps'] for m in record['models']}
    if record['zero_noise_pair']:
        expected |= {('zero',0,m) for m in record['models']}
    want_observed = {(m,s) for m in ob['models'] for s in ob['sampler_seeds']}
    seen, seen_observed, files, ids, observed_files = set(),set(),set(),set(),set()
    for r in runs:
        if r.get('kind') not in ('noise test','observed RB'):
            continue
        if r.get('likelihood') != ob['likelihood']:
            raise DesignError('per-run likelihood differs from the record')
        f, rid = r.get('result'), r.get('run_id')
        if not isinstance(f,str) or not f or not isinstance(rid,str) or not rid or f in files or rid in ids:
            raise DesignError('missing or duplicated result/run identity')
        files.add(f); ids.add(rid)
        _require_number(r.get('lnZ'),'per-run ln Z')
        _require_number(r.get('lnZ_err'),'per-run ln Z error',0)
        if r['kind'] == 'observed RB':
            seed = r.get('sampler_seed')
            if type(seed) is not int:
                raise DesignError('observed sampler seed must be an integer')
            key = (r.get('hypothesis'),seed)
            if key in seen_observed or key not in want_observed:
                raise DesignError('duplicated or unexpected observed model/seed: %s' % (key,))
            if r.get('gating') != 'gated' or r.get('realisation') is not None:
                raise DesignError('observed comparison is not the gated on-source data')
            seen_observed.add(key); observed_files.add(f)
        else:
            real = r.get('realisation')
            if not isinstance(real,list) or len(real)!=2 or type(real[1]) is not int:
                raise DesignError('invalid per-run realisation')
            key = (real[0],real[1],r.get('hypothesis'))
            if key in seen or key not in expected:
                raise DesignError('duplicated or unexpected noise-test model/realisation: %s' % (key,))
            seen.add(key)
    if seen != expected or seen_observed != want_observed:
        raise DesignError('required noise-test or observed model/seed records are missing')
    observed = nt['obs_RB']; listed = observed.get('files')
    if not isinstance(listed,list) or len(listed)!=len(observed_files) or set(listed)!=observed_files:
        raise DesignError('observed evidence files differ from the selected runs')
    _require_number(observed.get('err'),'observed error',0)
    if st.get('observed_RB') != observed:
        raise DesignError('observed evidence in the statistic differs from the selected evidence')
    for d in (nt['gauss'],nt['real']):
        for key,value in d.items():
            _require_number(value[1],str(key)+' error',0)
    if nt.get('zero') != nt['gauss'].get('zero') or st.get('zero_noise') != nt.get('zero'):
        raise DesignError('zero-noise references disagree')
    n = len(record['gaussian_seeds']); nr = len(record['real_windows_gps']); x = observed['lnB']
    b = sum(nt['gauss'][str(s)][0] >= x for s in record['gaussian_seeds'])
    br = sum(nt['real'][str(w)][0] >= x for w in record['real_windows_gps'])
    if _count(st.get('b'),'Gaussian exceedances',n)!=b or _count(st.get('b_real'),'real-window exceedances',nr)!=br:
        raise DesignError('exceedance counts disagree with the selected values')
    for field,value in dict(b_over_N=b/n,p_MC=(b+1)/(n+1),upper95_one_sided=_binomial_upper(b,n,0.05),observed_gated_lnBs=x).items():
        _same_number(st.get(field),value,'noise-test '+field)


def load(path):
    raw = open(path, 'rb').read()
    try:
        D = read_json(raw)
    except ValueError as e:
        raise DesignError('%s is not a JSON record: %s' % (path, e))
    if not isinstance(D, dict) or D.get('kind') != KIND:
        raise DesignError('%s: kind %r, a %s is needed' % (path, D.get('kind') if isinstance(D, dict) else None, KIND))
    NM, NT = D.get('noise_maps'), D.get('noise_test')
    if not isinstance(NM, dict) or not isinstance(NT, dict):
        raise DesignError('%s: noise_maps and noise_test sections are needed' % path)
    rows = NM.get('rows')
    if not isinstance(rows, list) or not rows:
        raise DesignError('%s: noise_maps.rows must be a non-empty list' % path)
    keys, seeds0 = [], None
    for i, r in enumerate(rows):
        if not isinstance(r, dict) or not _num(r.get('m1')) or not _num(r.get('m2')) or r.get('signal') not in SIGNALS:
            raise DesignError('%s: noise_maps.rows[%d] needs m1, m2 (numbers) and signal NS or PBH: %r' % (path, i, r))
        s = _int_list(r.get('seeds'), 'noise_maps.rows[%d].seeds' % i)
        if seeds0 is None:
            seeds0 = s
        elif s != seeds0:
            raise DesignError('%s: noise_maps.rows[%d] has seeds %s, the first row %s; the collectors take one seed list for all rows' % (path, i, s, seeds0))
        keys.append((float(r['m1']), float(r['m2']), r['signal']))
    rep = sorted({k for k in keys if keys.count(k) > 1})
    if rep:
        raise DesignError('%s: noise_maps.rows repeats %s' % (path, rep))
    pairs = sorted({k[:2] for k in keys})
    lack = [(a, b, s) for a, b in pairs for s in SIGNALS if (a, b, s) not in keys]
    if lack:
        raise DesignError('%s: noise_maps.rows lacks %s (every pair has an NS and a PBH row)' % (path, lack))
    opt = NM.get('option_expected_seeds')
    if not isinstance(opt, str) or parse_spec(opt) != seeds0 or opt != spec_of(seeds0):
        raise DesignError('%s: noise_maps.option_expected_seeds %r is not %r, the seeds of the rows' % (path, opt, spec_of(seeds0)))
    G = _int_list(NT.get('gaussian_seeds'), 'noise_test.gaussian_seeds')
    gopt = NT.get('option_nt_gauss_seeds')
    if not isinstance(gopt, str) or parse_spec(gopt) != G or gopt != spec_of(G):
        raise DesignError('%s: noise_test.option_nt_gauss_seeds %r is not %r, the Gaussian seeds' % (path, gopt, spec_of(G)))
    _int_list(NT.get('real_windows_gps'), 'noise_test.real_windows_gps')
    if not isinstance(NT.get('zero_noise_pair'), bool):
        raise DesignError('%s: noise_test.zero_noise_pair must be true or false' % path)
    ob = NT.get('observed_runs')
    if not isinstance(ob, dict) or not isinstance(ob.get('models'), list) or not ob['models'] or not all(isinstance(m, str) for m in ob['models']) \
            or not isinstance(ob.get('likelihood'), str):
        raise DesignError('%s: noise_test.observed_runs needs models (names) and likelihood' % path)
    _int_list(ob.get('sampler_seeds'), 'noise_test.observed_runs.sampler_seeds')
    if isinstance(ob.get('count'), bool) or ob.get('count') != len(ob['models'])*len(ob['sampler_seeds']):
        raise DesignError('%s: noise_test.observed_runs.count %r is not models x sampler seeds = %d' % (path, ob.get('count'), len(ob['models'])*len(ob['sampler_seeds'])))
    _check_record_models(D)
    D = dict(D)
    D['_path'], D['_sha256'], D['_seeds'] = os.path.abspath(path), sha256_bytes(raw), list(seeds0)
    return D


def describe(D):
    return 'design record %s (sha256 %s, %s): noise maps %d rows x %d realisations (seeds %s); noise test %d Gaussian realisations (seeds %s), %d real windows' % (
        D['_path'], D['_sha256'][:16], D.get('role', '?'), len(D['noise_maps']['rows']), len(D['_seeds']), D['noise_maps']['option_expected_seeds'],
        len(D['noise_test']['gaussian_seeds']), D['noise_test']['option_nt_gauss_seeds'], len(D['noise_test']['real_windows_gps']))


def _gap_issue(T, r, D):
    order = D['_seeds']; g = r.get('first_gap')
    if not isinstance(g, dict) or type(g.get('seed')) is not int or g['seed'] not in order:
        return 'no fixed-order gap at one of the record\'s seeds (first_gap %r)' % (g,)
    i = order.index(g['seed'])
    if r.get('order') != order or r.get('n_expected') != len(order):
        return 'its order %r and n_expected %r are not the record\'s seeds %s' % (r.get('order'), r.get('n_expected'), order)
    if r.get('seeds') != order[:i]:
        return 'it counts %r, but the record\'s seeds before the gap at realisation %d are %s' % (r.get('seeds'), g['seed'], order[:i])
    if r.get('missing_seeds') != order[i:]:
        return 'its missing_seeds %r are not the record\'s seeds from the gap on %s' % (r.get('missing_seeds'), order[i:])
    after = r.get('valid_after_gap_not_counted')
    if not isinstance(after, list) or any(type(x) is not int or x not in order[i + 1:] for x in after) or after != sorted(set(after)):
        return 'valid_after_gap_not_counted %r is not a list of the record\'s seeds after the gap' % (after,)
    if i < 2:
        return 'only %d realisation(s) count before the gap; the statistics need at least two' % i
    for f in ('n', 'n_counted'):
        if type(r.get(f)) is not int or r[f] != i:
            return '%s = %r, but %d realisations count before the gap' % (f, r.get(f), i)
    if not isinstance(r.get('values'), list) or len(r['values']) != i or not isinstance(r.get('value_errors'), list) or len(r['value_errors']) != i:
        return 'its values and value errors are not %d' % i
    if r.get('complete') is not False or r.get('missing_noise_free') is not False:
        return 'it is not marked incomplete with its noise-free value present (complete %r, missing_noise_free %r)' % (r.get('complete'), r.get('missing_noise_free'))
    key = '%s %s' % (str(r.get('pair', '')).replace(' ', ''), r.get('signal'))
    rc = ((T.get('noise_maps_rb') or {}).get('rows_counted') or {}).get(key)
    if rc != i:
        return 'the Table V summary counts %r realisations for %s' % (rc, key)
    mm = [m for m in ((T.get('missing') or {}).get('noise_maps') or []) if isinstance(m, dict) and m.get('m1') == r.get('m1') and m.get('m2') == r.get('m2') and m.get('signal') == r.get('signal')]
    if len(mm) != 1 or mm[0].get('missing_seeds') != order[i:] or mm[0].get('first_gap') != g or mm[0].get('n_counted') != i:
        return 'missing.noise_maps does not list this row once with the same gap'
    return None


def _check_replacements(T, tool):
    rows = [r for r in (T.get('noise_maps') or []) if isinstance(r, dict)]; TV = T.get('noise_maps_rb') or {}
    reps = [(r, x) for r in rows for x in (r.get('replacements') or [])]
    marked = [r for r in rows if r.get('likelihood') != 'RB' or any(v != 'RB' for d_ in (r.get('likelihood_by_seed') or {}).values() if isinstance(d_, dict) for v in d_.values())]
    if tool == 'collect_results_for_restricted_prior.py':
        if reps or marked or 'replacements' in TV:
            raise DesignError('a collect_results_for_restricted_prior.py tidy file with replacement fields')
        return []
    rg = TV.get('replacement_registration')
    if not isinstance(rg, dict) or rg.get('sha256') != MBREP['replacement_record_sha256'] or rg.get('repeat_run_id') != MBREP['run_id'] or rg.get('failed_run_id') != MBREP['replaces'] \
            or rg.get('partner_run_id') != MBREP['partner_run_id']:
        raise DesignError('the Table V replacement replacement record is not the designated one (sha256 %s..., repeat %s of %s, partner %s): %r' % (
            MBREP['replacement_record_sha256'][:16], MBREP['run_id'], MBREP['replaces'], MBREP['partner_run_id'],
            ({k: rg.get(k) for k in ('sha256', 'repeat_run_id', 'failed_run_id', 'partner_run_id')} if isinstance(rg, dict) else rg)))
    if len(reps) > 1:
        raise DesignError('%d replacements in the noise-map rows; the replacement record names one' % len(reps))
    if any(not r.get('replacements') for r in marked):
        raise DesignError('a noise-map row marks a likelihood other than RB without the designated replacement')
    used = [e for e in (TV.get('replacements') or []) if isinstance(e, dict) and e.get('used') is True]
    for r, x in reps:
        if not isinstance(x, dict) or x.get('run_id') != MBREP['run_id'] or x.get('likelihood') != 'MB' or x.get('replaces') != MBREP['replaces'] \
                or x.get('replacement_record_sha256') != MBREP['replacement_record_sha256'] or x.get('partner_run_id') != MBREP['partner_run_id'] or x.get('partner_likelihood') != 'RB' \
                or x.get('hypothesis') != MBREP['hypothesis'] or x.get('seed') != MBREP['seed'] or str(r.get('pair', '')).replace(' ', '') != MBREP['pair'] or r.get('signal') != MBREP['signal']:
            raise DesignError('the replacement %r in row %s %s is not the designated one (run %s replacing %s; %s %s signal, %s hypothesis, realisation %d; multibanded; partner %s)' % (
                x, r.get('pair'), r.get('signal'), MBREP['run_id'], MBREP['replaces'], MBREP['pair'], MBREP['signal'], MBREP['hypothesis'], MBREP['seed'], MBREP['partner_run_id']))
        s = x['seed']
        if not ((x.get('counted') is True and s in (r.get('seeds') or [])) or (x.get('counted') is False and s in (r.get('valid_after_gap_not_counted') or []))):
            raise DesignError('the replacement of realisation %r is not where its row says (counted %r)' % (s, x.get('counted')))
        want = 'RB except realisation %d %s hypothesis: MB (designated replacement %s of %s)' % (s, MBREP['hypothesis'], MBREP['run_id'], MBREP['replaces'])
        if r.get('likelihood') != want:
            raise DesignError('the row holding the replacement says likelihood %r, expected %r' % (r.get('likelihood'), want))
        lbs = r.get('likelihood_by_seed') or {}
        if sorted((t, h) for t, d_ in lbs.items() if isinstance(d_, dict) for h, v in d_.items() if v != 'RB') != [(str(s), MBREP['hypothesis'])]:
            raise DesignError('likelihood_by_seed %r does not mark exactly realisation %d, %s hypothesis, as multibanded' % (lbs, s, MBREP['hypothesis']))
        if not any(e.get('registered_replacement') == MBREP['run_id'] and e.get('pair') == MBREP['pair'] and e.get('signal') == MBREP['signal'] and e.get('seed') == s for e in used):
            raise DesignError('the Table V report does not say that the designated replacement is used')
        ru = [q for q in (T.get('runs') or []) if isinstance(q, dict) and q.get('run_id') == MBREP['run_id']]
        if len(ru) != 1 or ru[0].get('used_in') != 'Table V (designated multibanded replacement of %s)' % MBREP['replaces'] or ru[0].get('likelihood') != 'MB' or ru[0].get('validity') != 'valid':
            raise DesignError('the runs list does not hold the designated replacement once, valid, multibanded and used in Table V')
        if any(isinstance(q, dict) and q.get('run_id') == MBREP['replaces'] and str(q.get('used_in', '')).startswith('Table') for q in (T.get('runs') or [])):
            raise DesignError('the failed relative-binning run %s is marked as used' % MBREP['replaces'])
    if len(used) > 1 or (used and not reps):
        raise DesignError('the Table V report says %d replacement(s) are used, the rows hold %d' % (len(used), len(reps)))
    return reps


def _short_row_rule(T, r):
    g = r.get('first_gap') if isinstance(r.get('first_gap'), dict) else {}
    if str(r.get('pair', '')).replace(' ', '') != MBREP['pair'] or r.get('signal') != MBREP['signal'] or g.get('seed') != MBREP['seed']:
        return 'only the 0.5+0.3 PBH-signal row with its first gap at realisation 3 (the designated fallback) may be shortened; this row is %s %s with its gap at %r' % (
            r.get('pair'), r.get('signal'), g.get('seed'))
    gr = g.get('runs') if isinstance(g.get('runs'), dict) else {}
    if gr.get('PBHlow') != 'valid' or gr.get(MBREP['hypothesis']) == 'valid' or MBREP['replaces'] not in str(gr.get(MBREP['hypothesis'], '')):
        return 'at the gap the PBHlow run must be valid and the %s run the designated failed run %s (first_gap.runs %r)' % (MBREP['hypothesis'], MBREP['replaces'], gr)
    cfg = [q for q in (T.get('runs') or []) if isinstance(q, dict) and q.get('kind') == 'simulation' and q.get('m1') == 0.5 and q.get('m2') == 0.3 and q.get('injection') == 'PBH'
           and q.get('recovery') == 'NSlow' and q.get('noise_seed') == MBREP['seed'] and q.get('likelihood') == 'RB']
    if len(cfg) != 1 or cfg[0].get('run_id') != MBREP['replaces'] or cfg[0].get('validity') != 'invalid' or str(cfg[0].get('used_in', '')).startswith('Table'):
        return 'the relative-binning runs of that configuration must be the designated failed run %s alone, invalid and not used (found %s)' % (
            MBREP['replaces'], [(q.get('run_id'), q.get('validity'), q.get('used_in')) for q in cfg])
    ent = [e for e in ((T.get('noise_maps_rb') or {}).get('replacements') or []) if isinstance(e, dict) and e.get('pair') == MBREP['pair'] and e.get('signal') == MBREP['signal']
           and e.get('seed') == MBREP['seed'] and e.get('hypothesis') == MBREP['hypothesis']]
    if len(ent) != 1 or ent[0].get('used') is not False or not any(isinstance(f, dict) and f.get('run_id') == MBREP['replaces'] and f.get('designated') is True for f in (ent[0].get('failed_runs') or [])):
        return 'noise_maps_rb.replacements must hold one entry for this realisation naming the designated failed run %s, with the designated replacement not used (found %s)' % (
            MBREP['replaces'], [(e.get('used'), e.get('status')) for e in ent])
    return None


def rb_guard(T, D):
    tool = os.path.basename(str(T.get('tool', '')))
    if tool not in COLLECTORS:
        raise DesignError('the tidy file was not written by %s (tool %r): its noise maps are not the relative-binning Table V' % (' or '.join(sorted(COLLECTORS)), T.get('tool')))
    if T.get('tool_sha256') != COLLECTORS[tool]:
        raise DesignError('the tidy file names %s with sha256 %r; pinned %s' % (tool, T.get('tool_sha256'), COLLECTORS[tool]))
    if T.get('noise_maps_likelihood') != 'RB':
        raise DesignError('noise_maps_likelihood is %r, not RB' % T.get('noise_maps_likelihood'))
    if (T.get('rb_reference_check') or {}).get('status') != 'PASS':
        raise DesignError('the relative-binning reference check did not pass: %s' % ((T.get('rb_reference_check') or {}).get('failing'),))
    if (T.get('noise_maps_rb') or {}).get('status') != 'built':
        raise DesignError('the relative-binning Table V was not built: %r' % (T.get('noise_maps_rb') or {}).get('status'))
    gaps = {}
    for r in T.get('noise_maps') or []:
        if not isinstance(r, dict) or not _num(r.get('m1')) or not _num(r.get('m2')) or r.get('signal') not in SIGNALS:
            raise DesignError('a noise-map row without pair or signal type: %r' % ({k: r.get(k) for k in ('m1', 'm2', 'signal')} if isinstance(r, dict) else r,))
        if not (r.get('likelihood') == 'RB' or (tool == 'collect_results.py' and r.get('replacements'))):
            raise DesignError('noise-map row %r is not a relative-binning row (likelihood %r)' % ({k: r.get(k) for k in ('m1', 'm2', 'signal')}, r.get('likelihood')))
        if r.get('n_counted') == len(D['_seeds']) and r.get('complete') is True:
            continue
        why = _gap_issue(T, r, D) or _short_row_rule(T, r)
        if why:
            raise DesignError('noise-map row %r is not a complete relative-binning row (%r of %d realisations count) and not an accepted fixed-order truncation: %s' % (
                {k: r.get(k) for k in ('m1', 'm2', 'signal')}, r.get('n_counted'), len(D['_seeds']), why))
        gaps[(float(r['m1']), float(r['m2']), r['signal'])] = r['n_counted']
    _check_replacements(T, tool)
    return gaps


def _explained(T, D, k, gaps):
    if k[5] is None:
        return False
    g = gaps.get((float(k[0]), float(k[1]), k[2]))
    if g is not None and k[5] in D['_seeds'][g:]:
        return True
    hyp = {'NSlow': 'NSlow[nuc]', 'PBHlow': 'PBHlow'}.get(k[4])
    return any(str(r.get('pair', '')).replace(' ', '') == '%g+%g' % (float(k[0]), float(k[1])) and r.get('signal') == k[2] and isinstance(x, dict) and x.get('seed') == k[5]
               and x.get('hypothesis') == hyp and x.get('run_id') == MBREP['run_id'] for r in (T.get('noise_maps') or []) if isinstance(r, dict) for x in (r.get('replacements') or []))


def table_notes(T, D):
    gaps = rb_guard(T, D); out = []
    for r in T['noise_maps']:
        lab = '%s, %s signal' % (str(r['pair']).replace(' ', ''), 'BH' if r['signal'] == 'PBH' else 'NS')
        if (float(r['m1']), float(r['m2']), r['signal']) in gaps:
            out.append(dict(m1=r['m1'], m2=r['m2'], signal=r['signal'], kind='fixed-order gap',
                            text='%s: n = %d of %d realisations (fixed order; realisation %d has no valid run)' % (lab, r['n'], len(D['_seeds']), r['first_gap']['seed'])))
        for x in r.get('replacements') or []:
            out.append(dict(m1=r['m1'], m2=r['m2'], signal=r['signal'], kind='designated replacement',
                            text='%s, realisation %d: the relative-binning run failed the reweighting check; its designated multibanded repeat is used' % (lab, x['seed'])))
    return out


def check_noise_maps(T, D, need_restricted=False):
    gaps = rb_guard(T, D)
    if not isinstance(T.get('complete'), dict) or (T['complete'].get('noise_maps') is not True and not (T['complete'].get('noise_maps') is False and gaps)):
        raise DesignError('incomplete noise maps (complete.noise_maps is not true)')
    rows = T.get('noise_maps')
    if not isinstance(rows, list):
        raise DesignError('the tidy file has no list of noise-map rows')
    want = {(float(r['m1']), float(r['m2']), r['signal']): D['_seeds'] for r in D['noise_maps']['rows']}
    keys = []
    for r in rows:
        if not isinstance(r, dict) or not _num(r.get('m1')) or not _num(r.get('m2')) or r.get('signal') not in SIGNALS:
            raise DesignError('a noise-map row without pair or signal type: %r' % ({k: r.get(k) for k in ('m1', 'm2', 'signal')} if isinstance(r, dict) else r,))
        keys.append((float(r['m1']), float(r['m2']), r['signal']))
    rep = sorted({k for k in keys if keys.count(k) > 1})
    if rep:
        raise DesignError('duplicated noise-map row(s) %s' % rep)
    miss, extra = sorted(set(want) - set(keys)), sorted(set(keys) - set(want))
    if miss or extra:
        raise DesignError('noise-map rows differ from the design record: missing %s, not in the record %s' % (miss, extra))
    for r, k in zip(rows, keys):
        name = '%g+%g %s' % k
        n = gaps.get(k, len(D['_seeds'])); want[k] = D['_seeds'][:n]
        s, v = r.get('seeds'), r.get('values')
        if not isinstance(s, list) or any(isinstance(x, bool) or not isinstance(x, int) for x in s):
            raise DesignError('%s: seeds %r are not a list of integers' % (name, s))
        rs = sorted({x for x in s if s.count(x) > 1})
        if rs:
            raise DesignError('%s: seed(s) %s appear more than once' % (name, rs))
        if sorted(s) != want[k]:
            raise DesignError('%s: seeds %s, the design record needs %s (missing %s, not in the record %s)' % (
                name, sorted(s), want[k], sorted(set(want[k]) - set(s)), sorted(set(s) - set(want[k]))))
        if isinstance(r.get('n'), bool) or r.get('n') != n:
            raise DesignError('%s: n = %r, the design record has %d realisations per row' % (name, r.get('n'), n))
        if not isinstance(v, list) or len(v) != n:
            raise DesignError('%s: %s values, the design record has %d realisations per row' % (name, len(v) if isinstance(v, list) else repr(v), n))
        bad = [x for x in v if not _num(x)]
        if bad:
            raise DesignError('%s: value(s) %r are not finite numbers' % (name, bad[:3]))
        if (r.get('missing_seeds') and k not in gaps) or r.get('missing_noise_free') is not False:
            raise DesignError('%s: the row is incomplete (missing seeds %r, noise-free value missing %r)' % (name, r.get('missing_seeds'), r.get('missing_noise_free')))
        if not _num(r.get('noise_free')):
            raise DesignError('%s: the noise-free value %r is not a finite number' % (name, r.get('noise_free')))
        if need_restricted:
            q = r.get('restricted')
            if not isinstance(q, dict):
                raise DesignError('%s: no restricted-prior value' % name)
            if isinstance(q.get('n'), bool) or q.get('n') != n:
                raise DesignError('%s: the restricted-prior value is made from n = %r seeds, the design record has %d' % (name, q.get('n'), n))
            if not _num(q.get('mean')) or not _num(q.get('err')) or q['err'] < 0:
                raise DesignError('%s: the restricted-prior value %r +- %r is not finite' % (name, q.get('mean'), q.get('err')))
    _check_map_numbers(rows, need_restricted)
    if need_restricted:
        _check_restricted(T, D, rows)
    return rows


def check_noise_test(T, D):
    if not isinstance(T.get('complete'), dict) or T['complete'].get('noise_test') is not True:
        raise DesignError('incomplete noise test (complete.noise_test is not true)')
    NT = T.get('noise_test')
    if not isinstance(NT, dict) or not isinstance(NT.get('statistic'), dict) or not isinstance(NT.get('gauss'), dict) or not isinstance(NT.get('real'), dict):
        raise DesignError('the tidy file has no noise-test statistic, Gaussian or real-window entries')
    st, ga, re_ = NT['statistic'], NT['gauss'], NT['real']
    if st.get('complete') is not True:
        raise DesignError('the noise-test statistic is not complete')
    G = D['noise_test']['gaussian_seeds']
    keys = [k for k in ga if k != 'zero']
    if any(not re.fullmatch(r'[1-9]\d*', str(k)) for k in keys):
        raise DesignError('Gaussian realisation names %s are not seed numbers' % [k for k in keys if not re.fullmatch(r'[1-9]\d*', str(k))][:5])
    have = sorted(int(k) for k in keys)
    if have != G:
        raise DesignError('the Gaussian realisations of the tidy file are %d seeds, the design record needs %d (seeds %s): missing %s, not in the record %s' % (
            len(have), len(G), D['noise_test']['option_nt_gauss_seeds'], sorted(set(G) - set(have))[:20], sorted(set(have) - set(G))[:20]))
    if isinstance(st.get('N'), bool) or st.get('N') != len(G):
        raise DesignError('noise_test.statistic.N = %r, the design record has %d Gaussian realisations' % (st.get('N'), len(G)))
    L = NT.get('gauss_seeds_listed')
    if L is not None and list(L) != G:
        raise DesignError('noise_test.gauss_seeds_listed (the collector setting %r) differs from the design record (%s)' % ((T.get('inputs') or {}).get('nt_gauss_seeds'), D['noise_test']['option_nt_gauss_seeds']))
    W = [str(w) for w in D['noise_test']['real_windows_gps']]
    if sorted(re_) != sorted(W):
        raise DesignError('the real windows of the tidy file %s differ from the design record %s' % (sorted(re_), W))
    if isinstance(st.get('N_real'), bool) or st.get('N_real') != len(W):
        raise DesignError('noise_test.statistic.N_real = %r, the design record has %d real windows' % (st.get('N_real'), len(W)))
    if D['noise_test']['zero_noise_pair'] and 'zero' not in ga:
        raise DesignError('no zero-noise pair, which the design record asks for')
    for name, d in (('Gaussian', ga), ('real-window', re_)):
        bad = [k for k, x in d.items() if not (isinstance(x, list) and len(x) == 2 and _num(x[0]) and _num(x[1]))]
        if bad:
            raise DesignError('%s entries %s are not [ln B, error] pairs of finite numbers' % (name, bad[:5]))
    ob = D['noise_test']['observed_runs']
    if st.get('likelihood') != ob['likelihood']:
        raise DesignError('the noise-test likelihood is %r, the design record says %r' % (st.get('likelihood'), ob['likelihood']))
    if not isinstance(T.get('counts'), dict) or isinstance(T['counts'].get('nt_observed_RB_runs'), bool) or T['counts'].get('nt_observed_RB_runs') != ob['count']:
        raise DesignError('%r observed runs counted, the design record has %d' % ((T.get('counts') or {}).get('nt_observed_RB_runs'), ob['count']))
    if not isinstance(NT.get('obs_RB'), dict) or not _num(NT['obs_RB'].get('lnB')):
        raise DesignError('no finite observed value from the observed runs')
    _check_nt_details(T, D)
    return dict(N=len(G), seeds=list(G), windows=W)


def _check_cli(dpath, tpath):
    D = load(dpath); raw = open(tpath, 'rb').read(); T = read_json(raw)
    print(describe(D)); print('tidy file %s (sha256 %s, generated %s)' % (os.path.abspath(tpath), sha256_bytes(raw)[:16], T.get('generated')))
    rows = check_noise_maps(T, D, need_restricted=True); gaps = rb_guard(T, D)
    print('noise maps: %d rows, each with exactly the seeds %s, finite values and a restricted-prior value from %d seeds: OK' % (len(rows), D['noise_maps']['option_expected_seeds'], len(D['_seeds'])) if not gaps else
          'noise maps: %d rows; truncated by the fixed-order rule (matching the collector\'s first_gap and missing_seeds): %s; every other row with exactly the seeds %s, finite values and a restricted-prior value: OK' % (
              len(rows), ', '.join('%g+%g %s n = %d' % (k + (v,)) for k, v in sorted(gaps.items())), D['noise_maps']['option_expected_seeds']))
    nt = check_noise_test(T, D)
    print('noise test: N = %d Gaussian realisations (seeds %s), %d real windows, zero-noise pair, %d observed runs (%s): OK' % (
        nt['N'], D['noise_test']['option_nt_gauss_seeds'], len(nt['windows']), D['noise_test']['observed_runs']['count'], D['noise_test']['observed_runs']['likelihood']))
    inp = T.get('inputs') or {}; rp, rsha = inp.get('restricted_summary'), inp.get('restricted_summary_sha256')
    if not rp or not os.path.isfile(rp):
        raise DesignError('the restricted-prior summary named in the tidy file is not found: %r' % rp)
    rraw = open(rp, 'rb').read()
    if sha256_bytes(rraw) != rsha:
        raise DesignError('the restricted-prior summary %s changed since the collection (sha256 %s, the tidy file says %s)' % (rp, sha256_bytes(rraw)[:16], str(rsha)[:16]))
    S = read_json(rraw); srows = _restricted_rows(S, D)
    for r in D['noise_maps']['rows']:
        k = ('%g+%g' % (r['m1'], r['m2']), r['signal']); q = srows.get(k)
        if q is None:
            raise DesignError('the restricted-prior summary has no row %s %s' % k)
        ws = D['_seeds'][:gaps[(float(r['m1']), float(r['m2']), r['signal'])]] if (float(r['m1']), float(r['m2']), r['signal']) in gaps else D['_seeds']
        if sorted(q.get('seeds_expected') or []) not in (ws, D['_seeds']) or sorted(q.get('seeds_used') or []) != ws or q.get('complete') is not True:
            raise DesignError('restricted-prior row %s %s: seeds_expected %s, seeds_used %s, complete %r; the design record needs seeds %s' % (
                k + (q.get('seeds_expected'), q.get('seeds_used'), q.get('complete'), D['noise_maps']['option_expected_seeds'])))
    print('restricted-prior summary %s (sha256 %s, made with seeds %r): every row made from and complete over seeds %s: OK' % (rp, rsha[:16], (S.get('inputs') or {}).get('seeds'), D['noise_maps']['option_expected_seeds']))
    pairs = {(float(r['m1']), float(r['m2'])) for r in D['noise_maps']['rows']}; need, outside, expl = [], [], []
    for m in (T.get('missing') or {}).get('sim') or []:
        k = m.get('key') or []
        if len(k) != 6:
            raise DesignError('unreadable missing-run entry %r' % m)
        if _explained(T, D, k, gaps):
            expl.append(m)
        elif k[5] is None or ((float(k[0]), float(k[1])) in pairs and k[5] in D['_seeds']):
            need.append(m)
        else:
            outside.append(m)
    c = T.get('counts') or {}
    print('simulation runs: %s in the run lists, %s with results, %d listed as missing: %d needed by the design record, %d outside it (noise seeds %s)' % (
        c.get('sim_expected'), c.get('sim_results'), len(need) + len(outside), len(need), len(outside), spec_of(sorted({m['key'][5] for m in outside if isinstance(m['key'][5], int)})) or 'none'))
    if expl:
        print('v7rb: %d missing run(s) explained by an accepted fixed-order gap or by the designated replacement: %s' % (len(expl), [m.get('key') for m in expl]))
    if need:
        raise DesignError('%d run(s) that the design record needs are missing, e.g. %s' % (len(need), [m.get('line') for m in need[:3]]))
    print('DESIGN CHECK PASSED: the tidy file matches the design record')


def main(argv):
    try:
        if len(argv) == 3 and argv[1] == 'options':
            D = load(argv[2]); print(describe(D))
            print('--expected-seeds %s' % D['noise_maps']['option_expected_seeds']); print('--nt-gauss-seeds %s' % D['noise_test']['option_nt_gauss_seeds'])
            return 0
        if len(argv) == 4 and argv[1] == 'check':
            _check_cli(argv[2], argv[3]); return 0
    except DesignError as e:
        print('REFUSED: %s' % e, flush=True); return 1
    print('usage: python -B paper_design.py options DESIGN.json | check DESIGN.json TIDY.json'); return 2


if __name__ == '__main__':
    sys.exit(main(sys.argv))
