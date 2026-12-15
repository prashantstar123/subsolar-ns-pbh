# Noise test of SSM200308: design, the nested runs used directly (2026-12-11 18:09 KST)

**The author's decision (11 Dec 2026, about 18:10 KST).** The noise test keeps the short nested runs that the importance step made possible (250 live points instead of the 1000 of the main analysis, about four times less computing) and drops the importance step that was to follow them. The earlier designs with an importance step are withdrawn with it. Every other fixed rule of the noise test stands: the 50 Gaussian realisations and the 9 real-noise stretches, the fixed injection point, the likelihood (relative binning, epsilon 0.005, phase and distance marginalised) and the sky parametrisation of the job files, the two spin priors, the sampler settings, the walk check, the run identity, and the p-value (k+1)/51 of the methodology section.

## 1. The statistic
For every realisation and for the event: T = ln Z(PBH, |chi_i| <= 0.9) - ln Z(PBH, |chi_i| <= 0.05), each ln Z taken from ONE nested run with the fixed noise-test settings (dynesty acceptance walk, 250 live points, 60 accepted steps, walk limit 500000, 15 workers; code: ssm200308_noise_test.py of this package) on that realisation's own data. No correction, no reweighting, no combination of repeats.

## 2. Like with like
The event is analysed exactly as each realisation: one run per prior, the same code, settings and data handling. The sampling error of a 250-point run is therefore part of the statistic for the event and for every realisation alike, so the simulated distribution of T includes it and the p-value (k+1)/51 keeps its meaning: under the hypothesis that the event's spin preference comes from noise, the event's T is one more draw from the same distribution. The sampling error makes the test less sharp; it does not bias it. The p-value keeps the fixed interpretation: it holds under the hypothesis that the data are the fitted signal plus noise of the simulated kind, which the matched procedure does not by itself establish.

## 3. The event's two runs per prior
The event has two runs per prior (a and b, different seeds). Any one wide run with any one narrow run is a valid observed value of T, made exactly as a realisation's. The p-value is computed for all four combinations (wide a or b with narrow a or b); the paper quotes the largest of the four and gives the spread of the four. Taking the largest of four valid p-values is conservative, and needs no correction for trials. Only the two mixed pairs (wide a with narrow b, wide b with narrow a) are made exactly as a realisation's, whose two priors have different seeds; the a-a and b-b values are never quoted alone. The spread describes how much the value depends on the event's runs; it is not a confidence interval.
- **Ties** count as exceedances: k counts the realisations with T >= T_obs.
- **Unresolved realisations** (section 4) enter every reported value at their worst: for a combination with c known exceedances and m unresolved realisations the p-value is the range from (c+1)/51 to (c+m+1)/51; the paper quotes the largest upper end over the four combinations, and the one-sided 95 % upper limit (Clopper-Pearson) of the fixed methodology uses c+m exceedances out of 50.

## 4. Runs that fail the walk check
A run that fails the fixed walk check is repeated once with the next seed, and the repeat replaces it; this holds for the event and every realisation alike. If the repeat fails too, that realisation is unresolved and counted both ways, as in section 3. For the event, a run that fails twice makes every combination that uses it unknown, even when the other run of that prior passes: the possible p-values of such a combination span 1/51 to 1, so the quoted largest p-value is then 1 and the spread includes it. Every repeat uses the run's seed plus 100, distinct from every seed already used, so the event's two runs of a prior stay two different runs.
- **A realisation without a valid value when the numbers are taken,** for whatever reason (not finished, stopped by a start-up check, failed, repeat not finished), is counted both ways, and the denominator stays 51.

## 5. What is not run
RUN 1 (the noise-free 1000-point reference) served only the importance step and is not run. The noise-free 250-point run (realisation "zero") stays: its T is reported as the value without noise.

## 6. For the methodology section
- Each value of T carries the sampling error of two 250-point runs. The test compares the event with the simulations through the same procedure; with the precision of 1000-point runs it would be sharper.
- A direct check on the event: its spin-preference value from the main analysis's 1000-point runs and from these 250-point runs are compared and both are reported.
- The importance step is not used, so none of its calibration, checks or limits enter the paper.

## 7. Published standard
The method is the background method of TIGER (Agathos et al. 2014, arXiv:1311.0420, Sec. I): the measured log Bayes factor is compared with a background distribution made by analysing simulated signals in nearby noise in the same way, which also absorbs the numerical inaccuracy of each run (TIGER: up to 1 in the log Bayes factor; here about 0.5). See also Veitch and Vecchio 2008 (arXiv:0807.4483, Fig. 1) and Littenberg et al. 2015 (arXiv:1511.08752, Sec. IV).
