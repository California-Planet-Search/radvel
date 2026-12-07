import importlib
import numpy as np

mcmc_mod = importlib.import_module("radvel.mcmc")


def _ford2006_oracle(chains):
    """Direct implementation of Ford (2006, ApJ 642, 505) Equations 21-26."""
    pars = np.dstack([c.reshape(c.shape[0], -1) for c in chains])
    _, nsteps, nchains = pars.shape
    w = np.mean(np.var(pars, axis=1, ddof=1, dtype=np.float64), axis=1)
    means = np.mean(pars, axis=1)
    b = np.var(means, axis=1, ddof=1, dtype=np.float64) * nsteps
    var_plus = ((nsteps - 1.0) / nsteps) * w + (1.0 / nsteps) * b
    rhat = np.sqrt(var_plus / w)
    tz = nchains * nsteps * np.minimum(var_plus / b, 1.0)
    return rhat, tz


def test_convergence_calculate_well_mixed_iid_chains():
    """Perfectly converged i.i.d. ensembles must satisfy Ford (2006) Eq. 26
    with one Tz entry per parameter and ismixed=True rather than tz=[-1]."""
    rng = np.random.default_rng(7)
    chains = [rng.normal(0.0, 1.0, size=(3, 20, 200)) for _ in range(8)]

    ismixed, afactor, archange, ac, gr, tz = mcmc_mod.convergence_calculate(
        chains,
        oldautocorrelation=np.ones(3),
        minAfactor=40,
        maxArchange=0.05,
        minTz=1000,
        maxGR=1.01,
    )
    rhat_oracle, tz_oracle = _ford2006_oracle(chains)

    assert len(tz) == 3
    np.testing.assert_allclose(gr, rhat_oracle, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tz, tz_oracle, rtol=1e-12, atol=1e-12)
    assert np.min(tz) > 1000
    assert ismixed


def test_convergence_calculate_unmixed_chains_matches_ford2006():
    """Unmixed chains with mean offsets between ensembles must match Ford (2006)
    Eq. 21-26 without inflating Tz by a factor of nchains."""
    rng = np.random.default_rng(19)
    chains = [rng.normal(0.15 * i, 1.0, size=(3, 20, 200)) for i in range(8)]

    ismixed, _, _, _, gr, tz = mcmc_mod.convergence_calculate(
        chains,
        oldautocorrelation=np.ones(3),
        minAfactor=40,
        maxArchange=0.05,
        minTz=1000,
        maxGR=1.01,
    )
    rhat_oracle, tz_oracle = _ford2006_oracle(chains)

    assert len(tz) == 3
    np.testing.assert_allclose(gr, rhat_oracle, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(tz, tz_oracle, rtol=1e-12, atol=1e-12)
    assert not ismixed


def test_convergence_calculate_single_ensemble_does_not_nan():
    """Single-ensemble convergence_calculate must keep tz=[-1] without NaN GR."""
    rng = np.random.default_rng(3)
    chains = [rng.normal(0.0, 1.0, size=(2, 10, 200))]
    _, _, _, _, gr, tz = mcmc_mod.convergence_calculate(
        chains,
        oldautocorrelation=np.ones(2),
        minAfactor=40,
        maxArchange=0.05,
        minTz=1000,
        maxGR=1.01,
    )
    assert list(tz) == [-1]
    assert np.all(np.isfinite(gr))
