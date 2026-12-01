import numpy as np
import pytest
from scipy.stats import norm

import radvel
import radvel.likelihood
import radvel.orbit
import radvel.posterior
import radvel.prior


def _make_posterior_with_orbit(per, tc, ecc, omega):
    params = radvel.Parameters(1, basis="per tc secosw sesinw k")
    params["per1"] = radvel.Parameter(value=per)
    params["tc1"] = radvel.Parameter(value=tc)
    params["secosw1"] = radvel.Parameter(value=np.sqrt(ecc) * np.cos(omega))
    params["sesinw1"] = radvel.Parameter(value=np.sqrt(ecc) * np.sin(omega))
    params["k1"] = radvel.Parameter(value=10.0)
    params["dvdt"] = radvel.Parameter(value=0.0, vary=False)
    params["curv"] = radvel.Parameter(value=0.0, vary=False)
    params["gamma_j"] = radvel.Parameter(value=0.0, vary=False)
    params["jit_j"] = radvel.Parameter(value=1.0, vary=False)

    t = np.linspace(tc, tc + 2.0 * per, 10)
    like = radvel.likelihood.RVLikelihood(
        radvel.RVModel(params), t, np.zeros_like(t), np.ones_like(t), suffix="_j"
    )
    return radvel.posterior.Posterior(like)


@pytest.mark.parametrize("omega_offset", [-0.01, 0.01])
@pytest.mark.parametrize("obs_offset", [-0.005, 0.005])
def test_secondary_eclipse_prior_wraps_phase_across_periastron(omega_offset, obs_offset):
    """SecondaryEclipsePrior must use the shortest circular phase separation
    so there is no artificial discontinuity when ts and ts_obs straddle tp."""
    per = 10.0
    tc = 100.0
    ecc = 0.4
    omega = -np.pi / 2.0 + omega_offset
    ts_err = 0.05

    post = _make_posterior_with_orbit(per, tc, ecc, omega)
    tp = radvel.orbit.timetrans_to_timeperi(tc, per, ecc, omega)
    ts_model = radvel.orbit.timeperi_to_timetrans(tp, per, ecc, omega, secondary=True)
    ts_obs = tp + obs_offset

    prior = radvel.prior.SecondaryEclipsePrior(1, ts_obs, ts_err)
    observed = prior(post.params, post.vector)

    dt_wrapped = ((ts_model - ts_obs + 0.5 * per) % per) - 0.5 * per
    expected = norm.logpdf(dt_wrapped / per, loc=0.0, scale=ts_err / per)
    np.testing.assert_allclose(observed, expected, rtol=1e-12, atol=1e-12)


def test_secondary_eclipse_prior_works_with_nested_sampling_extra_likelihood():
    """SecondaryEclipsePrior is an extra_constraint prior and must work with
    Posterior.extra_likelihood() and Posterior.likelihood_ns_array()."""
    per = 10.0
    tc = 100.0
    ecc = 0.3
    omega = 0.5
    ts_err = 0.05

    post = _make_posterior_with_orbit(per, tc, ecc, omega)
    tp = radvel.orbit.timetrans_to_timeperi(tc, per, ecc, omega)
    ts_model = radvel.orbit.timeperi_to_timetrans(tp, per, ecc, omega, secondary=True)

    prior = radvel.prior.SecondaryEclipsePrior(1, ts_model + 0.01, ts_err)
    post.priors = [prior]

    expected_extra = norm.logpdf(-0.01 / per, loc=0.0, scale=ts_err / per)
    extra = post.extra_likelihood()
    np.testing.assert_allclose(extra, expected_extra, rtol=1e-12, atol=1e-12)

    ns_loglike = post.likelihood_ns_array(post.get_vary_params())
    np.testing.assert_allclose(
        ns_loglike, post.likelihood.logprob() + expected_extra, rtol=1e-12, atol=1e-12
    )
