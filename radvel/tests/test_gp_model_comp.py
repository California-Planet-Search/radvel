import copy
import numpy as np
from scipy import stats

import radvel
import radvel.fitting
import radvel.gp
import radvel.likelihood
import radvel.posterior
import radvel.prior


def _make_two_instrument_gp_posterior():
    t1 = np.linspace(0.0, 40.0, 18)
    t2 = np.linspace(2.5, 42.5, 16)
    vel1 = 6.0 * np.sin(2.0 * np.pi * t1 / 10.0) + 2.0 * np.cos(2.0 * np.pi * t1 / 15.0)
    vel2 = 6.0 * np.sin(2.0 * np.pi * t2 / 10.0) - 1.5 * np.sin(2.0 * np.pi * t2 / 15.0)
    err1 = np.full_like(t1, 1.0)
    err2 = np.full_like(t2, 1.2)

    params = radvel.Parameters(1, basis="per tc secosw sesinw k")
    params["per1"] = radvel.Parameter(value=10.0, vary=False)
    params["tc1"] = radvel.Parameter(value=0.0, vary=False)
    params["secosw1"] = radvel.Parameter(value=0.0, vary=False)
    params["sesinw1"] = radvel.Parameter(value=0.0, vary=False)
    params["k1"] = radvel.Parameter(value=6.0, vary=True)
    params["dvdt"] = radvel.Parameter(value=0.0, vary=False)
    params["curv"] = radvel.Parameter(value=0.0, vary=False)
    params["gamma_a"] = radvel.Parameter(value=0.0, vary=True)
    params["jit_a"] = radvel.Parameter(value=1.0, vary=False)
    params["gamma_b"] = radvel.Parameter(value=0.0, vary=True)
    params["jit_b"] = radvel.Parameter(value=1.0, vary=False)
    params["gp_amp_a"] = radvel.Parameter(value=3.0, vary=True)
    params["gp_amp_b"] = radvel.Parameter(value=2.5, vary=True)
    params["gp_per"] = radvel.Parameter(value=15.0, vary=True)
    params["gp_explength"] = radvel.Parameter(value=25.0, vary=True)
    params["gp_perlength"] = radvel.Parameter(value=0.5, vary=True)

    mod = radvel.RVModel(params)
    like_a = radvel.likelihood.GPLikelihood(
        mod, t1, vel1, err1,
        hnames=["gp_amp_a", "gp_per", "gp_explength", "gp_perlength"],
        suffix="_a", kernel_name="QuasiPer",
    )
    like_b = radvel.likelihood.GPLikelihood(
        mod, t2, vel2, err2,
        hnames=["gp_amp_b", "gp_per", "gp_explength", "gp_perlength"],
        suffix="_b", kernel_name="QuasiPer",
    )
    comp = radvel.likelihood.CompositeLikelihood([like_a, like_b])
    post = radvel.posterior.Posterior(comp)
    post.priors = [
        radvel.prior.HardBounds("gp_amp_a", 0.0, 50.0),
        radvel.prior.HardBounds("gp_amp_b", 0.0, 50.0),
        radvel.prior.HardBounds("gp_explength", 1.0, 200.0),
        radvel.prior.HardBounds("gp_per", 1.0, 100.0),
        radvel.prior.HardBounds("gp_perlength", 0.05, 5.0),
    ]
    return post, (t1, vel1, err1), (t2, vel2, err2)


def test_quasiper_zero_amp_updates_covmatrix_and_matches_white_noise_oracle():
    """Setting gp_amp to 0 after a non-zero GP evaluation must update
    kernel.covmatrix so GPLikelihood.logprob() matches white-noise RVLikelihood."""
    post, (t1, vel1, err1), _ = _make_two_instrument_gp_posterior()
    like_a = post.likelihood.like_list[0]

    # Populate kernel.covmatrix with non-zero GP amplitude first
    lp_gp = like_a.logprob()
    assert np.isfinite(lp_gp)

    # Disable GP by setting gp_amp_a = 0
    like_a.vector.vector[like_a.vector.indices["gp_amp_a"]][0] = 0.0
    lp_zero = like_a.logprob()

    # Independent SciPy multivariate normal white-noise oracle
    res = like_a._resids()
    var_wn = err1**2 + like_a.vector.vector[like_a.jit_index][0] ** 2
    lp_oracle = stats.multivariate_normal.logpdf(res, mean=np.zeros_like(res), cov=np.diag(var_wn))
    np.testing.assert_allclose(lp_zero, lp_oracle, rtol=1e-12, atol=1e-12)

    # Non-square cross-covariance shape when amp == 0
    like_a.kernel.compute_distances(np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.5]))
    cov_ns = like_a.kernel.compute_covmatrix(0.0)
    assert cov_ns.shape == (3, 2)
    assert np.all(cov_ns == 0.0)


def test_composite_likelihood_includes_first_instrument_hnames():
    """CompositeLikelihood.hnames must include hyperparameters from like_list[0]."""
    post, _, _ = _make_two_instrument_gp_posterior()
    assert set(post.likelihood.hnames) == {
        "gp_amp_a", "gp_amp_b", "gp_per", "gp_explength", "gp_perlength"
    }

    single_comp = radvel.likelihood.CompositeLikelihood([post.likelihood.like_list[0]])
    assert single_comp.hnames == ["gp_amp_a", "gp_per", "gp_explength", "gp_perlength"]


def test_model_comp_gp_fixes_all_gp_params_and_matches_white_noise_bic():
    """model_comp(post, params=['gp']) must compare a true no-GP white-noise model
    (all GP params fixed, gp_amp_*=0, N_free reduced by 5) against the GP model."""
    post, (t1, vel1, err1), (t2, vel2, err2) = _make_two_instrument_gp_posterior()
    post.logprob()  # Ensure stale covmatrix exists before model_comp

    mc_list = radvel.fitting.model_comp(post, params=["gp"], mc_list=[], verbose=False)
    assert len(mc_list) == 2

    no_gp_row, with_gp_row = mc_list
    assert no_gp_row[r"$N_{\rm free}$"][0] == 3  # k1, gamma_a, gamma_b only
    assert with_gp_row[r"$N_{\rm free}$"][0] == 8  # + 5 GP hyperparameters
    assert not any("GP" in s for s in no_gp_row["Free Params"][0])
    assert any("GP" in s for s in with_gp_row["Free Params"][0])

    # Independent white-noise posterior oracle (RVLikelihood without GP)
    p_wn = copy.deepcopy(post.params)
    for hp in ["gp_amp_a", "gp_amp_b", "gp_per", "gp_explength", "gp_perlength"]:
        del p_wn[hp]
    mod_wn = radvel.RVModel(p_wn)
    comp_wn = radvel.likelihood.CompositeLikelihood([
        radvel.likelihood.RVLikelihood(mod_wn, t1, vel1, err1, suffix="_a"),
        radvel.likelihood.RVLikelihood(mod_wn, t2, vel2, err2, suffix="_b"),
    ])
    post_wn = radvel.fitting.maxlike_fitting(radvel.posterior.Posterior(comp_wn), verbose=False)

    np.testing.assert_allclose(
        no_gp_row["BIC"][0], np.round(post_wn.likelihood.bic(), 2), atol=0.05
    )
    np.testing.assert_allclose(
        no_gp_row["AICc"][0], np.round(post_wn.likelihood.aic(), 2), atol=0.05
    )
