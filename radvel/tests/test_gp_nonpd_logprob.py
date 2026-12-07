import numpy as np
import pytest

import radvel
import radvel.likelihood


def _make_gp_likelihood(t, vel, errvel, jit=0.0, kernel_name="QuasiPer"):
    params = radvel.Parameters(1, basis="per tc secosw sesinw k")
    params["per1"] = radvel.Parameter(value=10.0)
    params["tc1"] = radvel.Parameter(value=0.0)
    params["secosw1"] = radvel.Parameter(value=0.0, vary=False)
    params["sesinw1"] = radvel.Parameter(value=0.0, vary=False)
    params["k1"] = radvel.Parameter(value=5.0)
    params["dvdt"] = radvel.Parameter(value=0.0, vary=False)
    params["curv"] = radvel.Parameter(value=0.0, vary=False)
    params["gamma_j"] = radvel.Parameter(value=0.0)
    params["jit_j"] = radvel.Parameter(value=jit)
    if kernel_name == "QuasiPer":
        params["gp_amp_j"] = radvel.Parameter(value=3.0)
        params["gp_per_j"] = radvel.Parameter(value=15.0)
        params["gp_explength_j"] = radvel.Parameter(value=20.0)
        params["gp_perlength_j"] = radvel.Parameter(value=0.5)
        hnames = ["gp_amp_j", "gp_per_j", "gp_explength_j", "gp_perlength_j"]
    else:
        params["gp_amp_j"] = radvel.Parameter(value=3.0)
        params["gp_length_j"] = radvel.Parameter(value=20.0)
        hnames = ["gp_amp_j", "gp_length_j"]

    mod = radvel.RVModel(params)
    return radvel.likelihood.GPLikelihood(
        mod, t, vel, errvel, hnames=hnames, suffix="_j", kernel_name=kernel_name
    )


def test_gp_logprob_returns_neg_inf_for_singular_covariance_on_numpy2():
    """A singular/non-positive-definite GP covariance matrix must emit a
    RuntimeWarning and return -np.inf instead of raising AttributeError."""
    # Duplicate timestamps with zero measurement error and zero jitter produce
    # two identical rows/columns in K -> singular matrix (LinAlgError in cho_factor).
    t = np.array([0.0, 0.0, 1.0, 2.0])
    like = _make_gp_likelihood(t, np.zeros(4), np.zeros(4), jit=0.0, kernel_name="QuasiPer")

    with pytest.warns(RuntimeWarning, match="Non-positive definite kernel"):
        lp = like.logprob()
    assert lp == -np.inf


def test_gp_logprob_returns_neg_inf_for_nonfinite_covariance_on_numpy2():
    """A covariance matrix containing NaN/inf must emit a RuntimeWarning and
    return -np.inf rather than crashing in the except clause on NumPy 2.x."""
    t = np.array([0.0, 1.0, 2.0, 3.0])
    like = _make_gp_likelihood(t, np.zeros(4), np.ones(4), jit=1.0, kernel_name="SqExp")
    like.vector.vector[like.vector.indices["gp_length_j"]][0] = 0.0

    with pytest.warns(RuntimeWarning, match="Non-positive definite kernel"):
        lp = like.logprob()
    assert lp == -np.inf
