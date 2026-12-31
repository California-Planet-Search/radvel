import numpy as np
import pytest

import radvel


def test_predict_does_not_depend_on_sign_of_jitter():
    """The likelihood only sees jit**2, so a fit without bounds can end at jit < 0."""
    pytest.importorskip('celerite')
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 100, 40))
    vel = rng.normal(size=40)
    predictions = []
    for jit in (0.5, -0.5):
        params = radvel.Parameters(1, basis='per tc secosw sesinw k')
        values = dict(per1=20., tc1=3., secosw1=0., sesinw1=0., k1=0., gamma=0., jit=jit,
                      gp_B=9., gp_C=0.3, gp_L=15., gp_Prot=9.)
        for name, value in values.items():
            params[name] = radvel.Parameter(value=value)
        like = radvel.likelihood.CeleriteLikelihood(
            radvel.RVModel(params), t, vel, np.ones(40), hnames=['gp_B', 'gp_C', 'gp_L', 'gp_Prot'])
        predictions.append(like.predict(np.linspace(0, 100, 11)))
    np.testing.assert_allclose(predictions[1], predictions[0])
