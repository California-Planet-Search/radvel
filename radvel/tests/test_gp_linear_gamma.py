import numpy as np
import pytest

import radvel

KERNELS = {
    'QuasiPer': dict(gp_per=9., gp_perlength=0.5, gp_explength=15., gp_amp=3.),
    'Celerite': dict(gp_B=9., gp_C=0.3, gp_L=15., gp_Prot=9.),
}


def _likelihood(kernel, gamma, linear):
    rng = np.random.default_rng(0)
    t = np.sort(rng.uniform(0, 100, 40))
    params = radvel.Parameters(1, basis='per tc secosw sesinw k')
    values = dict(per1=20., tc1=3., secosw1=0.1, sesinw1=0.2, k1=10., jit=0.5, **KERNELS[kernel])
    for name, value in values.items():
        params[name] = radvel.Parameter(value=value, vary=False)
    params['gamma'] = radvel.Parameter(value=gamma, vary=not linear, linear=linear)
    model = radvel.RVModel(params)
    cls = radvel.likelihood.CeleriteLikelihood if kernel == 'Celerite' else radvel.likelihood.GPLikelihood
    return cls(model, t, model(t) + rng.normal(size=40) + 5., np.ones(40), hnames=list(KERNELS[kernel]))


@pytest.mark.parametrize("kernel", list(KERNELS))
def test_linear_gamma_is_marginalized(kernel):
    if kernel == 'Celerite':
        pytest.importorskip('celerite')
    gammas = np.linspace(-20, 30, 2001)
    like = _likelihood(kernel, 0., linear=False)
    lnl = []
    for gamma in gammas:
        like.vector.vector[like.gamma_index][0] = gamma
        lnl.append(like.logprob())
    lnl = np.array(lnl)
    expected = lnl.max() + np.log(np.sum(np.exp(lnl - lnl.max())) * (gammas[1] - gammas[0]))

    linear = _likelihood(kernel, 0., linear=True)
    residuals = linear.residuals()  # gamma has to be solved for here too
    gamma = linear.vector.vector[linear.gamma_index][0]
    assert gamma == pytest.approx(gammas[np.argmax(lnl)], abs=0.03)
    assert linear.logprob() == pytest.approx(expected, abs=1e-6)
    np.testing.assert_allclose(residuals, linear.residuals())
