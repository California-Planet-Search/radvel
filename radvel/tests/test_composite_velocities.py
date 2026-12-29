import numpy as np

import radvel


def test_composite_likelihood_keeps_input_velocities():
    params = radvel.Parameters(1, basis='per tc secosw sesinw k')
    for name, value in dict(per1=20., tc1=3., secosw1=0., sesinw1=0., k1=0.,
                            gamma_a=5., gamma_b=100., jit_a=0., jit_b=0.).items():
        params[name] = radvel.Parameter(value=value)
    model = radvel.RVModel(params)
    t = np.arange(10.)
    likes = [radvel.likelihood.RVLikelihood(model, t, np.full(10, vel), np.ones(10), suffix=suffix)
             for vel, suffix in ((6., '_a'), (102., '_b'))]
    composite = radvel.likelihood.CompositeLikelihood(likes)
    np.testing.assert_array_equal(composite.y, np.repeat([6., 102.], 10))
    np.testing.assert_allclose(composite.residuals(), np.repeat([1., 2.], 10))
