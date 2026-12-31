import types

import numpy as np
import pandas as pd

import radvel
import radvel.driver
from radvel.report import RadvelReport, TexTable


def test_parameter_table_lists_fitting_basis_and_units():
    basis = 'per tc secosw sesinw k'
    rng = np.random.default_rng(0)
    params = radvel.Parameters(1, basis=basis)
    values = dict(per1=20., tc1=3., secosw1=0.3, sesinw1=0.3, k1=10., dvdt=0., curv=0., gamma_hires=0., jit_hires=0.)
    for name, value in values.items():
        params[name] = radvel.Parameter(value=value, vary=name in ('secosw1', 'sesinw1'))
    model = radvel.RVModel(params)
    t = np.linspace(0, 100, 40)
    like = radvel.likelihood.RVLikelihood(
        model, t, model(t) + rng.normal(size=40), np.ones(40), suffix='_hires')
    post = radvel.posterior.Posterior(radvel.likelihood.CompositeLikelihood([like]))
    chains = pd.DataFrame({name: rng.normal(0.3, 0.02, 500) for name in ('secosw1', 'sesinw1')})
    chains['lnprobability'] = 0.
    post, _, chains = radvel.driver.sampling_postprocessing(post, chains)
    setup = types.SimpleNamespace(starname='test', nplanets=1, fitting_basis=basis)
    tex = TexTable(RadvelReport(setup, post, chains, 1, 1, 1, 1)).tab_params()
    assert tex.count(r'\sqrt{e}\cos{\omega}') == 1
    assert tex.count(r'\sqrt{e}\sin{\omega}') == 1
    rows = [line for line in tex.split('\n') if 'hires' in line]
    assert len(rows) == 2 and all('m' in row.split('&')[-1] for row in rows)
