import numpy as np
import pytest

import radvel


@pytest.mark.parametrize("basis", ["per tc secosw sesinw logk", "logper tp e w logk"])
@pytest.mark.parametrize("k", [0.3, 0.99, 1.0, 5.0])
def test_positivek_allows_small_amplitudes_in_logk_bases(basis, k):
    params = radvel.Parameters(1, basis=basis)
    for name in basis.split():
        params[name + '1'] = radvel.Parameter(value=0.1)
    params['logk1'] = radvel.Parameter(value=np.log(k))
    vector = radvel.model.Vector(params)
    assert radvel.prior.PositiveKPrior(1)(params, vector) == 0


@pytest.mark.parametrize("k, expected", [(0.3, 0), (-0.3, -np.inf)])
def test_positivek_linear_basis(k, expected):
    params = radvel.Parameters(1, basis='per tp e w k')
    for name in ['per1', 'tp1', 'e1', 'w1']:
        params[name] = radvel.Parameter(value=0.1)
    params['k1'] = radvel.Parameter(value=k)
    vector = radvel.model.Vector(params)
    assert radvel.prior.PositiveKPrior(1)(params, vector) == expected
