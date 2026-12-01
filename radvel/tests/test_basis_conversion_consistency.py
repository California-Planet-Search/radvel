import numpy as np
import pytest

import radvel
import radvel.basis


FITTABLE_BASES = [b for b in radvel.basis.BASIS_NAMES if b != "per tc tp e w k"]


def _make_two_planet_synth_params():
    params = radvel.Parameters(2, basis="per tp e w k")
    params["per1"] = radvel.Parameter(value=12.345)
    params["tp1"] = radvel.Parameter(value=2455002.1)
    params["e1"] = radvel.Parameter(value=0.35)
    params["w1"] = radvel.Parameter(value=1.1)
    params["k1"] = radvel.Parameter(value=18.5)
    params["per2"] = radvel.Parameter(value=45.6)
    params["tp2"] = radvel.Parameter(value=2455015.0)
    params["e2"] = radvel.Parameter(value=0.2)
    params["w2"] = radvel.Parameter(value=-2.3)
    params["k2"] = radvel.Parameter(value=7.2)
    params["dvdt"] = radvel.Parameter(value=0.0, vary=False)
    params["curv"] = radvel.Parameter(value=0.0, vary=False)
    return params


def test_logper_tp_e_w_logk_does_not_overwrite_tp_with_tc():
    """Converting to 'logper tp e w logk' must not add spurious 'tc' keys
    that overwrite 'tp' in Vector and shift orbital phase."""
    t = np.linspace(2455000.0, 2455060.0, 60)
    p_synth = _make_two_planet_synth_params()
    rv_ref = radvel.RVModel(p_synth)(t)

    p_conv = p_synth.basis.to_any_basis(p_synth, "logper tp e w logk")

    assert "tc1" not in p_conv
    assert "tc2" not in p_conv
    expected_keys = {
        f"{k}{i}" for i in (1, 2) for k in "logper tp e w logk".split()
    } | {"dvdt", "curv"}
    assert set(p_conv.keys()) == expected_keys

    rv_conv = radvel.RVModel(p_conv)(t)
    np.testing.assert_allclose(rv_conv, rv_ref, rtol=0.0, atol=1e-11)


@pytest.mark.parametrize("src_basis", FITTABLE_BASES)
@pytest.mark.parametrize("dst_basis", FITTABLE_BASES)
def test_pairwise_to_any_basis_preserves_rv_model_and_keys(src_basis, dst_basis):
    """Every pairwise basis conversion via to_any_basis must yield a valid
    RVModel with exact target-basis keys, boolean vary flags, and identical RVs."""
    t = np.linspace(2455000.0, 2455050.0, 40)
    p_synth = _make_two_planet_synth_params()
    rv_ref = radvel.RVModel(p_synth)(t)

    p_src = p_synth.basis.to_any_basis(p_synth, src_basis)
    p_dst = p_src.basis.to_any_basis(p_src, dst_basis)

    expected_keys = {
        f"{k}{i}" for i in (1, 2) for k in dst_basis.split()
    } | {"dvdt", "curv"}
    assert set(p_dst.keys()) == expected_keys
    for key, par in p_dst.items():
        assert isinstance(par.vary, (bool, np.bool_)), f"{key}.vary={par.vary!r}"

    rv_dst = radvel.RVModel(p_dst)(t)
    np.testing.assert_allclose(rv_dst, rv_ref, rtol=0.0, atol=1e-10)
