from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

import radvel.driver

# Every radvel.api import sits inside a function so the base `test` matrix,
# which installs no extras, can still collect this module.
pytestmark = pytest.mark.api


def test_api_run_ic_compare_handles_inf_and_nan(tmp_path, monkeypatch):
    """API drivers_adapter.run_ic_compare must eval inf and nan in ic_compare status."""
    from radvel.api import drivers_adapter

    statfile = tmp_path / 'x.stat'
    stats = [OrderedDict([
        ('AICc', (np.float64(np.inf), '')),
        ('BIC', (np.float64(-np.inf), '')),
        ('RMS', (np.float64(np.nan), '')),
    ])]

    def fake_ic_compare(args):
        radvel.driver.save_status(str(statfile), 'ic_compare', {'ic': stats})

    monkeypatch.setattr(radvel.driver, 'ic_compare', fake_ic_compare)
    record = SimpleNamespace(
        setup_py=tmp_path / 'setup.py',
        outputdir=tmp_path,
        stat_file=statfile,
        run_id='testrun',
    )
    res = drivers_adapter.run_ic_compare(record, types=['trend'])
    assert res['statsdicts'][0]['AICc'][0] == np.inf
    assert res['statsdicts'][0]['BIC'][0] == -np.inf
    assert np.isnan(res['statsdicts'][0]['RMS'][0])
