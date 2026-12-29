from collections import OrderedDict
from types import SimpleNamespace

import numpy as np

import radvel.driver
from radvel.api import drivers_adapter


def test_infinite_statistics_survive_the_status_file(tmp_path):
    """AICc is inf when there are not more measurements than free parameters + 1."""
    statfile = str(tmp_path / 'x.stat')
    stats = [{'AICc': (np.round(np.inf, 2), ''), 'BIC': (np.float64(-np.inf), ''), 'RMS': (np.float64(np.nan), '')}]
    radvel.driver.save_status(statfile, 'ic_compare', {'ic': stats})
    text = radvel.driver.load_status(statfile).get('ic_compare', 'ic').replace('-inf', '-np.inf')
    loaded = eval(text, vars(radvel.driver))
    assert loaded[0]['AICc'][0] == np.inf
    assert loaded[0]['BIC'][0] == -np.inf
    assert np.isnan(loaded[0]['RMS'][0])


def test_api_run_ic_compare_handles_inf_and_nan(tmp_path, monkeypatch):
    """API drivers_adapter.run_ic_compare must eval inf and nan in ic_compare status."""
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
