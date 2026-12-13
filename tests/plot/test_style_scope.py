"""A publication figure can share an interpreter with another plotting stack."""

import matplotlib as mpl
import pytest

from chemparseplot.plot import publication_style


def test_nested_style_is_restored_on_error():
    with mpl.rc_context({"figure.dpi": 81, "axes.linewidth": 2.7}):
        with pytest.raises(RuntimeError, match="abort"):
            with publication_style():
                assert mpl.rcParams["figure.dpi"] == 150
                assert mpl.rcParams["axes.linewidth"] == 0.8
                with publication_style(journal="acs"):
                    pass
                assert mpl.rcParams["axes.linewidth"] == 0.8
                raise RuntimeError("abort")
        assert mpl.rcParams["figure.dpi"] == 81
        assert mpl.rcParams["axes.linewidth"] == 2.7
