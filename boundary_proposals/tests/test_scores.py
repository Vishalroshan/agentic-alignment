import numpy as np
from boundary_proposals.propose import score_field
from boundary_proposals.numerics import rbf_mmd, nms

def test_boundary_score_parity():
    rng = np.random.default_rng(3)
    t = np.arange(.1,120,.5)
    X = rng.normal(size=(len(t),12))
    bt = np.arange(2.,120.,2.)
    got, nl,nr,_,need = score_field(t,X,bt,.8)
    expected = []
    for b in bt:
        L = X[(t>=b-16)&(t<b)]
        R = X[(t>=b)&(t<b+16)]
        expected.append(rbf_mmd(L,R,.8) if min(len(L),len(R))>=need else np.nan)
    np.testing.assert_allclose(got,expected,rtol=0,atol=0,equal_nan=True)
    peaks=nms(bt,got,8.)
    assert all(abs(bt[a]-bt[b])>=8 for i,a in enumerate(peaks) for b in peaks[i+1:])



def test_plot_smoke(tmp_path):
    import pytest
    pytest.importorskip("matplotlib")
    from boundary_proposals.plot import plot_scores
    bt = np.arange(2., 100., 2.)
    s = np.sin(bt / 7) + 1
    s[:3] = np.nan
    plot_scores(tmp_path / "p.png", "x", bt, s, nms(bt, s, 8.), 100.)
    assert (tmp_path / "p.png").stat().st_size > 1000
