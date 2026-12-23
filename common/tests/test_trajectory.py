import numpy as np
import pytest
from alignment_common.trajectory import save_trajectory, load_trajectory
from alignment_common.timeline import build_units


def test_roundtrip(tmp_path):
    t = np.array([.1, .6, 1.1]); X = np.eye(3)
    p = tmp_path / "traj.npz"
    save_trajectory(p, t, X)
    a,b = load_trajectory(p)
    np.testing.assert_array_equal(a,t)
    np.testing.assert_array_equal(b,X)
    with pytest.raises(FileExistsError):
        save_trajectory(p,t,X)


def test_invalid_artifacts(tmp_path):
    for t,X in [([1,0], np.eye(2)), ([0,1], np.ones((2,2))), ([0,1], np.array([[1.,0.],[np.nan,0.]]))]:
        with pytest.raises(ValueError):
            save_trajectory(tmp_path/"bad.npz",t,X)
        assert not (tmp_path/"bad.npz").exists()
