import numpy as np
import torch
from scipy.ndimage import binary_dilation
from vjepa_embeddings.tokens import dilate, sample_windows, timestep_valid
from vjepa_embeddings.extract import pool_by

def test_dilation_exact():
    rng = np.random.default_rng(2)
    m = rng.random((3,100,100)) > .95
    y,x = np.ogrid[-3:4,-3:4]
    disk = x*x+y*y <= 9
    expected = np.stack([binary_dilation(a,structure=disk) for a in m])
    np.testing.assert_array_equal(dilate(m,100,.03),expected)


def test_windows():
    windows = sample_windows(1500,30,4)
    assert len(windows)==4
    assert sum(real.sum() for _,real in windows)==200
    assert sum(timestep_valid(real,np.full(32,100)).sum() for _,real in windows)==100


def test_pool():
    Z = torch.arange(24,dtype=torch.float32).reshape(6,4)
    keep = torch.tensor([0,1,2,576,577,578])
    sel = torch.tensor([True,False,True,False,False,False])
    out,cnt = pool_by(Z,keep,sel,576,2)
    torch.testing.assert_close(out[0],(Z[0]+Z[2])/2)
    assert cnt.tolist()==[2,0]
    assert not out[1].any()


def test_preprocess_chunk_parity():
    from vjepa_embeddings.encoder import Encoder
    import torch.nn.functional as F
    obj = Encoder.__new__(Encoder)
    obj.device=torch.device("cpu")
    obj.mean=torch.tensor([.485,.456,.406]).view(1,3,1,1,1)
    obj.std=torch.tensor([.229,.224,.225]).view(1,3,1,1,1)
    frames=np.random.default_rng(5).integers(0,256,size=(17,35,35,3),dtype=np.uint8)
    x=torch.from_numpy(frames).permute(3,0,1,2).float().div_(255.)
    x=F.interpolate(x.permute(1,0,2,3),size=(384,384),mode="bilinear",
                    align_corners=False,antialias=True).permute(1,0,2,3)[None]
    torch.testing.assert_close(obj.preprocess(frames),(x-obj.mean)/obj.std,atol=0,rtol=0)
