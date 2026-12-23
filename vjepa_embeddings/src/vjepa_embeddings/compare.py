"""Compare an existing legacy cache to a new cache on identical inputs."""
import argparse
import json
from pathlib import Path
import numpy as np
from .cache import verify_cache, REQUIRED_KEYS

def compare(old,new,atol=1e-4,rtol=1e-4,fields=REQUIRED_KEYS):
    """Exact for integer/bool fields, allclose for float. `fields` limits which fields
    must agree (all are still reported): e.g. traj_full frame_idx real for a mask-free
    video run against a masks-run cache."""
    old,new = Path(old),Path(new)
    verify_cache(old); verify_cache(new)
    for name in ("units.json",):
        if json.loads((old/name).read_text()) != json.loads((new/name).read_text()):
            raise ValueError("Unit manifests differ")
    np.testing.assert_array_equal(np.load(old/"fov_mask.npy"),np.load(new/"fov_mask.npy"))
    worst = {k:0. for k in REQUIRED_KEYS}
    fails, other = [], []
    for p in sorted((old/"emb").glob("*.npz")):
        with np.load(p) as a,np.load(new/"emb"/p.name) as b:
            for k in REQUIRED_KEYS:
                x,y=a[k],b[k]
                if x.shape!=y.shape:
                    fails.append(f"{p.name}:{k} shape")
                    continue
                worst[k]=max(worst[k],float(np.max(np.abs(x.astype(float)-y.astype(float)))))
                exact = k in ("valid","frame_idx","real","k_anat")
                ok = np.array_equal(x,y) if exact else np.allclose(x,y,rtol=rtol,atol=atol)
                if not ok:
                    (fails if k in fields else other).append(f"{p.name}:{k}")
    print(json.dumps({"max_abs_diff":worst,"atol":atol,"rtol":rtol,"checked_fields":list(fields),
                      "n_failed_fields":len(fails),"failed_fields":fails,
                      "differing_unchecked_fields":other},indent=2))
    return not fails

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--old",required=True)
    p.add_argument("--new",required=True)
    p.add_argument("--atol",type=float,default=1e-4)
    p.add_argument("--rtol",type=float,default=1e-4)
    p.add_argument("--fields",nargs="+",choices=REQUIRED_KEYS,default=list(REQUIRED_KEYS))
    a=p.parse_args()
    raise SystemExit(0 if compare(a.old,a.new,a.atol,a.rtol,a.fields) else 1)

if __name__=="__main__":
    main()
