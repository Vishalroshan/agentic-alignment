"""Tissues of one frame: DINOv2 proposes pieces, SAM2 groups and draws them.

segment_regions(frame, fov, tool, ...) splits the view into continuous
tissues, the instrument (if given) being its own region:
  1. DINOv2 (ViT-B/14 with registers) embeds the view as a grid of 14 px
     patches; DINOv2's depth model (ViT-B/14 DPT, NYU weights) gives each
     patch a relative depth.
  2. Each tissue patch gets z = [alpha f, beta d, gamma (x, y)] (embed): its
     features f (what looks alike), depth d (what lies at a similar depth)
     and position (what is close by), each block scaled to the same spread
     first. k-means on z, a 3x3 majority filter, stray pieces merged into the
     largest piece they touch (merge_strays) and neighbouring regions joined
     when they look alike as a whole with no depth jump along their border
     (merge_similar).
  3. SAM2 groups the regions into tissues: lighting falls off with distance,
     so the near and far parts of one wall can land in different clusters,
     while SAM2 sees one object. Each region probes SAM2 freely (sam2_probe);
     touching regions whose probes cover each other, and that DINOv2 does not
     find clearly different, form one tissue (group_regions).
  4. One SAM2 mask per tissue (points inside its regions, negatives in the
     regions around it and on the instrument), made continuous with the
     instrument on top (continuous_map).
tests/dinov2_sam2_tissue_seg.py draws every stage on sample frames;
03_tissue_mask.py takes its tissue candidates from here. Depth from an
indoor-trained model is only relative; the weights and thresholds were
chosen by eye on 10 frames of clips 1-5.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))
from _project import ROOT  # noqa: E402  project root; puts every code folder on sys.path
from dataclasses import dataclass

import cv2
import numpy as np
from scipy import ndimage
from scipy.cluster.vq import kmeans2

import auto_tissue_segmentation as ats
import prompt_geometry as pg

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet, as DINOv2 was trained
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass
class RegionConfig:
    k: int = 6                  # clusters per frame
    grid: int = 46              # DINOv2 patches per side (14 px each)
    min_patches: int = 8        # smaller cluster pieces are merged into a neighbour
    alpha: float = 1.0          # weight of the DINOv2 features
    beta: float = 1.0           # weight of the relative depth
    gamma: float = 0.5          # weight of the patch position
    join_feat: float = 1.3      # join look-alike neighbours (0 = no joining) ...
    join_depth: float = 2.5     # ... without a depth jump at their border
    sam2_grouping: bool = True  # group regions into tissues with SAM2
    link_frac: float = 0.6      # ... when their probes cover this much of each other
    look_max: float = 2.0       # ... unless DINOv2 finds them clearly different
    tool_cover: float = 0.3     # patches at least this much instrument are instrument
    seed: int = 0


# --------------------------------------------------------------------------
# models


def load_dinov2(name="dinov2_vitb14_reg", device="cuda"):
    import torch
    return torch.hub.load("facebookresearch/dinov2", name, trust_repo=True).eval().to(device)


def load_depther(name="dinov2_vitb14_dd", weights="NYU", device="cuda"):
    """A DINOv2 depth model from torch.hub, in eval mode on `device`."""
    import torch
    # The depth-head checkpoints keep numpy numbers in their training metadata,
    # which torch >= 2.6 refuses in weights-only loading; allow just those
    # plain numpy types instead of loading with weights_only=False.
    numpy_types = [np.core.multiarray.scalar, np.dtype] + [
        getattr(np.dtypes, n) for n in ("Float32DType", "Float64DType", "Int64DType")
        if hasattr(np.dtypes, n)]
    with torch.serialization.safe_globals(numpy_types):
        model = torch.hub.load("facebookresearch/dinov2", name, weights=weights, trust_repo=True)
    return model.eval().to(device)


def predict_depth(model, crop_bgr, device="cuda"):
    """Depth map (model units) of a BGR image, at its own size."""
    import torch
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
    x = torch.from_numpy(((rgb - MEAN) / STD).transpose(2, 0, 1))[None].to(device)
    with torch.inference_mode():
        return model.whole_inference(x, None, rescale=True)[0, 0].float().cpu().numpy()


def dino_features(model, rgb_crop, grid, device):
    """L2-normalised patch embeddings, (grid, grid, C), of the crop resized to 14*grid px."""
    import torch
    side = 14 * grid
    img = cv2.resize(rgb_crop, (side, side), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1))[None].to(device)
    with torch.inference_mode():
        f = model.forward_features(x)["x_norm_patchtokens"][0].float()
    f = torch.nn.functional.normalize(f, dim=-1)
    return f.cpu().numpy().reshape(grid, grid, -1)


# --------------------------------------------------------------------------
# patch level


def embed(feats, depth, valid, alpha=1.0, beta=0.0, gamma=0.0, dims=32):
    """Clustering vectors z = [alpha f, beta d, gamma (x, y)] of the valid patches.

    Each block is first scaled to unit total variance over these patches, so
    the weights are each cue's relative say: f = DINOv2 features reduced to
    `dims` PCA components and L2-normalised (what looks alike); d = relative
    depth clipped to its 2nd-98th percentile and z-scored (what lies at a
    similar depth); (x, y) = patch centres, each axis z-scored and divided by
    sqrt(2) (what is close by). Returns (z, PCA projection of the features).
    """
    f = feats[valid]
    f = f - f.mean(axis=0)
    _, _, vt = np.linalg.svd(f, full_matrices=False)
    proj = f @ vt[:dims].T
    unit = proj / (np.linalg.norm(proj, axis=1, keepdims=True) + 1e-9)
    blocks = [alpha * unit / np.sqrt(unit.var(axis=0).sum() + 1e-12)]
    if beta and depth is not None:
        d = depth[valid]
        d = np.clip(d, *np.percentile(d, [2, 98]))
        blocks.append(beta * ((d - d.mean()) / (d.std() + 1e-9))[:, None])
    if gamma:
        ys, xs = np.nonzero(valid)
        xy = np.column_stack([(xs + 0.5) / valid.shape[1], (ys + 0.5) / valid.shape[0]])
        blocks.append(gamma * (xy - xy.mean(axis=0)) / (xy.std(axis=0) + 1e-9) / np.sqrt(2))
    return np.hstack(blocks), proj


def cluster(z, valid, k, seed):
    """k-means on the patch vectors z; label grid with -1 outside the view."""
    _, labels = kmeans2(z.astype(np.float64), k, minit="++", seed=seed)
    grid = np.full(valid.shape, -1, int)
    grid[valid] = labels
    return grid


def patch_depth(depth, view, g):
    """Mean depth of each patch of a grid x grid split, over in-view pixels only."""
    view = view.astype(np.float32)
    num = cv2.resize(depth * view, (g, g), interpolation=cv2.INTER_AREA)
    den = cv2.resize(view, (g, g), interpolation=cv2.INTER_AREA)
    return num / np.maximum(den, 1e-6)


def majority(lab, k):
    """3x3 majority filter of a label grid (-1 = outside, kept); ties keep the own label."""
    g = lab.shape
    onehot = np.zeros(g + (k,), np.float32)
    inside = lab >= 0
    onehot[inside, lab[inside]] = 1
    pad = np.pad(onehot, ((1, 1), (1, 1), (0, 0)))
    counts = sum(pad[dy:dy + g[0], dx:dx + g[1]] for dy in range(3) for dx in range(3))
    return np.where(inside, (counts + 0.5 * onehot).argmax(-1), -1)


def pieces(lab, k):
    """Connected pieces (4-connected) of every cluster: (piece-id grid, sizes, cluster of each)."""
    pid, sizes, owner = np.full(lab.shape, -1, int), [], []
    for c in range(k):
        comp, n = ndimage.label(lab == c)
        for j in range(1, n + 1):
            m = comp == j
            pid[m] = len(sizes)
            sizes.append(int(m.sum()))
            owner.append(c)
    return pid, np.array(sizes), owner


def merge_strays(lab, k, min_patches):
    """Merge every cluster piece smaller than min_patches into the cluster of
    the largest piece it touches (4-adjacent), smallest first, until no stray
    touches another piece (one enclosed by out-of-view cells stays). Every
    region is then one continuous piece. Returns (label grid, pieces merged)."""
    lab, merged = lab.copy(), 0
    while True:
        pid, sizes, owner = pieces(lab, k)
        move = None
        for s in np.argsort(sizes, kind="stable"):
            if sizes[s] >= min_patches:
                break
            m = pid == s
            around = pid[ndimage.binary_dilation(m) & ~m]
            around = set(around[around >= 0].tolist())
            if around:
                move = (m, owner[max(around, key=lambda j: sizes[j])])
                break
        if move is None:
            return lab, merged
        lab[move[0]] = move[1]
        merged += 1


def merge_similar(pid, owner, unit, dz, tau_f=1.3, tau_d=2.5, min_pairs=3):
    """Join neighbouring regions that look alike and have no depth step at their border.

    pid: region id per patch (-1 = none); owner[i]: cluster of region i; unit:
    L2-normalised features per patch (grid x grid x D); dz: z-scored depth per
    patch. Two touching regions are joined when
      - they look alike as a whole: the distance 1 - cos between their mean
        features is at most tau_f times their spread (mean 1 - cos of their
        patches to their own mean). Compared region to region, because
        appearance changes gradually at most borders, so patches across a
        border between different tissues still look alike pairwise;
      - their border has no depth jump: over its pairs of 4-adjacent patches
        (at least min_pairs), the median |dz_p - dz_q| is at most tau_d times
        its median over pairs inside regions. Compared locally, because one
        sloping wall spans a range of depths but changes smoothly.
    That is the same tissue, like a sloping wall k-means cut into depth bands.
    Defaults chosen by eye on the 10 sample frames: same-tissue pairs scored
    below ~1 on appearance, different tissues above ~2; at 1.6 distinct
    structures (a bloody dissection area and a wall) started to merge.
    Pairs are joined most alike first, re-checking after each join; the
    joined region keeps the larger one's id and cluster. Returns (pid, joins).
    """
    g0, g1 = pid.shape
    idx = np.arange(g0 * g1).reshape(g0, g1)
    p = np.concatenate([idx[:, :-1].ravel(), idx[:-1, :].ravel()])
    q = np.concatenate([idx[:, 1:].ravel(), idx[1:, :].ravel()])
    pid = pid.copy()
    flat = pid.ravel()                                # a view: follows the joins
    keep = (flat[p] >= 0) & (flat[q] >= 0)
    p, q = p[keep], q[keep]
    feats = unit.reshape(g0 * g1, -1)
    dd = np.abs(dz.ravel()[p] - dz.ravel()[q])
    inside = flat[p] == flat[q]
    if inside.sum() < 10:
        return pid, 0
    ref_d = np.median(dd[inside]) + 1e-9

    def look(i):
        """Mean feature direction of region i and its spread around it."""
        f = feats[flat == i]
        mean = f.mean(axis=0)
        mean /= np.linalg.norm(mean) + 1e-9
        return mean, float(np.mean(1.0 - f @ mean))

    joins = 0
    while True:
        a, b = flat[p], flat[q]
        border = a != b
        lo, hi = np.minimum(a, b)[border], np.maximum(a, b)[border]
        bd = dd[border]
        looks = {i: look(i) for i in set(lo.tolist()) | set(hi.tolist())}
        best = None
        for i, j in set(zip(lo.tolist(), hi.tolist())):
            sel = (lo == i) & (hi == j)
            if sel.sum() < min_pairs:
                continue
            (mi, si), (mj, sj) = looks[i], looks[j]
            sf = (1.0 - float(mi @ mj)) / (0.5 * (si + sj) + 1e-9)
            sd = np.median(bd[sel]) / ref_d
            if sf <= tau_f and sd <= tau_d and (best is None or max(sf / tau_f, sd / tau_d) < best[0]):
                best = (max(sf / tau_f, sd / tau_d), i, j)
        if best is None:
            return pid, joins
        _, i, j = best
        big, small = (i, j) if (pid == i).sum() >= (pid == j).sum() else (j, i)
        pid[pid == small] = big
        joins += 1


def regions_from(pid, owner):
    """Regions from a region-id grid: dicts with cluster and patch mask, the
    re-indexed region-id grid and adjacency sets (4-adjacent patches)."""
    regions, rid = [], np.full(pid.shape, -1, int)
    for i in np.unique(pid[pid >= 0]):
        m = pid == i
        rid[m] = len(regions)
        regions.append({"cluster": owner[i], "patches": m})
    adj = [set() for _ in regions]
    for a, b in ((rid[:, :-1], rid[:, 1:]), (rid[:-1, :], rid[1:, :])):
        touch = (a >= 0) & (b >= 0) & (a != b)
        for i, j in zip(a[touch], b[touch]):
            adj[i].add(j)
            adj[j].add(i)
    return regions, rid, adj


def patch_regions(feats, depth_grid, valid, toolpatch, cfg):
    """The patch-level steps: embed, cluster, smooth, merge strays, join
    look-alike neighbours without a depth step. Instrument patches are left
    out (-1). cfg: a RegionConfig (or anything with its fields). Returns a
    dict with the cluster grid, region-id grid, regions, adjacency, PCA
    projection, the tissue patches and the merge counts."""
    tissue = valid & ~toolpatch
    z, proj = embed(feats, depth_grid, tissue, cfg.alpha, cfg.beta, cfg.gamma)
    lab = majority(cluster(z, tissue, cfg.k, cfg.seed), cfg.k)
    lab, n_strays = merge_strays(lab, cfg.k, cfg.min_patches)
    pid, _, owner = pieces(lab, cfg.k)
    n_joins = 0
    if cfg.join_feat > 0 and cfg.join_depth > 0:
        unit = np.zeros(valid.shape + (proj.shape[1],))
        unit[tissue] = proj / (np.linalg.norm(proj, axis=1, keepdims=True) + 1e-9)
        d = depth_grid[tissue]
        dz = np.zeros(valid.shape)
        dz[tissue] = (d - d.mean()) / (d.std() + 1e-9)
        pid, n_joins = merge_similar(pid, owner, unit, dz, cfg.join_feat, cfg.join_depth)
    regions, rid, adj = regions_from(pid, owner)
    return {"lab": lab, "rid": rid, "regions": regions, "adj": adj, "proj": proj,
            "tissue": tissue, "n_strays": n_strays, "n_joins": n_joins}


# --------------------------------------------------------------------------
# pixel level


def interior_points(mask, n=3):
    """Up to n points (x, y) inside mask: the deepest one, then farthest-point
    spread over pixels at least half as deep."""
    dt = ndimage.distance_transform_edt(mask)
    depth = dt.max()
    if depth <= 0:
        return []
    ys, xs = np.nonzero(dt >= 0.5 * depth)
    cand = np.column_stack([xs, ys]).astype(float)
    y0, x0 = np.unravel_index(dt.argmax(), dt.shape)
    pts = [np.array([x0, y0], float)]
    for _ in range(n - 1):
        d = np.min([np.hypot(*(cand - p).T) for p in pts], axis=0)
        if d.max() < depth:  # the region is compact: one more point adds nothing
            break
        pts.append(cand[d.argmax()])
    return [(float(x), float(y)) for x, y in pts]


def continuous_map(regions, shape):
    """Final pixel labels from the regions' SAM2 masks, one continuous piece each.

    Masks are painted largest first (-1 = unlabelled); "fixed" regions (the
    step-1 instrument) last, on top, kept whole and never merged into. Each
    other region keeps its piece (8-connected, counting connections through
    the instrument, which only hides the tissue behind it) that overlaps its
    DINOv2 region most; its other pieces are strays, merged smallest first
    into the largest region they touch. A stray touching only unlabelled
    pixels becomes unlabelled. Returns (label map, stray pieces merged).
    """
    eight = np.ones((3, 3), bool)
    labels = np.full(shape, -1, int)
    done = [i for i, r in enumerate(regions) if r["sam"] is not None]
    fixed = {i for i in done if regions[i].get("fixed")}
    for i in sorted(set(done) - fixed, key=lambda i: -regions[i]["sam"].sum()) + sorted(fixed):
        labels[regions[i]["sam"]] = i
    # The instrument only hides the tissue behind it: pieces of a region that
    # connect through it count as one piece.
    see_through = np.isin(labels, list(fixed))
    strays = []
    for i in set(done) - fixed:
        own = labels == i
        comp, n = ndimage.label(own | see_through, structure=eight)
        comp[~own] = 0
        ids = np.unique(comp[own])
        if len(ids) <= 1:
            continue
        overlap = np.asarray(ndimage.sum(regions[i]["mask"], comp, ids))
        size = np.asarray(ndimage.sum(own, comp, ids))
        keep = ids[np.argmax(overlap)] if overlap.max() > 0 else ids[np.argmax(size)]
        for j in ids[ids != keep]:
            m = comp == j
            labels[m] = -2
            strays.append(m)
    merged = 0
    pending = sorted(strays, key=lambda m: m.sum())
    while pending:
        waiting = []
        for m in pending:
            around = labels[ndimage.binary_dilation(m, structure=eight) & ~m]
            around = set(around[around >= 0].tolist()) - fixed
            if around:
                labels[m] = max(around, key=lambda lab: (labels == lab).sum())
                merged += 1
            else:
                waiting.append(m)
        if len(waiting) == len(pending):
            for m in waiting:
                labels[m] = -1
            break
        pending = waiting
    return labels, merged


def sam2_probe(predictor, r, fov, not_tool, min_area, max_frac):
    """SAM2's idea of the object region r belongs to.

    SAM2 gets r's positive points and no negatives in its neighbours (only on
    the instrument, if r touches it), so it is free to extend r to the whole
    object. Of its outputs (clipped to the view, minus the instrument), the
    best-scoring one that covers at least half of r and at most max_frac of
    the view -- not the whole cavity. None if no output qualifies.
    """
    if not r["pos"]:
        return None
    points = ([pg.PromptPoint(x, y, 1, "cluster", 0) for x, y in r["pos"]]
              + [pg.PromptPoint(x, y, 0, "instrument", 0) for x, y in r["tool_neg"]])
    masks, scores = ats.sam2_predict(predictor, points, min_area)
    own, view_area, best = int(r["mask"].sum()), int(fov.sum()), None
    for m, s in zip(masks, scores):
        m = m & fov & not_tool
        if own and (m & r["mask"]).sum() >= 0.5 * own and m.sum() <= max_frac * view_area:
            if best is None or s > best[1]:
                best = (m, float(s))
    return None if best is None else best[0]


def region_looks(proj, tissue, rid, adj):
    """How different touching regions look to DINOv2: for each pair (a, b),
    the distance 1 - cos between their mean features over their mean spread
    (as in merge_similar)."""
    unit = np.zeros(tissue.shape + (proj.shape[1],))
    unit[tissue] = proj / (np.linalg.norm(proj, axis=1, keepdims=True) + 1e-9)
    looks = []
    for i in range(len(adj)):
        f = unit[rid == i]
        m = f.mean(axis=0)
        m /= np.linalg.norm(m) + 1e-9
        looks.append((m, float(np.mean(1.0 - f @ m))))
    return {(a, b): (1.0 - float(looks[a][0] @ looks[b][0]))
            / (0.5 * (looks[a][1] + looks[b][1]) + 1e-9)
            for a in range(len(adj)) for b in adj[a]}


def group_regions(cover, adj, link_frac=0.6, look=None, look_max=2.0):
    """Regions SAM2 sees as one object, as groups of region indices.

    cover[(a, b)]: share of region b's DINOv2 mask inside a's SAM2 probe
    (absent when a has no probe). Touching regions a and b link when both
    cover[(a, b)] and cover[(b, a)] are at least link_frac -- mutual, so one
    large probe cannot swallow a distinct small structure whose own probe
    stays on it -- and, if look is given, DINOv2 does not find them clearly
    different: look[(a, b)] (mean-feature distance over spread, as in
    merge_similar) at most look_max. In blood, SAM2's free masks spread over
    distinct structures; same-tissue pairs scored below ~1.6 on look (lighting
    differences included), different tissues above ~2. Groups are the
    connected components of the links, ordered by their first region.
    """
    parent = list(range(len(adj)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, near in enumerate(adj):
        for b in near:
            if (b > a and cover.get((a, b), 0) >= link_frac
                    and cover.get((b, a), 0) >= link_frac
                    and (look is None or look.get((a, b), np.inf) <= look_max)):
                parent[root(a)] = root(b)
    groups = {}
    for i in range(len(adj)):
        groups.setdefault(root(i), []).append(i)
    return sorted(groups.values(), key=min)


def segment_regions(frame, fov, tool, dino, depther, predictor, cfg=None, device="cuda"):
    """Continuous tissues of one BGR frame.

    fov: the circular view (bool); tool: the instrument mask (bool) or None.
    Returns a dict:
      tissues  each with members (region indices, largest first), mask (their
               DINOv2 regions in frame pixels, instrument excluded), pos/neg
               (the final SAM2 prompt points), sam (its SAM2 mask or None),
               iou (with mask), score
      shown    tissues plus the instrument as a "fixed" region, if any
      final    pixel labels: index into shown, -1 = unlabelled; every tissue
               one continuous piece, the instrument on top
      regions  the DINOv2 regions: cluster, patches (grid), mask, pos,
               tool_neg, probe (SAM2's free mask, with grouping)
      group_of region index -> tissue index
    and, for pictures and diagnostics: box (y0, y1, x0, x1 of the view's
    crop), view, feats, depth_grid, valid, toolpatch, patch (patch_regions'
    dict), n_sam_merged.
    """
    cfg = cfg or RegionConfig()
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    ys, xs = np.nonzero(fov)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ch, cw = y1 - y0, x1 - x0
    g = cfg.grid
    view = fov[y0:y1, x0:x1]

    feats = dino_features(dino, rgb[y0:y1, x0:x1], g, device)
    valid = cv2.resize(view.astype(np.float32), (g, g), interpolation=cv2.INTER_AREA) >= 0.5
    toolpatch = np.zeros_like(valid)
    if tool is not None:
        toolpatch = valid & (cv2.resize(tool[y0:y1, x0:x1].astype(np.float32), (g, g),
                                        interpolation=cv2.INTER_AREA) >= cfg.tool_cover)
    depth_grid = patch_depth(predict_depth(depther, frame[y0:y1, x0:x1], device), view, g)
    pr = patch_regions(feats, depth_grid, valid, toolpatch, cfg)
    regions, adj = pr["regions"], pr["adj"]

    def to_frame(patch_mask):
        full = np.zeros(fov.shape, bool)
        full[y0:y1, x0:x1] = cv2.resize(patch_mask.astype(np.uint8), (cw, ch),
                                        interpolation=cv2.INTER_NEAREST).astype(bool)
        return full & fov

    tool_pts = interior_points(tool) if tool is not None else []
    for r in regions:
        r["mask"] = to_frame(r["patches"])
        if tool is not None:
            r["mask"] &= ~tool
        r["pos"] = interior_points(r["mask"])
        # a region against the instrument gets a negative on it
        r["tool_neg"] = []
        if tool_pts and r["pos"] and (ndimage.binary_dilation(r["patches"]) & toolpatch).any():
            r["tool_neg"] = [min(tool_pts, key=lambda q: np.hypot(q[0] - r["pos"][0][0],
                                                                  q[1] - r["pos"][0][1]))]

    predictor.set_image(rgb)
    min_area = 0.001 * fov.sum()
    not_tool = ~tool if tool is not None else np.ones(fov.shape, bool)
    # Which DINOv2 regions are one object? SAM2 probes each one freely and
    # touching regions whose probes cover each other are grouped.
    groups = [[i] for i in range(len(regions))]
    if cfg.sam2_grouping:
        for r in regions:
            r["probe"] = sam2_probe(predictor, r, fov, not_tool, min_area,
                                    ats.EvalConfig().whole_fov_frac)
        cover = {(a, b): (regions[a]["probe"] & regions[b]["mask"]).sum()
                 / max(int(regions[b]["mask"].sum()), 1)
                 for a in range(len(regions)) for b in adj[a] if regions[a]["probe"] is not None}
        look = region_looks(pr["proj"], pr["tissue"], pr["rid"], adj)
        groups = group_regions(cover, adj, cfg.link_frac, look, cfg.look_max)

    # One final SAM2 mask per group: positives in its members, negatives in
    # the regions around it and on the instrument.
    group_of = {i: n for n, members in enumerate(groups) for i in members}
    tissues = []
    for members in groups:
        members = sorted(members, key=lambda i: -regions[i]["mask"].sum())
        union = np.any([regions[i]["mask"] for i in members], axis=0)
        if len(members) == 1:
            pos = regions[members[0]]["pos"]
        else:
            pos = [p for i in members for p in regions[i]["pos"][:2]][:8]
        around = sorted({j for i in members for j in adj[i]} - set(members),
                        key=lambda j: -regions[j]["patches"].sum())[:4]
        neg = [regions[j]["pos"][0] for j in around if regions[j]["pos"]]
        tool_neg = [q for i in members for q in regions[i]["tool_neg"]][:1]
        t = {"members": members, "mask": union, "pos": pos, "neg": neg + tool_neg,
             "sam": None, "iou": float("nan"), "score": float("nan")}
        if pos:
            points = ([pg.PromptPoint(x, y, 1, "cluster", 0) for x, y in pos]
                      + [pg.PromptPoint(x, y, 0, "neighbour", 0) for x, y in t["neg"]])
            masks, scores = ats.sam2_predict(predictor, points, min_area)
            masks = [m & fov & not_tool for m in masks]
            scores = [float(s) for s in scores]
            # a group can also keep its members' own probes, already SAM2
            # masks, when the single mask for all of it fits worse
            probes = [regions[i]["probe"] for i in members if regions[i].get("probe") is not None]
            if len(members) > 1 and probes:
                masks.append(np.any(probes, axis=0))
                scores.append(float("nan"))
            ious = [ats._iou(m, union) for m in masks]
            best = int(np.argmax(ious))
            t.update(sam=masks[best], iou=ious[best], score=scores[best])
        tissues.append(t)
    shown = tissues + ([{"mask": tool, "sam": tool, "fixed": True}] if tool is not None else [])
    final, n_sam_merged = continuous_map(shown, fov.shape)
    return {"tissues": tissues, "shown": shown, "final": final, "regions": regions,
            "group_of": group_of, "box": (y0, y1, x0, x1), "view": view, "feats": feats,
            "depth_grid": depth_grid, "valid": valid, "toolpatch": toolpatch, "patch": pr,
            "n_sam_merged": n_sam_merged}
