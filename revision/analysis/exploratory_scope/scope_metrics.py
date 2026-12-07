"""EXPLORATORY, POST HOC, NOT REGISTERED. Per-image mask/geometry metrics for the scope analysis, identical on every
dataset. Grid = Protocol 5 edge-aligned 256-px grid (p5_core.grid_layout); R2 fuses overlapping tiles by maximum.
- exposed_share: share of defect pixels that no tile sees with a margin of at least D px from an internal tile edge
  (frame edges do not count). For a non-overlapping grid this is the band of +-D px around internal edges; with overlap,
  pixels near one tile's edge but deep inside a neighbouring tile are not exposed.
- regions_cut: defect regions (8-connected) not contained in any single tile.
- contrast: |mean grey inside mask - mean grey in a 15-px ring around it| / std of the ring (per image)."""
import numpy as np
from scipy import ndimage

SIDE, D = 256, 16


def grid(h, w, side=SIDE):
    def pos(n):
        p = list(range(0, n - side + 1, side))
        if p[-1] + side < n:
            p.append(n - side)
        return p
    return [(y, x) for y in pos(h) for x in pos(w)]


def interior_cover(h, w):
    cov = np.zeros((h, w), bool)
    for y, x in grid(h, w):
        y0 = y + (D if y > 0 else 0); y1 = y + SIDE - (D if y + SIDE < h else 0)
        x0 = x + (D if x > 0 else 0); x1 = x + SIDE - (D if x + SIDE < w else 0)
        cov[y0:y1, x0:x1] = True
    return cov


def image_metrics(mask, gray, cov, tiles):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    cut, largest = 0, 0
    for k, s in enumerate(ndimage.find_objects(lab), 1):
        largest = max(largest, int((lab[s] == k).sum()))
        if not any(y <= s[0].start and s[0].stop <= y + SIDE and x <= s[1].start and s[1].stop <= x + SIDE for y, x in tiles):
            cut += 1
    out = {'defect_px': int(mask.sum()), 'exposed_share': float((mask & ~cov).sum() / max(mask.sum(), 1)),
           'regions': int(n), 'regions_cut': cut, 'largest_region_px': largest}
    if gray is not None and mask.any():
        ring = ndimage.binary_dilation(mask, iterations=15) & ~mask
        g = gray.astype(np.float64)
        out['contrast'] = float(abs(g[mask].mean() - g[ring].mean()) / max(g[ring].std(), 1e-6))
    return out
