"""Anisotropic ArSSR on centered voxel grids. Array order LAS, torch order S,A,L."""
import copy

import nibabel as nib
import numpy as np
from scipy import ndimage as ndi
import torch
from torch import nn
import torch.nn.functional as F

from compare_fractional_scales import overlap


def ixi_reference(path):
    img = nib.load(path)
    orient = nib.orientations.ornt_transform(nib.io_orientation(img.affine),
                                             nib.orientations.axcodes2ornt(("L", "A", "S")))
    img = img.as_reoriented(orient)
    spacing = nib.affines.voxel_sizes(img.affine)
    ratio = 1.375 / spacing
    assert np.all(ratio >= 1)
    shape = np.floor(np.array(img.shape)/ratio).astype(int)
    transform = np.diag([*ratio, 1.])
    transform[:3, 3] = (np.array(img.shape)-1-ratio*(shape-1))/2
    raw = img.get_fdata(dtype=np.float32)
    smooth = ndi.gaussian_filter(raw, .425*np.sqrt(ratio**2-1))
    ref = ndi.affine_transform(smooth, transform[:3, :3], transform[:3, 3],
                               output_shape=tuple(shape), order=1)
    return ref, img.affine @ transform


def degrade(ref, axes, scale):
    """Integrate full cells before taking patches. Preserve both outer edges."""
    low = ref
    for axis in axes:
        n = ref.shape[axis]
        m = round(n/scale)
        weights = overlap(n, m)
        np.testing.assert_allclose(weights.sum(1), 1, atol=2e-7)
        np.testing.assert_allclose(weights.sum(0), m/n, atol=2e-7)
        low = np.moveaxis(np.moveaxis(low, axis, -1) @ weights.T, -1, axis)
    return low


class GeometryDecoder(nn.Module):
    """Zero-initialized conditioning on the first hidden layer of the official MLP."""
    def __init__(self, decoder):
        super().__init__()
        self.core = copy.deepcopy(decoder)
        self.geometry = nn.Linear(9, decoder.stage_one[0].out_features, bias=False)
        nn.init.zeros_(self.geometry.weight)

    def forward(self, query, geometry):
        h = self.core.stage_one[0](query) + self.geometry(geometry)
        for layer in list(self.core.stage_one.children())[1:]:
            h = layer(h)
        return self.core.stage_two(query+h)


def sample_features(features, indices, high_shape, low_shape, origin=None):
    # Full-volume coordinates prevent patch-relative positional shifts at inference.
    cell = low_shape / high_shape
    coords = 2*(indices+.5)/high_shape-1
    pos = (indices+.5)*cell
    if origin is None:
        grid = coords
    else:
        grid = 2*(pos-origin)/pos.new_tensor(features.shape[2:])-1
    feat = F.grid_sample(features, grid.flip(-1)[None, None, None], align_corners=False)
    query = torch.cat((feat[0, :, 0, 0].T, coords), dim=1)
    offset = pos-torch.floor(pos)-.5
    geometry = torch.cat((offset, (1/cell-1).expand_as(offset), (cell-1).expand_as(offset)), 1)
    return query, geometry


def encode(encoder, low, device):
    x = torch.from_numpy(np.ascontiguousarray(low.T))[None, None].to(device)
    return encoder(x.contiguous(memory_format=torch.channels_last_3d))


@torch.no_grad()
def infer(encoder, decoders, low, shape, device):
    features = encode(encoder, low, device)
    dims = tuple(reversed(shape))
    high_shape = features.new_tensor(dims)
    low_shape = features.new_tensor(features.shape[2:])
    predictions = {name: np.empty(dims, np.float32) for name in decoders}
    size = int(np.prod(shape))
    for start in range(0, size, 32768):
        i = torch.arange(start, min(start+32768, size), device=device)
        indices = torch.stack([i//(dims[1]*dims[2]), i//dims[2]%dims[1], i%dims[2]], 1)
        q, g = sample_features(features, indices, high_shape, low_shape)
        for name, decoder in decoders.items():
            pred = decoder(q, g) if isinstance(decoder, GeometryDecoder) else decoder(q)
            predictions[name].ravel()[start:start+len(i)] = pred.flatten().cpu().numpy()
    return {k: v.T for k, v in predictions.items()}


def patch(low, ref, rng, threshold, uniform, device):
    # Use a 16^3 LR core, four LR voxels of context on either side where available.
    for _ in range(64):
        start = rng.integers(0, np.array(low.shape)-15)
        core = tuple(slice(s, s+16) for s in start)
        if uniform or (low[core] > threshold).mean() >= .25:
            break
    origin = np.maximum(0, start-4)
    crop = tuple(slice(a, b+20) for a, b in zip(origin, start))
    scale = np.array(ref.shape)/low.shape
    first = np.ceil(start*scale-.5).astype(int)
    end = np.ceil((start+16)*scale-.5).astype(int)
    points = rng.integers(first, end, size=(2048, 3))
    truth = torch.from_numpy(ref[tuple(points.T)]).to(device)
    indices = torch.tensor(points[:, ::-1].copy(), device=device)
    return low[crop], indices, truth, torch.tensor(origin[::-1].copy(), device=device)
