"""Render a recovered Parameterized 3DGS: input | parts | parts moved along their joints.

    python scripts/show_result.py GS.ply RESULT_DIR OUT.png [--az auto] [--el 25] [--open 0.6] [--size 512]
RESULT_DIR = out/flat/<id> (part_labels.npy + articulation.json).  Hinges and slides move to OPEN x their predicted upper limit,
spinning parts turn by OPEN x 90 deg; a child part moves with its parent.  Run with the main environment (ARISE_PY).
"""
import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "arise"))
from gs_native_graph import io as GIO  # noqa: E402
from gs_native_graph import render as GR  # noqa: E402
from gs_native_graph.export import label_colors  # noqa: E402


def joint_matrix(j, amount):
    """4x4 rigid motion of one joint at `amount` of its range."""
    T = np.eye(4)
    if not j:
        return T
    axis = np.asarray(j.get("axis") or [0, 0, 1], float)
    axis /= np.linalg.norm(axis) + 1e-12
    origin = np.asarray(j.get("origin") or [0, 0, 0], float)
    hi = float((j.get("limits_predicted") or [0, 0])[1])
    if j.get("type") == "prismatic":
        T[:3, 3] = axis * hi * amount
    elif j.get("type") in ("revolute", "continuous"):
        ang = hi * amount if j.get("type") == "revolute" else np.pi / 2 * amount
        R = Rotation.from_rotvec(axis * ang).as_matrix()
        T[:3, :3] = R
        T[:3, 3] = origin - R @ origin
    return T


_C1 = 0.4886025119029199
_C2 = (1.0925484305920792, -1.0925484305920792, 0.31539156525252005, -1.0925484305920792, 0.5462742152960396)
_C3 = (-0.5900435899266435, 2.890611442640554, -0.4570457994644658, 0.3731763325901154, -0.4570457994644658,
       1.445305721320277, -0.5900435899266435)


def _sh_basis(d, deg):
    """Real SH basis of one degree (1..3) at unit directions d (K, 3), with the constants and coefficient order the 3DGS
    rasterizer uses for f_rest."""
    x, y, z = d[:, 0], d[:, 1], d[:, 2]
    if deg == 1:
        return _C1 * np.stack([-y, z, -x], 1)
    if deg == 2:
        return np.stack([x * y, y * z, 2 * z * z - x * x - y * y, x * z, x * x - y * y], 1) * np.asarray(_C2)
    return np.stack([y * (3 * x * x - y * y), x * y * z, y * (4 * z * z - x * x - y * y), z * (2 * z * z - 3 * x * x - 3 * y * y),
                     x * (4 * z * z - x * x - y * y), z * (x * x - y * y), x * (x * x - 3 * y * y)], 1) * np.asarray(_C3)


def _fib_dirs(k=64):
    i = np.arange(k) + 0.5
    phi, cz = np.pi * (1 + 5 ** 0.5) * i, 1 - 2 * i / k
    r = np.sqrt(1 - cz * cz)
    return np.stack([r * np.cos(phi), r * np.sin(phi), cz], 1)


def sh_rotation(R, n_coef):
    """(n_coef, n_coef) block-diagonal matrix that turns the higher-order SH coefficients of a Gaussian rotated by R, so that its
    view-dependent colour turns with it: the new colour seen from direction d equals the old colour seen from R^T d.  Each degree
    is solved by least squares on 64 directions (exact: rotations keep every degree's space)."""
    D, dirs, k = np.zeros((n_coef, n_coef)), _fib_dirs(), 0
    for deg in (1, 2, 3):
        n = 2 * deg + 1
        if k + n > n_coef:
            break
        D[k:k + n, k:k + n] = np.linalg.lstsq(_sh_basis(dirs, deg), _sh_basis(dirs @ R, deg), rcond=None)[0]
        k += n
    return D


def posed(asset, labels, parts, amount):
    """The asset with every part moved by its joint (a child with its parent): centres, orientations (covariances) and the
    higher-order SH coefficients (view-dependent colour) are rotated with the part; the input Gaussians are otherwise unchanged."""
    by = {p["name"]: p for p in parts}
    world = {}

    def T(name):
        if name in world:
            return world[name]
        p = by.get(name)
        if p is None:
            return np.eye(4)
        world[name] = T(p.get("parent")) @ joint_matrix(p.get("joint"), amount)
        return world[name]
    xyz, quat = asset.xyz.astype(np.float64).copy(), asset.quat.astype(np.float64).copy()
    sh = None if asset.sh is None else asset.sh.astype(np.float64).copy()
    for p in parts:
        M = T(p["name"])
        m = labels == p["label"]
        if not m.any():
            continue
        xyz[m] = xyz[m] @ M[:3, :3].T + M[:3, 3]
        q = Rotation.from_quat(quat[m][:, [1, 2, 3, 0]])                         # (w, x, y, z) -> scipy (x, y, z, w)
        quat[m] = (Rotation.from_matrix(M[:3, :3]) * q).as_quat()[:, [3, 0, 1, 2]]
        if sh is not None and sh.shape[1]:
            sh[m] = np.einsum("ij,njc->nic", sh_rotation(M[:3, :3], sh.shape[1]), sh[m])
    return replace(asset, xyz=xyz.astype(np.float32), quat=quat.astype(np.float32),
                   sh=None if sh is None else sh.astype(np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("result")
    ap.add_argument("out")
    ap.add_argument("--az", default="auto", help="camera azimuth in degrees, or auto = the view that shows most of the parts")
    ap.add_argument("--el", type=float, default=25.0)
    ap.add_argument("--open", type=float, default=0.6)
    ap.add_argument("--size", type=int, default=512)
    a = ap.parse_args()
    asset = GIO.load_gs(a.ply)
    labels = np.load(Path(a.result) / "part_labels.npy").astype(np.int64)
    parts = json.loads((Path(a.result) / "articulation.json").read_text())["parts"]
    pal = label_colors(np.arange(labels.max() + 1), seed=3).astype(np.float32) / 255.0
    pal[0] = 0.82                                                                  # base: light grey
    col = pal[labels]
    if a.az == "auto":                                                             # 12 azimuths, keep the one with most part pixels
        cams = GR.orbit_cameras(asset, n_views=12, elevations=(a.el,), size=128)
        r = GR.render(asset, cams, colors=col)
        shown = ((r["alpha"] > 0.5) & (np.abs(r["rgb"] - 0.82).max(-1) > 0.08)).sum((1, 2))
        az = 30.0 * int(np.argmax(shown))
    else:
        az = float(a.az)
    cam = GR.orbit_cameras(asset, n_views=1, elevations=(a.el,), azimuth0=az, size=a.size)
    opened = posed(asset, labels, parts, a.open)
    shots = [GR.render(asset, cam, colors=asset.dc_rgb), GR.render(asset, cam, colors=col), GR.render(opened, cam, colors=col)]
    tiles = []
    for r, title in zip(shots, ("input 3DGS", f"{len(parts)} movable parts", "parts moved along their joints")):
        rgb = r["rgb"][0] + (1.0 - r["alpha"][0])[..., None]                      # on white
        im = Image.fromarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))
        try:
            font = ImageFont.load_default(size=max(14, a.size // 22))
        except TypeError:                                                          # Pillow < 10.1
            font = ImageFont.load_default()
        ImageDraw.Draw(im).text((12, 10), title, fill=(30, 30, 30), font=font)
        tiles.append(im)
    sheet = Image.new("RGB", (a.size * 3, a.size), "white")
    for i, im in enumerate(tiles):
        sheet.paste(im, (i * a.size, 0))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    sheet.save(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
