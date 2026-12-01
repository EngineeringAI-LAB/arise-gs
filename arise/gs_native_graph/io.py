"""Frozen 3DGS asset adapter (PLY / NPZ).

The adapter never modifies the input parameters: the raw per-vertex PLY columns are
kept verbatim in ``GaussianAsset.raw`` and every derived quantity (activated scale,
opacity, covariance, DC colour) is computed from them.  Graph computations work on a
normalised copy ``x' = (x - c) / L`` with ``Σ' = Σ / L²``; the inverse transform is
stored in ``GaussianAsset.transform``.

Conventions (standard INRIA 3DGS / ArtGS ``GaussianModel.load_ply``):
  scale    stored as log-scale      -> s = exp(scale_k)
  opacity  stored as logit          -> α = sigmoid(opacity)
  rotation stored as quaternion     -> (w, x, y, z), normalised before use
  f_dc     SH degree-0 coefficients -> rgb ≈ 0.5 + C0 * f_dc
  f_rest   stored channel-major     -> reshape (N, 3, C) then transpose to (N, C, 3)
These are configurable because other GS libraries differ (e.g. xyzw quaternions).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

SH_C0 = 0.28209479177387814

_PLY_TYPES = {
    "char": "i1", "int8": "i1", "uchar": "u1", "uint8": "u1",
    "short": "i2", "int16": "i2", "ushort": "u2", "uint16": "u2",
    "int": "i4", "int32": "i4", "uint": "u4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}


# --------------------------------------------------------------------------- PLY
def read_ply(path) -> dict:
    """Read a PLY file into ``{element: {property: array}}``.

    Scalar properties become 1-D arrays.  List properties (mesh faces) become a 2-D
    array when every row has the same length (the common triangle case)."""
    with open(path, "rb") as fh:
        header = []
        while True:
            line = fh.readline()
            if not line:
                raise ValueError(f"{path}: unterminated PLY header")
            line = line.decode("ascii", errors="replace").strip()
            header.append(line)
            if line == "end_header":
                break
        body = fh.read()

    if header[0] != "ply":
        raise ValueError(f"{path}: not a PLY file")
    fmt = None
    elements = []  # (name, count, [(prop, dtype) | (prop, ('list', count_dtype, item_dtype))])
    for line in header[1:]:
        tok = line.split()
        if not tok or tok[0] in ("comment", "obj_info"):
            continue
        if tok[0] == "format":
            fmt = tok[1]
        elif tok[0] == "element":
            elements.append((tok[1], int(tok[2]), []))
        elif tok[0] == "property":
            if tok[1] == "list":
                elements[-1][2].append((tok[4], ("list", _PLY_TYPES[tok[2]], _PLY_TYPES[tok[3]])))
            else:
                elements[-1][2].append((tok[2], _PLY_TYPES[tok[1]]))
    if fmt not in ("binary_little_endian", "binary_big_endian", "ascii"):
        raise ValueError(f"{path}: unsupported PLY format {fmt}")

    out = {}
    if fmt == "ascii":
        lines = body.decode("ascii").split("\n")
        pos = 0
        for name, count, props in elements:
            rows = [lines[pos + r].split() for r in range(count)]
            pos += count
            data = {}
            if all(not isinstance(t, tuple) for _, t in props):
                arr = np.array(rows, dtype=np.float64).reshape(count, len(props))
                for k, (p, t) in enumerate(props):
                    data[p] = arr[:, k].astype(t)
            else:  # only "count item item ..." single-list elements are supported
                (p, (_, _, it)), = props
                data[p] = _ragged([np.array(r[1:1 + int(r[0])], dtype=it) for r in rows])
            out[name] = data
        return out

    endian = "<" if fmt == "binary_little_endian" else ">"
    pos = 0
    for name, count, props in elements:
        if all(not isinstance(t, tuple) for _, t in props):
            dt = np.dtype([(p, endian + t) for p, t in props])
            arr = np.frombuffer(body, dtype=dt, count=count, offset=pos)
            pos += count * dt.itemsize
            out[name] = {p: arr[p].copy() for p, _ in props}
            continue
        if len(props) != 1:
            raise ValueError(f"{path}: mixed scalar/list element '{name}' unsupported")
        (p, (_, ct, it)), = props
        ct, it = np.dtype(endian + ct), np.dtype(endian + it)
        if count == 0:
            out[name] = {p: np.zeros((0, 3), it)}
            continue
        n0 = int(np.frombuffer(body, dtype=ct, count=1, offset=pos)[0])
        row = np.dtype([("n", ct), ("v", it, (n0,))])
        fixed = np.frombuffer(body, dtype=row, count=count, offset=pos)
        if np.all(fixed["n"] == n0):
            out[name] = {p: fixed["v"].copy()}
            pos += count * row.itemsize
        else:
            rows = []
            for _ in range(count):
                n = int(np.frombuffer(body, dtype=ct, count=1, offset=pos)[0])
                pos += ct.itemsize
                rows.append(np.frombuffer(body, dtype=it, count=n, offset=pos).copy())
                pos += n * it.itemsize
            out[name] = {p: _ragged(rows)}
    return out


def _ragged(rows):
    lens = {len(r) for r in rows}
    return np.stack(rows) if len(lens) == 1 else np.array(rows, dtype=object)


def write_ply(path, vertex: dict, edges: Optional[np.ndarray] = None, faces: Optional[np.ndarray] = None):
    """Write a binary little-endian PLY with scalar vertex properties and optional
    edge (vertex1, vertex2) and triangle elements."""
    names = list(vertex)
    n = len(vertex[names[0]])
    dt = np.dtype([(k, np.asarray(vertex[k]).dtype.newbyteorder("<")) for k in names])
    arr = np.empty(n, dtype=dt)
    for k in names:
        arr[k] = vertex[k]
    inv = {"i1": "char", "u1": "uchar", "i2": "short", "u2": "ushort", "i4": "int",
           "u4": "uint", "f4": "float", "f8": "double"}
    lines = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    lines += [f"property {inv[dt[k].str[1:]]} {k}" for k in names]
    if edges is not None:
        lines += [f"element edge {len(edges)}", "property int vertex1", "property int vertex2"]
    if faces is not None:
        lines += [f"element face {len(faces)}", "property list uchar int vertex_indices"]
    lines.append("end_header")
    with open(path, "wb") as fh:
        fh.write(("\n".join(lines) + "\n").encode("ascii"))
        fh.write(arr.tobytes())
        if edges is not None:
            fh.write(np.ascontiguousarray(edges, dtype="<i4").tobytes())
        if faces is not None:
            f = np.empty(len(faces), dtype=[("n", "u1"), ("v", "<i4", (3,))])
            f["n"], f["v"] = 3, faces
            fh.write(f.tobytes())


# --------------------------------------------------------------------- asset type
@dataclass
class GaussianAsset:
    raw_id: np.ndarray            # int64[N], stable input index
    xyz: np.ndarray               # float32[N, 3]  input coordinates
    cov: np.ndarray               # float32[N, 3, 3] Σ = R diag(s²) Rᵀ (input coordinates)
    opacity: np.ndarray           # float32[N] in [0, 1]
    dc_rgb: np.ndarray            # float32[N, 3] appearance cue only (not albedo)
    sh: Optional[np.ndarray]      # float32[N, C, 3] higher-order SH, if present
    scale: np.ndarray             # float32[N, 3] activated (linear) scale
    quat: np.ndarray              # float32[N, 4] normalised (w, x, y, z)
    valid_geom: np.ndarray        # bool[N]
    transform: dict               # {"center": float64[3], "scale": float} for x' = (x-c)/L
    raw: dict = field(default_factory=dict)          # verbatim source columns
    diagnostics: dict = field(default_factory=dict)
    source: str = ""

    @property
    def n(self) -> int:
        return len(self.raw_id)

    def normalized(self):
        """Return (xyz', cov') in the normalised frame used for graph computation."""
        c, L = self.transform["center"], self.transform["scale"]
        return ((self.xyz.astype(np.float64) - c) / L, self.cov.astype(np.float64) / (L * L))


def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    """(w, x, y, z) unit quaternions -> rotation matrices, same formula as 3DGS build_rotation."""
    w, x, y, z = (q[:, k].astype(np.float64) for k in range(4))
    R = np.empty((len(q), 3, 3))
    R[:, 0, 0] = 1 - 2 * (y * y + z * z)
    R[:, 0, 1] = 2 * (x * y - w * z)
    R[:, 0, 2] = 2 * (x * z + w * y)
    R[:, 1, 0] = 2 * (x * y + w * z)
    R[:, 1, 1] = 1 - 2 * (x * x + z * z)
    R[:, 1, 2] = 2 * (y * z - w * x)
    R[:, 2, 0] = 2 * (x * z - w * y)
    R[:, 2, 1] = 2 * (y * z + w * x)
    R[:, 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def make_asset(xyz, scale, quat, opacity, f_dc, f_rest=None, raw_id=None, raw=None, source="",
               normalize_percentile: float = 0.5) -> GaussianAsset:
    """Build a GaussianAsset from *activated* parameters (linear scale, opacity in [0,1],
    (w,x,y,z) quaternion).  Invalid Gaussians are kept and flagged, never dropped."""
    xyz = np.asarray(xyz, np.float32)
    scale = np.asarray(scale, np.float32)
    quat = np.asarray(quat, np.float32)
    n = len(xyz)
    qn = np.linalg.norm(quat.astype(np.float64), axis=1)
    valid = (np.isfinite(xyz).all(1) & np.isfinite(scale).all(1) & (scale > 0).all(1)
             & np.isfinite(quat).all(1) & (qn > 1e-12))
    qunit = np.where(valid[:, None], quat / np.maximum(qn, 1e-12)[:, None], [1, 0, 0, 0]).astype(np.float32)
    R = quat_to_rotmat(qunit)
    s2 = np.where(valid[:, None], scale.astype(np.float64), 1.0) ** 2
    cov = np.einsum("nij,nj,nkj->nik", R, s2, R)
    valid &= np.isfinite(cov).all((1, 2))

    f_dc = np.asarray(f_dc, np.float32)
    rgb = (0.5 + SH_C0 * f_dc).astype(np.float32)

    vx = xyz[valid].astype(np.float64)
    if len(vx):
        lo = np.percentile(vx, normalize_percentile, axis=0)
        hi = np.percentile(vx, 100 - normalize_percentile, axis=0)
        center, L = 0.5 * (lo + hi), float(np.linalg.norm(hi - lo))
    else:
        center, L = np.zeros(3), 1.0
    L = L if L > 0 else 1.0

    diag = {
        "n_total": int(n),
        "n_invalid_geom": int((~valid).sum()),
        "invalid_ids": np.flatnonzero(~valid)[:100].tolist(),
        "scale_min": float(scale[valid].min()) if valid.any() else None,
        "scale_max": float(scale[valid].max()) if valid.any() else None,
        "opacity_lt_0.01": int((np.asarray(opacity) < 0.01).sum()),
        "normalization": {"center": center.tolist(), "scale": L, "percentile": normalize_percentile},
    }
    return GaussianAsset(
        raw_id=np.arange(n, dtype=np.int64) if raw_id is None else np.asarray(raw_id, np.int64),
        xyz=xyz, cov=cov.astype(np.float32), opacity=np.asarray(opacity, np.float32), dc_rgb=rgb,
        sh=None if f_rest is None else np.asarray(f_rest, np.float32), scale=scale, quat=qunit,
        valid_geom=valid, transform={"center": center, "scale": L}, raw=raw or {}, diagnostics=diag,
        source=str(source))


def load_gs(path, scale_activation: str = "exp", opacity_activation: str = "sigmoid",
            quat_order: str = "wxyz") -> GaussianAsset:
    """Load a frozen 3DGS asset from a standard ``.ply`` or from ``.npz``.

    NPZ assets store *activated* values: ``xyz``, ``scale`` (linear), ``quat`` (wxyz),
    ``opacity`` ([0,1]), ``f_dc`` and optional ``f_rest`` (N, C, 3).  Any ``gt_*`` arrays in
    an NPZ are evaluation-only and are not read here."""
    path = Path(path)
    if path.suffix.lower() == ".npz":
        z = np.load(path)
        raw = {k: z[k] for k in z.files if not k.startswith("gt_")}
        return make_asset(z["xyz"], z["scale"], z["quat"], z["opacity"], z["f_dc"],
                          z["f_rest"] if "f_rest" in z.files else None,
                          z["raw_id"] if "raw_id" in z.files else None, raw=raw, source=path)

    v = read_ply(path)["vertex"]
    raw = {k: a for k, a in v.items()}
    xyz = np.stack([v["x"], v["y"], v["z"]], 1)
    sc = np.stack([v[k] for k in sorted((k for k in v if k.startswith("scale_")), key=_suffix)], 1)
    rot = np.stack([v[k] for k in sorted((k for k in v if k.startswith("rot")), key=_suffix)], 1)
    op = v["opacity"]
    f_dc = np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1)
    rest_keys = sorted((k for k in v if k.startswith("f_rest_")), key=_suffix)
    f_rest = None
    if rest_keys:
        fr = np.stack([v[k] for k in rest_keys], 1)
        f_rest = fr.reshape(len(fr), 3, -1).transpose(0, 2, 1)

    if scale_activation == "exp":
        scale = np.exp(sc.astype(np.float64))
    elif scale_activation == "none":
        scale = sc.astype(np.float64)
    else:
        raise ValueError(scale_activation)
    if sc.shape[1] == 2:  # 2DGS surfels: zero thickness along the third axis
        scale = np.concatenate([scale, np.zeros((len(scale), 1))], 1)
    if opacity_activation == "sigmoid":
        opacity = 1.0 / (1.0 + np.exp(-op.astype(np.float64)))
    elif opacity_activation == "none":
        opacity = op.astype(np.float64)
    else:
        raise ValueError(opacity_activation)
    if quat_order == "xyzw":
        rot = rot[:, [3, 0, 1, 2]]
    elif quat_order != "wxyz":
        raise ValueError(quat_order)

    asset = make_asset(xyz, scale, rot, opacity, f_dc, f_rest, raw=raw, source=path)
    asset.diagnostics["conventions"] = {"scale": scale_activation, "opacity": opacity_activation,
                                        "quat_order": quat_order}
    asset.diagnostics["stored_scale_positive_frac"] = float((sc > 0).mean())
    return asset


def _suffix(name: str) -> int:
    return int(name.rsplit("_", 1)[-1])


def save_npz_asset(path, xyz, scale, quat, opacity, f_dc, f_rest=None, **gt):
    """Write the NPZ test/intermediate format (activated parameters + optional gt_* labels)."""
    arrays = dict(xyz=xyz, scale=scale, quat=quat, opacity=opacity, f_dc=f_dc)
    if f_rest is not None:
        arrays["f_rest"] = f_rest
    for k, a in gt.items():
        arrays[k if k.startswith("gt_") else f"gt_{k}"] = a
    np.savez_compressed(path, **arrays)


def load_gt_labels(path) -> dict:
    """Evaluation-only labels stored as ``gt_*`` arrays in an NPZ (or a bare .npy)."""
    path = Path(path)
    if path.suffix == ".npy":
        return {"label": np.load(path)}
    z = np.load(path)
    return {k[3:]: z[k] for k in z.files if k.startswith("gt_")}
