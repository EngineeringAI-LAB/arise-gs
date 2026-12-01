"""3DGS render worker (diff-gaussian-rasterization, the rasterizer ArtGS trains with).

Runs in a separate Python that has torch + diff_gaussian_rasterization (e.g. the ArtGS env):

    <python> render_worker.py job.npz out.npz

job.npz: means (N,3), quats (N,4 wxyz), scales (N,3 linear), opacities (N,), colors (N,3)
precomputed or shs (N,K,3) with sh_degree >= 0, viewmats (V,4,4 world->camera, OpenCV),
Ks (V,3,3, principal point at the image centre), width, height.
Optional color_sets (S,N,3): extra precomputed-colour passes per view (e.g. one-hot region
memberships, giving per-region visible contribution sum(alpha*T) per pixel) -> sets (V,S,H,W,3).
Optional member (N,) int (-1 = none) with n_channels: per-pixel dominant channel by visible
contribution, computed on the GPU in one-hot passes -> top_label (V,H,W) int32 (-1 none), top_val.
out.npz: rgb (V,H,W,3), depth (V,H,W), alpha (V,H,W).  Only numpy / torch / the rasterizer are
imported so the project environment does not need torch.
"""
import sys

import numpy as np
import torch
from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer


def projection(znear, zfar, tanx, tany):
    P = torch.zeros(4, 4)
    P[0, 0] = 1.0 / tanx
    P[1, 1] = 1.0 / tany
    P[3, 2] = 1.0
    P[2, 2] = zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P


def main(job, out):
    z = np.load(job)
    dev = "cuda"
    t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=dev)  # noqa: E731
    W, H = int(z["width"]), int(z["height"])
    means, quats, scales, opac = t(z["means"]), t(z["quats"]), t(z["scales"]), t(z["opacities"])[:, None]
    deg = int(z["sh_degree"])
    csets = z["color_sets"] if "color_sets" in z.files else np.zeros((0, 1, 3), np.float32)
    rgbs, depths, alphas, sets, tops, topv = [], [], [], [], [], []
    member = z["member"] if "member" in z.files else None
    with torch.no_grad():
        for v in range(z["viewmats"].shape[0]):
            K = z["Ks"][v]
            tanx, tany = float(W / (2 * K[0, 0])), float(H / (2 * K[1, 1]))
            wv = t(z["viewmats"][v]).T                          # row-vector convention of 3DGS
            proj = projection(0.01, 100.0, tanx, tany).T.to(dev)
            full = (wv.unsqueeze(0).bmm(proj.unsqueeze(0))).squeeze(0)
            campos = torch.inverse(wv)[3, :3]
            st = GaussianRasterizationSettings(image_height=H, image_width=W, tanfovx=tanx, tanfovy=tany,
                                               bg=torch.zeros(3, device=dev), scale_modifier=1.0, viewmatrix=wv,
                                               projmatrix=full, sh_degree=max(deg, 0), campos=campos,
                                               prefiltered=False, debug=False)
            rast = GaussianRasterizer(st)
            m2d = torch.zeros_like(means)
            if deg >= 0:
                out_ = rast(means3D=means, means2D=m2d, opacities=opac, shs=t(z["shs"]), scales=scales, rotations=quats)
            else:
                out_ = rast(means3D=means, means2D=m2d, opacities=opac, colors_precomp=t(z["colors"]), scales=scales,
                            rotations=quats)
            color, radii, depth, alpha = out_
            rgbs.append(color.permute(1, 2, 0).cpu().numpy())
            depths.append(depth.reshape(H, W).cpu().numpy())
            alphas.append(alpha.reshape(H, W).cpu().numpy())
            per = []
            for cs in csets:
                c_, _, _, _ = rast(means3D=means, means2D=torch.zeros_like(means), opacities=opac, colors_precomp=t(cs),
                                   scales=scales, rotations=quats)
                per.append(c_.permute(1, 2, 0).cpu().numpy())
            if per:
                sets.append(np.stack(per))
            if member is not None:
                C = int(z["n_channels"])
                mem = torch.as_tensor(member, device=dev)
                best = torch.zeros(H, W, device=dev)
                arg = torch.full((H, W), -1, dtype=torch.int32, device=dev)
                for s0 in range(0, C, 3):
                    col = torch.zeros(len(member), 3, device=dev)
                    for c in range(3):
                        col[:, c] = (mem == s0 + c).float()
                    c_, _, _, _ = rast(means3D=means, means2D=torch.zeros_like(means), opacities=opac, colors_precomp=col,
                                       scales=scales, rotations=quats)
                    v, k = c_.max(0)
                    upd = v > best
                    best = torch.where(upd, v, best)
                    arg = torch.where(upd, (k + s0).int(), arg)
                tops.append(arg.cpu().numpy())
                topv.append(best.cpu().numpy())
    extra = {"sets": np.stack(sets)} if sets else {}
    if tops:
        extra.update(top_label=np.stack(tops), top_val=np.stack(topv))
    np.savez_compressed(out, rgb=np.stack(rgbs), depth=np.stack(depths), alpha=np.stack(alphas), **extra)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
