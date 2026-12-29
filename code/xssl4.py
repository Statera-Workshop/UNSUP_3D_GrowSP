"""xssl4.py - image-to-LiDAR and geometry-aware self-supervised learning, unsupervised point segmentation, first-pass check (S-train).

    python p4/xssl4.py --model slidr      # slidr seal gcc3d growsp
Pre-training: data/p4_fus.npz (KITTI object images + scans, labels unused). slidr, seal, gcc3d - linear probe of ptssl_scene.py on the
frozen point features (background, vehicle, pedestrian, cyclist; mIoU), reference = the same probe with random weights.
growsp - no labels at all: 32 clusters of super-point features, matched to the 4 classes on the train scans (majority vote), mIoU on val; reference =
the same procedure with random weights. Pass: loss decreased and mIoU above the reference. The papers use nuScenes / S3DIS / SemanticKITTI.
Backbone: the dense 3D U-Net of ptssl_scene.py. Compact re-implementations of the main idea of each paper, not the authors' code.
"""
import argparse

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fusion3d import pick, uv
from p4common import DATA, finish, gpu_note, guarded, loss_decreased, make_run, seed
from ptssl_scene import Base, augment, probe, sample, voxelize

NOTES = {
    "slidr": "SLidR (Sautier et al. 2022): contrast between super-pixels of frozen image features and the matching super-points. Workshop: "
             "ResNet-18 (ImageNet) teacher, about 150 colour super-pixels",
    "seal": "Seal (Liu et al. 2023): SLidR with semantic super-pixels and spatial consistency between two views of a segment. Workshop: "
            "segments from clustering of image features instead of a vision foundation model, no temporal term",
    "gcc3d": "GCC-3D (Liang et al. 2021): voxel contrast with negatives weighted by their distance, then clustering of region features into "
             "pseudo classes. Workshop: region proposals from the ground-removed grid, swapped prediction over 64 prototypes",
    "growsp": "GrowSP (Zhang et al. 2023): super-points grow by merging while a network is trained on clusters of their features (semantic "
              "primitives)",
}


class Teacher(nn.Module):
    def __init__(self, pre):
        super().__init__()
        import torchvision
        r = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pre else None)
        self.a, self.b, self.c = nn.Sequential(r.conv1, r.bn1, r.relu, r.maxpool, r.layer1), r.layer2, r.layer3
        self.eval().requires_grad_(False)

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        m, s = (torch.tensor(v, device=x.device).view(1, 3, 1, 1) for v in ((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)))
        y = self.a((x.float() / 255 - m) / s)
        z = self.b(y)
        up = lambda t: F.normalize(F.interpolate(t.float(), size=y.shape[-2:], mode="bilinear", align_corners=False), dim=1)      # noqa: E731
        return torch.cat([up(z), up(self.c(z))], 1)                                                      # 384 channels, stride 4


@torch.no_grad()
def segments(im, f, sem, it=6):
    """super-pixels on the stride 4 grid [B H W]: k-means over colour + position (slidr) or image features + position (seal)"""
    B, _, H, W = f.shape
    c = F.normalize(f, dim=1) * 1.5 if sem else F.adaptive_avg_pool2d(im.float() / 255, (H, W)) * 3
    y, x = torch.meshgrid(torch.arange(H, device=f.device) / 8, torch.arange(W, device=f.device) / 8, indexing="ij")
    p = torch.stack([y, x])[None].expand(B, -1, -1, -1) * (0.25 if sem else 1.0)
    v = torch.cat([c, p], 1).flatten(2).transpose(1, 2)
    s = 6 if sem else 5
    k = v.view(B, H, W, -1)[:, s // 2::s, s // 2::s].flatten(1, 2)
    for _ in range(it):
        a = torch.cdist(v, k).argmin(2)
        n = torch.zeros(B, k.shape[1], 1, device=f.device).scatter_add_(1, a[..., None], torch.ones_like(v[..., :1]))
        q = torch.zeros_like(k).scatter_add_(1, a[..., None].expand_as(v), v)
        k = torch.where(n > 0, q / n.clamp_min(1), k)
    return a.view(B, H, W), k.shape[1]


def pool(x, i, n):
    """mean of rows x [M d] over groups i -> [n d], count"""
    c = torch.zeros(n, device=x.device).index_add_(0, i, torch.ones(len(i), device=x.device))
    return torch.zeros(n, x.shape[1], device=x.device).index_add_(0, i, x.float()) / c.clamp_min(1)[:, None], c


class Distill(Base):
    def __init__(self, m, pre):
        super().__init__()
        self.m, self.t = m, Teacher(pre)
        self.hp, self.hi = nn.Linear(self.net.dim, 64), nn.Conv2d(384, 64, 1)

    def loss(self, p, im, P):
        f = self.t(im)
        sg, k = segments(im, f, self.m == "seal")
        t, vis = uv(p, P)
        H, W = sg.shape[1:]
        i, j = ((t[..., 1] + 1) / 2 * H).long().clamp(0, H - 1), ((t[..., 0] + 1) / 2 * W).long().clamp(0, W - 1)
        b = torch.arange(len(p), device=p.device)[:, None]
        g = (b * k + sg[b, i, j])[vis]
        n = len(p) * k

        def view():
            q = augment(p)
            z = F.normalize(self.hp(sample(self.net(voxelize(q)), q)).float(), dim=-1)
            return pool(z[vis], g, n)
        a, c = view()
        im_z = F.normalize(self.hi(f).float(), dim=1).permute(0, 2, 3, 1)
        s, _ = pool(im_z.reshape(-1, 64), (b[:, :, None] * k + sg).flatten(), n)
        ok = c >= 3

        def nce(x, y):
            o = F.normalize(x[ok], dim=1) @ F.normalize(y[ok], dim=1).T / 0.07
            return F.cross_entropy(o, torch.arange(len(o), device=o.device))
        r = nce(a, s)
        if self.m == "seal":
            a2, _ = view()
            r = r + 0.5 * nce(a, a2) + 0.5 * nce(a2, s)
        return r


def ground_mask(p):
    """points more than 0.25 m above the lowest point of their 1.6 m block; [B N]"""
    B = len(p)
    q = ((p[..., :2] - torch.tensor([0, -25.6], device=p.device)) / 1.6).floor().long().clamp(0, 31)
    k = torch.arange(B, device=p.device)[:, None] * 1024 + q[..., 0] * 32 + q[..., 1]
    lo = torch.full((B * 1024,), 9.0, device=p.device).scatter_reduce(0, k.flatten(), p[..., 2].flatten(), "amin")
    return p[..., 2] > lo[k] + 0.25


class GCC(Base):
    def __init__(self):
        super().__init__()
        self.hp, self.hc, self.pr = nn.Linear(self.net.dim, 64), nn.Linear(self.net.dim, 64), nn.Linear(64, 64, bias=False)
        self.t = 0.0                                                                                  # training progress, set by main

    def loss(self, p, im=None, P=None):
        B = len(p)
        fs = []
        for _ in range(2):
            q = augment(p)
            fs.append(sample(self.net(voxelize(q)), q))
        i = torch.randint(p.shape[1], (768,), device=p.device)
        a, b = (F.normalize(self.hp(f[:, i]).float(), dim=-1) for f in fs)
        d = torch.cdist(p[:, i], p[:, i])
        w = (1 - torch.exp(-d / 4)).clamp_min(1e-3) + torch.eye(768, device=p.device)                    # near points are weak negatives
        o = a @ b.transpose(1, 2) / 0.07 + w.log()
        r = F.cross_entropy(o.flatten(0, 1), torch.arange(768, device=p.device).repeat(B))
        up = ground_mask(p)                                                                             # regions: 3.2 m cells above the ground
        g = ((p[..., :2] - torch.tensor([0, -25.6], device=p.device)) / 3.2).floor().long().clamp(0, 15)
        g = (torch.arange(B, device=p.device)[:, None] * 256 + g[..., 0] * 16 + g[..., 1])[up]
        z = [pool(F.normalize(self.hc(f).float(), dim=-1)[up], g, B * 256) for f in fs]
        ok = z[0][1] >= 10
        if ok.sum() < 8:
            return r
        c = F.normalize(self.pr.weight.float(), dim=1)
        s = [F.normalize(v[0][ok], dim=1) @ c.T for v in z]
        with torch.no_grad():
            Q = []
            for v in s:                                                                                 # Sinkhorn
                q = torch.exp((v - v.max()) / 0.05).T
                for _ in range(3):
                    q = q / q.sum(1, keepdim=True).clamp_min(1e-9) / q.shape[0]
                    q = q / q.sum(0, keepdim=True).clamp_min(1e-9) / q.shape[1]
                Q.append((q * q.shape[1]).T)
        cl = -((Q[0] * (s[1] / 0.1).log_softmax(1)).sum(1).mean() + (Q[1] * (s[0] / 0.1).log_softmax(1)).sum(1).mean()) / 2
        return r + min(1.0, 2 * self.t) * 0.5 * cl


# ---------------------------------------------------------------------- GrowSP
def superpoints(p, size):
    """initial super-points: 1.2 x 1.2 x 0.6 m blocks, ground and raised points apart; [B N] ids inside the scan"""
    q = ((p - torch.tensor([0, -25.6, -3.0], device=p.device)) / torch.tensor([size, size, 0.6], device=p.device)).floor().long().clamp_min(0)
    k = ((q[..., 0] * 64 + q[..., 1]) * 8 + q[..., 2].clamp_max(7)) * 2 + ground_mask(p).long()
    return torch.stack([torch.unique(r, return_inverse=True)[1] for r in k])


def kmeans(x, k, it=20, g=None):
    c = x[torch.randperm(len(x), device=x.device, generator=g)[:k]].clone()
    for _ in range(it):
        a = torch.cat([torch.cdist(v, c).argmin(1) for v in x.split(20000)])
        m, n = pool(x, a, len(c))
        c = torch.where(n[:, None] > 0, m, c)
    return c


def growsp(run, a, d, net, dev, amp, s, test):
    """every round: features of the super-points, merging into fewer super-points (growing), 64 primitives by k-means = pseudo labels"""
    rng, rounds, C = np.random.default_rng(s), 8, 64
    X = d["x_train"]
    g = torch.Generator(dev).manual_seed(s)
    head = nn.Linear(net.net.dim, 64).to(dev)
    with torch.no_grad():
        sp = torch.cat([superpoints(x.float() / 100, 1.2) for x in X.split(64)])
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), 1e-3, weight_decay=0.01)
    step = 0
    for r in range(rounds):
        net.eval()
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            F_, I_ = [], []
            grown = torch.empty_like(sp)
            for i in range(0, len(X), 8):
                p = X[i:i + 8].float() / 100
                f = head(net.points(p)).float()
                h = torch.cat([F.normalize(f, dim=-1), torch.stack([p[..., 2], ground_mask(p).float()], -1)], -1)          # + height
                for b in range(len(p)):
                    n = int(sp[i + b].max()) + 1
                    m, c = pool(torch.cat([h[b], p[b] / 8], 1), sp[i + b], n)
                    k = max(40, int(n * (1 - r / rounds * 0.8)))                                          # growing: merge close, similar super-points
                    if k < n:
                        ce = kmeans(m, k, 5, g)
                        z = torch.unique(torch.cdist(m, ce).argmin(1), return_inverse=True)[1]
                    else:
                        z = torch.arange(n, device=dev)
                    q = z[sp[i + b]]
                    grown[i + b] = q
                    m, c = pool(h[b], q, int(q.max()) + 1)
                    F_.append(m)
                    I_.append(len(m))
            Fa = torch.cat(F_)
            pr = kmeans(Fa, C, 20, g)
            lab = torch.cat([torch.cdist(v, pr).argmin(1) for v in Fa.split(20000)])
            off = np.r_[0, np.cumsum(I_)]
        net.train()
        cnt = torch.bincount(lab, minlength=C).float().clamp_min(1)
        w = (cnt.sum() / cnt) ** 0.5
        cen = nn.Parameter(F.normalize(pr[:, :64], dim=1).clone())
        o2 = torch.optim.AdamW([cen], 1e-3)
        for _ in range(a.steps // rounds):
            j = rng.integers(len(X), size=a.bs)
            p = augment(X[torch.from_numpy(j).to(dev)].float() / 100)
            y = torch.stack([lab[off[k]:off[k + 1]][grown[k]] for k in j])
            with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                f = F.normalize(head(net.points(p)).float(), dim=-1)
                loss = F.cross_entropy((f @ F.normalize(cen, dim=1).T / 0.1).flatten(0, 1), y.flatten(), weight=w / w.mean())
            for o in (opt, o2):
                o.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10)
            opt.step()
            o2.step()
            if step % 25 == 0:
                run.log(step, loss=loss.item())
            step += 1
            if run.out_of_time():
                return step
    return step


def cluster_eval(net, d, dev, amp, s):
    """32 clusters of the point features (+ height), majority class on 200 train scans, mIoU on val"""
    g = torch.Generator(dev).manual_seed(s)
    net.eval()

    def feat(x):
        p = x.float() / 100
        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=amp):
            f = F.normalize(net.points(p).float(), dim=-1)
        return torch.cat([f, torch.stack([p[..., 2], ground_mask(p).float()], -1)], -1)
    n = min(200, len(d["x_train"]))
    X = torch.cat([feat(d["x_train"][i:i + 8])[:, ::16] for i in range(0, n, 8)]).flatten(0, 1)
    Y = d["y_train"][:n, ::16].flatten().long()
    c = kmeans(X, 32, 30, g)
    a = torch.cat([torch.cdist(v, c).argmin(1) for v in X.split(20000)])
    H = torch.zeros(32, 4, device=dev).index_put_((a, Y), torch.ones(len(Y), device=dev), accumulate=True)
    H = H / H.sum(0, keepdim=True).clamp_min(1)                                                        # class-balanced vote
    m, C = H.argmax(1), torch.zeros(4, 4, device=dev)
    for i in range(0, len(d["x_val"]), 8):
        p = m[torch.cdist(feat(d["x_val"][i:i + 8]).flatten(0, 1), c).argmin(1)]
        C += torch.bincount(d["y_val"][i:i + 8].flatten().long() * 4 + p, minlength=16).view(4, 4).float()
    net.train()
    iou = C.diag() / (C.sum(0) + C.sum(1) - C.diag()).clamp_min(1)
    return iou[C.sum(1) > 0].mean().item(), [round(v, 3) for v in iou.tolist()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NOTES))
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--probe-steps", type=int, default=1500)
    ap.add_argument("--max-min", type=float, default=240)
    ap.add_argument("--no-pre", action="store_true")
    a = ap.parse_args()
    run, m = make_run(f"xss4_{a.model}", "P4_SSL3D", "S-train", a.max_min), a.model

    def go():
        s = seed()
        rng, dev = np.random.default_rng(s), torch.device("cuda" if torch.cuda.is_available() else "cpu")
        amp, z = dev.type == "cuda", np.load(DATA / "p4_scene.npz")
        d = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
        net = (Distill(m, not a.no_pre) if m in ("slidr", "seal") else GCC() if m == "gcc3d" else Base()).to(dev)
        test = (lambda: cluster_eval(net, d, dev, amp, s)) if m == "growsp" else (lambda: probe(net, d, dev, amp, a.probe_steps))
        ref, ri = test()
        torch.manual_seed(s)
        if m == "growsp":
            n = growsp(run, a, d, net, dev, amp, s, test)
        else:
            y = np.load(DATA / "p4_fus.npz")
            t = {k: torch.from_numpy(y[k]).to(dev) for k in ("x_train", "img_train", "P_train")}
            par = [p for p in net.parameters() if p.requires_grad]
            opt = torch.optim.AdamW(par, 1e-3, weight_decay=0.01)
            sch = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=a.steps + 1, pct_start=0.05)
            for n in range(a.steps):
                i = torch.from_numpy(rng.integers(len(t["x_train"]), size=a.bs)).to(dev)
                net.t = n / a.steps if m == "gcc3d" else net.t
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    loss = net.loss(t["x_train"][i].float() / 100, t["img_train"][i], t["P_train"][i])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(par, 10)
                opt.step()
                sch.step()
                if n % 25 == 0:
                    run.log(n, loss=loss.item())
                if run.out_of_time():
                    break
        val, vi = test()
        conv = loss_decreased(run)
        ok = conv and val > ref
        return finish(run, "pass" if ok else "fail", "converged, above the random-weight reference" if ok else
                      ("no loss decrease" if not conv else "not above the random-weight reference"),
                      "point mIoU (4 classes), " + ("32 clusters with majority labels" if m == "growsp" else "linear probe"), round(val, 4), round(ref, 4),
                      f"{NOTES[m]}; class IoU {vi}, reference {ri}; {n} steps, batch {a.bs}{gpu_note()}")
    guarded(run, NOTES[m], go)


if __name__ == "__main__":
    main()
