#!/usr/bin/env python3
"""Round-3 evaluation script for "An Empirical Evaluation of Diffusion-Purified Randomized Smoothing on CIFAR-10".

Run on a GPU session (Kaggle / Colab, one T4 is enough).  Setup cell:
    !pip -q install diffusers transformers accelerate statsmodels scipy matplotlib
Usage:   python run_all_v2.py STAGE [options]          (stages are independent and resumable: existing outputs are skipped)

Stages, in the recommended order (times are for one T4, from the measured 2.83 s per purified image at N = 1000):
  clipstats   fraction of pixels clipped by clip(x+eta, 0, 1) and the 1/sqrt(abar) amplification per sigma     (<1 min)   [Q2-B, clipping]
  figure      qualitative figure: clean / noised / denoised-A / denoised-C at each sigma, 300 dpi              (<1 min)   [S14, Q7, Q9]
  ft          fine-tune std, purA (as-run denoiser) and purC (canonical denoiser) for --ftseeds training seeds (~11 min per purified model)
  clean       clean + single-noisy-draw accuracy of every classifier, and the matched/mismatched cross-evaluation
              for every training seed -> finetune_variance.csv, clean_accuracy.csv                           (minutes)  [S8, S11, Q3-B]
  cert        per-image CERTIFY logs: std, purA, purC; N=1000; --seeds replicate seeds; ~4.7 h per purified method for 6,000 images  [S4, S9, Q2-B, Q3-C]
  n100k       one sigma (default 0.25), --nimg images, N = 100,000: std, purA, purC (~7 GPU-hours per purified method per 100 images) [S5]
  baselines   (a) off-the-shelf [36]: pretrained clean ResNet-20 + canonical denoiser, no fine-tuning;
              (b) noise-trained RS from scratch [3]; (c) simplified CNN-denoiser baseline in the spirit of [30]  [S6]
Then, for every sigma:
    python certified_curves.py --sigma 0.25 --std OUT/logs/std_sigma0.25_seed*_ft0.tsv --pur OUT/logs/purC_sigma0.25_seed*_ft0.tsv ...
(see certified_curves.py: a(r), abstention rate, exact per-seed ACR, McNemar and paired bootstrap).

Variants:  'A' = the implementation used for the numbers in the manuscript (network input 2(x+eta)-1, NOT multiplied by sqrt(abar_t*));
           'C' = the canonical construction of Carlini et al. (input sqrt(abar_t*) * (2(x+eta)-1)).  Both are exactly Eqs. (8)-(10) of the revision.
"""
import os, sys, time, random, csv, argparse, glob
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import torchvision, torchvision.transforms as T
from scipy.stats import norm
from statsmodels.stats.proportion import proportion_confint
from diffusers import UNet2DModel, DDPMScheduler

OUT = os.environ.get('DRS_OUT', '/kaggle/working/drs_out')
SIGMAS = [0.12, 0.25, 0.5]
N0, ALPHA, BATCH = 100, 0.001, 500
EPOCHS, LR, WD, BS = 5, 1e-3, 5e-4, 128
dev = 'cuda'
for d in ('logs', 'ckpt', 'fig'): os.makedirs(f'{OUT}/{d}', exist_ok=True)

# ------------------------------------------------------------------ data / models
train = torchvision.datasets.CIFAR10('./data', True, T.ToTensor(), download=True)
test = torchvision.datasets.CIFAR10('./data', False, T.ToTensor(), download=True)
MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(1, 3, 1, 1)
STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(1, 3, 1, 1)

class Wrap(nn.Module):                      # classifier taking images in [0, 1]
    def __init__(self, m): super().__init__(); self.m = m; self.register_buffer('mu', MEAN); self.register_buffer('sd', STD)
    def forward(self, x): return self.m((x - self.mu) / self.sd)

def resnet20(pretrained):
    return Wrap(torch.hub.load('chenyaofo/pytorch-cifar-models', 'cifar10_resnet20', pretrained=pretrained, trust_repo=True)).to(dev)

unet = UNet2DModel.from_pretrained('google/ddpm-cifar10-32').to(dev).eval()
for p in unet.parameters(): p.requires_grad_(False)
abar = DDPMScheduler.from_pretrained('google/ddpm-cifar10-32').alphas_cumprod.to(dev)

def t_star(sigma):                          # (1 - abar)/abar = (2 sigma)^2     (Eq. 7)
    return int(torch.argmin(((1 - abar) / abar - (2 * sigma) ** 2).abs()))

@torch.no_grad()
def denoise(z, sigma, variant):
    """z: noised image clipped to [0,1].  variant 'A': as-run;  'C': canonical (input multiplied by sqrt(abar_t*))."""
    t = t_star(sigma); a = abar[t]
    base = 2 * z - 1
    xin = base if variant == 'A' else a.sqrt() * base                      # Eq. (9) / Eq. (8)
    eps = unet(xin, torch.full((z.shape[0],), t, device=z.device, dtype=torch.long)).sample
    x0 = (xin - (1 - a).sqrt() * eps) / a.sqrt()                           # Eq. (6)
    return (x0.clamp(-1, 1) + 1) / 2                                       # Eq. (10)

def noisy(x, sigma): return (x + sigma * torch.randn_like(x)).clamp(0, 1)

# ---- simplified CNN denoiser baseline in the spirit of [30] (DnCNN-style; NOT the authors' exact architecture)
class DnCNN(nn.Module):
    def __init__(s, depth=10, ch=64):
        super().__init__()
        L = [nn.Conv2d(3, ch, 3, padding=1), nn.ReLU(True)]
        for _ in range(depth - 2): L += [nn.Conv2d(ch, ch, 3, padding=1), nn.BatchNorm2d(ch), nn.ReLU(True)]
        L += [nn.Conv2d(ch, 3, 3, padding=1)]; s.net = nn.Sequential(*L)
    def forward(s, z): return (z - s.net(z)).clamp(0, 1)

DNCNN = {}
def get_dncnn(sigma):
    if sigma in DNCNN: return DNCNN[sigma]
    path = f'{OUT}/ckpt/dncnn_sigma{sigma}.pth'; m = DnCNN().to(dev)
    if os.path.exists(path): m.load_state_dict(torch.load(path)); DNCNN[sigma] = m.eval(); return DNCNN[sigma]
    torch.manual_seed(0); clf = resnet20(True).eval()
    for p in clf.parameters(): p.requires_grad_(False)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    dl = torch.utils.data.DataLoader(train, 128, shuffle=True, num_workers=2)
    for ep in range(10):
        m.train()
        for x, y in dl:
            x, y = x.to(dev), y.to(dev); d = m(noisy(x, sigma))
            loss = F.mse_loss(d, x) + 0.1 * F.cross_entropy(clf(d), y)      # MSE + classification objective (cf. [30])
            opt.zero_grad(); loss.backward(); opt.step()
        print(f'dncnn sigma={sigma} epoch {ep+1}/10 loss {loss.item():.4f}', flush=True)
    torch.save(m.state_dict(), path); DNCNN[sigma] = m.eval(); return DNCNN[sigma]

def classifier_input(z, sigma, name):
    if name in ('std', 'gauss'): return z
    if name in ('purA', 'purC', 'otsC'): return denoise(z, sigma, name[-1])
    if name == 'cnn':
        with torch.no_grad(): return get_dncnn(sigma)(z)
    raise ValueError(name)

# ------------------------------------------------------------------ models
def ckpt(sigma, name, ft): return f'{OUT}/ckpt/{name}_sigma{sigma}_ft{ft}.pth'

def finetune(sigma, name, ft):
    """5-epoch fine-tune of the clean ResNet-20 (recipe of Section 5.1); training seed = ft.  name in std|purA|purC."""
    m = resnet20(True); path = ckpt(sigma, name, ft)
    if os.path.exists(path): m.load_state_dict(torch.load(path)); return m.eval()
    torch.manual_seed(ft)
    dl = torch.utils.data.DataLoader(train, BS, shuffle=True, num_workers=2)
    opt = torch.optim.SGD(m.parameters(), lr=LR, momentum=0.9, weight_decay=WD)
    for ep in range(EPOCHS):
        m.train()
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            with torch.no_grad(): inp = classifier_input(noisy(x, sigma), sigma, name)
            loss = F.cross_entropy(m(inp), y); opt.zero_grad(); loss.backward(); opt.step()
        print(f'finetune {name} sigma={sigma} ft={ft} epoch {ep+1}/{EPOCHS} loss {loss.item():.3f}', flush=True)
    torch.save(m.state_dict(), path); return m.eval()

def train_gauss_scratch(sigma, epochs=90):
    """Noise-trained smoothing baseline of [3]: ResNet-20 from scratch with Gaussian-noise augmentation."""
    path = ckpt(sigma, 'gauss', 0); m = resnet20(False)
    if os.path.exists(path): m.load_state_dict(torch.load(path)); return m.eval()
    torch.manual_seed(0)
    aug = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(), T.ToTensor()])
    dl = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10('./data', True, aug), 128, shuffle=True, num_workers=2)
    opt = torch.optim.SGD(m.parameters(), lr=0.1, momentum=0.9, weight_decay=5e-4, nesterov=True)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * len(dl))
    for ep in range(epochs):
        m.train()
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(m(noisy(x, sigma)), y); opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if ep % 10 == 9: print(f'gauss sigma={sigma} epoch {ep+1}/{epochs} loss {loss.item():.3f}', flush=True)
    torch.save(m.state_dict(), path); return m.eval()

# ------------------------------------------------------------------ accuracy tables
@torch.no_grad()
def acc(m, sigma=None, name='std', passes=2):
    dl = torch.utils.data.DataLoader(test, 500, shuffle=False); res = []
    for _ in range(passes if sigma is not None else 1):
        c = n = 0
        for x, y in dl:
            x, y = x.to(dev), y.to(dev)
            inp = x if sigma is None else classifier_input(noisy(x, sigma), sigma, name)
            c += (m(inp).argmax(1) == y).sum().item(); n += len(y)
        res.append(c / n)
    return float(np.mean(res))

# ------------------------------------------------------------------ CERTIFY (Cohen et al.)
@torch.no_grad()
def counts(m, x, sigma, name, num):
    cnt = np.zeros(10, dtype=int); left = num
    while left > 0:
        b = min(BATCH, left); left -= b
        z = noisy(x.unsqueeze(0).repeat(b, 1, 1, 1), sigma)
        cnt += np.bincount(m(classifier_input(z, sigma, name)).argmax(1).cpu().numpy(), minlength=10)
    return cnt

def certify(m, x, sigma, name, N):
    cA = int(counts(m, x, sigma, name, N0).argmax()); nA = int(counts(m, x, sigma, name, N)[cA])
    pl = proportion_confint(nA, N, alpha=2 * ALPHA, method='beta')[0]
    return (-1, 0.0) if pl < 0.5 else (cA, sigma * norm.ppf(pl))

def cert_logs(models, name, sigma, idxs, N, tag, seed):
    f = f'{OUT}/logs/{tag}.tsv'
    if os.path.exists(f): return
    torch.manual_seed(seed * 1000 + int(sigma * 100)); tmp = f + '.part'
    with open(tmp, 'w') as fh:
        fh.write('idx\tlabel\tpredict\tradius\tcorrect\ttime\n')
        for i in idxs:
            x, y = test[i]; t0 = time.time(); pred, rad = certify(models, x.to(dev), sigma, name, N)
            fh.write(f'{i}\t{y}\t{pred}\t{rad:.4f}\t{int(pred == y)}\t{time.time()-t0:.3f}\n'); fh.flush()
    os.replace(tmp, f); print('wrote', f, flush=True)

# ------------------------------------------------------------------ stages
def stage_clipstats(a):
    rows = []; x = torch.stack([test[i][0] for i in range(len(test))]).to(dev)
    for s in SIGMAS:
        torch.manual_seed(0); z = x + s * torch.randn_like(x); t = t_star(s)
        rows.append([s, t, float(((z < 0) | (z > 1)).float().mean()), float((1 / abar[t].sqrt()))])
    with open(f'{OUT}/clip_stats.csv', 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['sigma', 't_star', 'fraction_pixels_clipped_CIFAR10_test', 'amplification_1_over_sqrt_abar']); w.writerows(rows)
    print(open(f'{OUT}/clip_stats.csv').read())

def stage_figure(a):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    ids = [3, 10, 25, 41, 77, 120]; torch.manual_seed(0)
    rows = len(SIGMAS) * 2
    fig, ax = plt.subplots(rows, 4, figsize=(6.5, 1.6 * rows))
    r = 0
    for s in SIGMAS:
        for i in ids[:2]:
            x = test[i][0].unsqueeze(0).to(dev); z = noisy(x, s)
            ims = [x, z, denoise(z, s, 'A'), denoise(z, s, 'C')]
            for c, (im, ttl) in enumerate(zip(ims, ['clean', f'noised, σ={s}', 'denoised (A, as run)', 'denoised (C, canonical)'])):
                ax[r, c].imshow(im[0].permute(1, 2, 0).cpu().clamp(0, 1).numpy()); ax[r, c].axis('off')
                ax[r, c].set_title(ttl, fontsize=6)
            r += 1
    plt.tight_layout(); plt.savefig(f'{OUT}/fig/qualitative_denoising.png', dpi=300); print('saved qualitative_denoising.png')

def stage_ft(a):
    for ft in range(a.ftseeds):
        for s in SIGMAS:
            for name in ('std', 'purA', 'purC'): finetune(s, name, ft)

def stage_clean(a):
    base = resnet20(True).eval()
    rows = [['-', '-', 'pretrained clean ResNet-20', '-', f'{acc(base):.4f}']]
    var = [['sigma', 'ftseed', 'model_trained_on', 'evaluated_on', 'mean_of_2_noise_draws_test_acc']]
    for ft in range(a.ftseeds):
        for s in SIGMAS:
            for mn in ('std', 'purA', 'purC'):
                m = finetune(s, mn, ft)
                rows.append([s, ft, mn, 'clean input', f'{acc(m):.4f}'])
                for ev in ('std', 'purA', 'purC'):            # matched when mn == ev, mismatched otherwise
                    var.append([s, ft, mn, ev, f'{acc(m, s, ev):.4f}'])
    for fn, R in (('clean_accuracy.csv', rows), ('finetune_variance.csv', var)):
        with open(f'{OUT}/{fn}', 'w', newline='') as fh: csv.writer(fh).writerows(R)
    print(open(f'{OUT}/finetune_variance.csv').read())

def stage_cert(a):
    for seed in a.seeds:
        random.seed(seed); torch.manual_seed(seed); np.random.seed(seed)
        idxs = random.sample(range(len(test)), a.nimg)            # same protocol as Section 5.1; same images for every method
        for s in SIGMAS:
            for name in a.names:
                m = finetune(s, name, a.ft)
                cert_logs(m, name, s, idxs, a.N, f'{name}_sigma{s}_seed{seed}_ft{a.ft}', seed)

def stage_n100k(a):
    random.seed(0); idxs = random.sample(range(len(test)), a.nimg)
    for name in a.names:
        m = finetune(a.sigma, name, a.ft)
        cert_logs(m, name, a.sigma, idxs, 100000, f'{name}_sigma{a.sigma}_N100000_ft{a.ft}', 0)

def stage_baselines(a):
    for seed in a.seeds:
        random.seed(seed); idxs = random.sample(range(len(test)), a.nimg)
        for s in SIGMAS:
            cert_logs(resnet20(True).eval(), 'otsC', s, idxs, a.N, f'otsC_sigma{s}_seed{seed}', seed)        # off-the-shelf [36]
            cert_logs(train_gauss_scratch(s), 'gauss', s, idxs, a.N, f'gauss_sigma{s}_seed{seed}', seed)     # noise-trained [3]
            cert_logs(resnet20(True).eval(), 'cnn', s, idxs, a.N, f'cnn_sigma{s}_seed{seed}', seed)          # CNN denoiser [30]-style

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('stage')
    ap.add_argument('--ftseeds', type=int, default=3); ap.add_argument('--ft', type=int, default=0)
    ap.add_argument('--seeds', type=int, nargs='+', default=[6, 7, 8, 9])      # use the identifiers of your original runs
    ap.add_argument('--nimg', type=int, default=500); ap.add_argument('--N', type=int, default=1000)
    ap.add_argument('--names', nargs='+', default=['std', 'purA', 'purC']); ap.add_argument('--sigma', type=float, default=0.25)
    a = ap.parse_args()
    print('t* =', {s: t_star(s) for s in SIGMAS}, '(expect 70, 144, 258)')
    {'clipstats': stage_clipstats, 'figure': stage_figure, 'ft': stage_ft, 'clean': stage_clean,
     'cert': stage_cert, 'n100k': stage_n100k, 'baselines': stage_baselines}[a.stage](a)
