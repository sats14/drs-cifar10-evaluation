# Diffusion-purified randomized smoothing on CIFAR-10: evaluation code

Code accompanying the manuscript *An Empirical Evaluation of Diffusion-Purified Randomized Smoothing on CIFAR-10* (<journal, year>).
It evaluates the composed classifier g(x) = argmax_c P[ f(D_phi(x + eta)) = c ], eta ~ N(0, sigma^2 I), where D_phi is the one-step denoiser derived from the pretrained DDPM `google/ddpm-cifar10-32` and f is a ResNet-20 (`chenyaofo/pytorch-cifar-models`), and certifies it with the procedure of Cohen et al. (N = 1000, N0 = 100, alpha = 0.001).

## Repository layout
```
src/run_all_v2.py             GPU stages: clipstats, figure, ft, clean, cert, n100k, baselines
src/certified_curves_v2.py    a(r) curves, abstention rate, exact per-seed ACR, McNemar and paired bootstrap
figures/qualitative_denoising.png   clean / noised / variant A / variant C for sigma in {0.12, 0.25, 0.5}
results/                      per-image logs and summary tables (to be added)
docs/kaggle_run.md            how to run on a Kaggle T4
requirements.txt, LICENSE, CITATION.cff
```

## Two denoiser variants (important)
- **Variant A (as run in the original experiments):** the network input is `2(x+eta)-1`, *not* multiplied by `sqrt(abar_t*)`.
- **Variant C (canonical, Carlini et al.):** the input is `sqrt(abar_t*) * (2(x+eta)-1)`.
The two differ by the factor `1/sqrt(abar_t*)` = 1.03 / 1.12 / 1.41 at sigma = 0.12 / 0.25 / 0.5 (t* = 70 / 144 / 258). The fractions of pixels clipped by clip(x+eta, 0, 1) on the CIFAR-10 test set are 6.45% / 16.28% / 37.36%. All stages report both variants; the manuscript states which one each number comes from.

## Installation
```
pip install -r requirements.txt
```
A CUDA-enabled PyTorch build and one GPU (a T4 is sufficient) are required: the script uses `cuda` unconditionally and fails with `Torch not compiled with CUDA enabled` otherwise. CIFAR-10 is downloaded to `./data` on first use.

## Usage (every stage skips outputs that already exist, so interrupted runs can be restarted)
```
export DRS_OUT=./drs_out
python src/run_all_v2.py clipstats                                   # clip fractions, amplification
python src/run_all_v2.py figure                                      # qualitative figure
python src/run_all_v2.py ft --ftseeds 1                              # fine-tune std / purA / purC
python src/run_all_v2.py clean --ftseeds 1                           # clean + matched/mismatched accuracy
python src/run_all_v2.py cert --seeds 6 --names std purA purC --ft 0 # per-image CERTIFY logs (500 images)
python src/run_all_v2.py n100k --sigma 0.25 --nimg 100               # N = 100,000 subset
python src/run_all_v2.py baselines --seeds 6 --nimg 500
python src/certified_curves_v2.py --sigma 0.25 \
    --std drs_out/logs/std_sigma0.25_seed6_ft0.tsv \
    --pur drs_out/logs/purC_sigma0.25_seed6_ft0.tsv \
    --labels "Standard RS" "Purified (canonical)" --out curves_purC_sigma0.25
```
Log files are named `{name}_sigma{s}_seed{k}_ft{f}.tsv` with columns `idx label predict radius correct time` (`predict = -1` denotes abstention). The 500-image subset is `random.seed(seed); random.sample(range(10000), 500)`.

## Status of the reported results
<TO BE COMPLETED when the runs finish: state exactly which stages, seeds and image counts underlie each table and figure of the manuscript, and which were not run.>

## Reproducibility notes
- Certification is Monte Carlo; reported radii depend on the seed. Seeds, image subset and N are stated per table in the manuscript.
- Hardware: one NVIDIA T4 (Kaggle). Training seeds, noise seeds and fine-tuning settings (epochs = 5, lr = 1e-3, weight decay = 5e-4, batch size = 128) are set in `src/run_all_v2.py`.

## Licence and citation
MIT licence (see `LICENSE`); cite via `CITATION.cff`.
