# Results

Files that underlie the certified and accuracy results of the manuscript (Sections 5.1-5.3).

- `logs/*_seed6_ft0.tsv`: per-image certification records (index, label, prediction, radius, correctness, time) for standard (`std`), variant-A (`purA`) and canonical variant-C (`purC`) smoothing at sigma = 0.12, 0.25, 0.5; replicate (seed) 6, fine-tuning seed 0, 500 images, N0 = 100, N = 1000, alpha = 0.001. Basis of Tables 3 and 4 and Figure 5.
- `analysis/`: paired comparisons (A vs std, C vs std, C vs A) per sigma: McNemar exact test and paired bootstrap (`.txt`, `.csv`).
- `fig_cert_curves.png`: certified accuracy a(r) curves (Figure 5).
- `clean_accuracy.csv`: accuracy on clean (unprocessed) test images, no denoiser, of the pretrained and fine-tuned classifiers.
- `finetune_variance.csv`: matched/mismatched accuracy (Table 5); each value is the mean of two independent noise draws over all 10,000 test images, one fine-tuning seed. (The column was named `single_noisy_draw_test_acc` in the run that produced this file and was renamed to avoid misreading; values are unchanged.)

Model checkpoints (`ckpt/`) are not committed. Logs of earlier replicates were lost (see the manuscript, Section 6).
