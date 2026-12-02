# Deep Learning – Assignment 3A (CNNs in PyTorch)

One script per question. Every script prints what it checks and stops with an
`AssertionError` if a check fails.

```
part1_conv/      Questions 1-6   convolution from scratch (unfold / fold / autograd Function)
part2_mnist/     Questions 7-9   MNIST classifier and data augmentation
part3_varres/    Questions 10-17 variable-resolution classifier (mnist-varres)
results/         CSV / JSON output written by the scripts (created automatically)
data/            MNIST and mnist-varres (downloaded automatically, not committed)
```

| Question | Script | What it does |
|---|---|---|
| 1 | `part1_conv/q1_naive_conv.py` | Seven nested loops, checked against `F.conv2d` |
| 2 | `part1_conv/q2_output_shape.py` | Output-size formula, 5 fixed cases + 200 random cases vs `F.conv2d` |
| 3 | `part1_conv/q3_unfold.py` | Naive `unfold`, checked against `F.unfold` |
| 4 | `part1_conv/q4_kernel_gradient.py` | Kernel gradient `A^T G_Z`, checked against autograd and the index sum |
| 5 | `part1_conv/q5_fold.py` | Naive `fold`, input gradient, checked against `F.fold` and autograd |
| 6 | `part1_conv/q6_conv2d_function.py` | `Conv2DFunc` + `Conv2D` module, `gradcheck` |
| 7 | `part2_mnist/q7_data_loop.py` | Load MNIST into tensors, 50 000 / 10 000 split, batches of 16 |
| 8 | `part2_mnist/q8_train.py` | Baseline CNN, best-validation checkpoint, test evaluation, CSV output |
| 9 | `part2_mnist/q9_augmentation.py` | Baseline vs `RandomAffine` augmentation (test set as validation set) |
| 10 | `part3_varres/q10_output_sizes.py` | Output sizes for 1024x768 and 1920x1080, 8-channel error |
| 11 | `part3_varres/q11_global_pooling.py` | Global max / mean pool in one line each |
| 12 | `part3_varres/q12_resize_baseline.py` | `ImageFolder` + `Resize(28, 28)` baseline |
| 13 | `part3_varres/q13_resize_analysis.py` | Numbers behind the discussion (digit size, background share) |
| 14 | `part3_varres/q14_varres_training.py` | Three tensors by resolution, training loop over resolutions |
| 15 | `part3_varres/q15_param_count.py` | Parameter counts, finds N = 81 |
| 16 | `part3_varres/q16_pooling_comparison.py` | Global max vs mean pooling, several seeds |
| 17 | `part3_varres/q17_final_comparison.py` | Tune both networks, compare test accuracy |

`part3_varres/data.py`, `model.py` and `engine.py` (and `part2_mnist/data.py`, `model.py`)
are helper modules used by the question scripts.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run the scripts from any folder, for example `python part1_conv/q1_naive_conv.py`
(the scripts import their helpers from their own folder).

**Windows / Anaconda:** if you see `OMP: Error #15 ... libiomp5md.dll already initialized`,
run `set KMP_DUPLICATE_LIB_OK=TRUE` in the same terminal first.

## Suggested order and run time

1. Seconds on a CPU, no data needed: Q1, Q2, Q3, Q4, Q5, Q6, Q10, Q11, Q15.
2. Part 2 downloads MNIST into `data/`. Q7 is quick. Q8 (5 epochs, batch size 16) and Q9
   (2 x 10 epochs) take a while on a CPU; `python part2_mnist/q9_augmentation.py --smoke`
   tests the code path on fake data in seconds.
3. Part 3 downloads `mnist-varres.tgz` into `data/` on the first run and caches all images in
   `data/cache_varres_*.pt` (the first load decodes about 70 000 PNG files). Every training
   script has `--limit 2000 --epochs 2` for a quick test. Q16 and Q17 train many models;
   run them with the defaults only when you have time (or a GPU).

```bash
python part3_varres/q14_varres_training.py --limit 2000 --epochs 2    # quick test
python part3_varres/q16_pooling_comparison.py                         # pooling choice for Q16
python part3_varres/q17_final_comparison.py --pooling max             # use the winner of Q16
```

## Conventions

Tensors are `(batch, channels, height, width)`. The convolution kernel is stored as a
matrix `W` of shape `(C_in*K_h*K_w, C_out)`; `F.conv2d` uses `W.T.reshape(C_out, C_in, K_h, K_w)`.
Patches are numbered row-major and flattened channel-first, as in `F.unfold`. Bias is
omitted, as in the assignment. Seeds: split seed 42, experiment seed 123 unless a script
says otherwise.
