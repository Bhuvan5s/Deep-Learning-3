# Deep Learning – Assignment 3A (CNNs in PyTorch)

Code for Questions 3, 5, 6 and 9 of Assignment 3A (VU Amsterdam).

| File | Question | What it does |
|---|---|---|
| `q3_unfold.py` | 3 | Naive loop implementation of `unfold`, checked against `F.unfold` |
| `q5_fold.py` | 5 | Naive `fold` and the input gradient of a convolution, checked against `F.fold` and autograd |
| `q6_conv2d_function.py` | 6 | Convolution as a `torch.autograd.Function` + `nn.Module`, checked with `F.conv2d` and `gradcheck` |
| `q9_augmentation.py` | 9 | Baseline CNN with and without `RandomAffine` augmentation on MNIST |
| `models.py` | 8/9 | Baseline CNN (3 conv blocks, 576 → 10) |
| `utils.py` | – | Shared helpers (output-size formula, pair handling) |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python q3_unfold.py              # prints shapes and "identical to F.unfold: True"
python q5_fold.py                # prints "matches autograd: True"
python q6_conv2d_function.py     # forward / gradient / gradcheck / module checks
python q9_augmentation.py        # downloads MNIST to ./data, trains 2 x 10 epochs
python q9_augmentation.py --smoke   # quick pipeline test on fake data
```

Q3, Q5 and Q6 run in seconds on a CPU. Q9 trains two models for 10 epochs with
batch size 16 and takes a while on a CPU. Seeds are fixed (`--seed`, default 123).

## Conventions

Tensors are `(batch, channels, height, width)`. The kernel is stored as a matrix
`W` of shape `(C_in*K_h*K_w, C_out)`; `F.conv2d` uses `W.T.reshape(C_out, C_in, K_h, K_w)`.
Patches are numbered row-major and flattened channel-first, as in `F.unfold`.
Bias is omitted, as in the assignment.
