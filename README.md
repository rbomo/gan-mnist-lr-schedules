# GAN on MNIST: comparing training regimes

A minimal PyTorch GAN (MLP generator and discriminator) trained on MNIST under
three regimes, to see how the optimization schedule affects stability and
sample quality.

| Mode         | Discriminator steps per G step | Learning rate                          |
|--------------|-------------------------------|----------------------------------------|
| `standard`   | 1                             | constant, 2e-4                         |
| `unbalanced` | 5                             | constant, 2e-4                         |
| `cyclic`     | 1                             | triangular cycle (G: 2e-5 to 1e-3, D: 2e-5 to 4e-4) |

In `cyclic` mode the LR rises for 2 epochs then falls for 2 epochs. The
discriminator's peak LR is lower because it tends to overpower the generator.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

```bash
# Run all three modes (500 epochs each)
python gan_mnist.py

# Run a single mode with fewer epochs
python gan_mnist.py --mode cyclic --epochs 100

# See all options
python gan_mnist.py --help
```

A GPU is used automatically if available.

## Outputs

Written to `outputs/` (configurable with `--out-dir`):

- `gan_<mode>_epoch_<N>.png`: samples from the generator every `--log-every` epochs
- `losses.png`: per-epoch mean discriminator and generator losses for each mode

MNIST is downloaded to `data/` on first run.

## Notes

- Each mode is seeded with `torch.manual_seed(0)` so runs are comparable.
- Losses are averaged over each epoch rather than taken from the last batch.
