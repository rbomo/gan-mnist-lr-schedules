"""Compare three GAN training regimes on MNIST.

Modes:
    standard    1 discriminator step per generator step, constant LR.
    unbalanced  5 discriminator steps per generator step, constant LR.
    cyclic      1:1 steps, triangular cyclic learning rate (CyclicLR).
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-friendly: figures are saved, not shown
import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from torchvision import datasets, transforms

LATENT_DIM = 100
BASE_LR = 2e-4
MODES = ("standard", "unbalanced", "cyclic")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(LATENT_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 784),
            nn.Tanh(),
        )

    def forward(self, z):
        return self.model(z).view(-1, 1, 28, 28)


class Discriminator(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, 128),
            nn.LeakyReLU(0.2),
            nn.Linear(128, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.model(x)


def get_dataloader(data_dir, batch_size):
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize([0.5], [0.5])]
    )
    dataset = datasets.MNIST(
        data_dir, download=True, train=True, transform=transform
    )
    return torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=True
    )


def save_samples(generator, mode, epoch, out_dir, num_images=6):
    """Save a strip of generated digits to out_dir."""
    generator.eval()
    with torch.no_grad():
        noise = torch.randn(num_images, LATENT_DIM, device=DEVICE)
        images = generator(noise).cpu() * 0.5 + 0.5  # denormalize to [0, 1]
    generator.train()

    fig, axes = plt.subplots(1, num_images, figsize=(10, 1.8))
    for ax, img in zip(axes, images):
        ax.imshow(img[0], cmap="gray")
        ax.axis("off")
    fig.suptitle(f"Mode: {mode.upper()} | Epoch: {epoch}")
    fig.savefig(out_dir / f"gan_{mode}_epoch_{epoch:04d}.png")
    plt.close(fig)


def train_gan(dataloader, mode, epochs, log_every, out_dir):
    torch.manual_seed(0)
    G = Generator().to(DEVICE)
    D = Discriminator().to(DEVICE)
    criterion = nn.BCELoss()
    opt_G = optim.Adam(G.parameters(), lr=BASE_LR)
    opt_D = optim.Adam(D.parameters(), lr=BASE_LR)

    sched_G = sched_D = None
    if mode == "cyclic":
        # Triangular cycle: LR rises for 2 epochs, then falls for 2 epochs.
        step_size = 2 * len(dataloader)
        sched_G = optim.lr_scheduler.CyclicLR(
            opt_G,
            base_lr=2e-5,
            max_lr=1e-3,
            step_size_up=step_size,
            cycle_momentum=False,
        )
        # D tends to overpower G, so its peak LR is lower.
        sched_D = optim.lr_scheduler.CyclicLR(
            opt_D,
            base_lr=2e-5,
            max_lr=4e-4,
            step_size_up=step_size,
            cycle_momentum=False,
        )

    d_steps = 5 if mode == "unbalanced" else 1
    losses_D, losses_G = [], []

    for epoch in range(1, epochs + 1):
        sum_D = sum_G = 0.0
        for real, _ in dataloader:
            real = real.to(DEVICE)
            n = real.size(0)
            ones = torch.ones(n, 1, device=DEVICE)
            zeros = torch.zeros(n, 1, device=DEVICE)

            # Discriminator update
            for _ in range(d_steps):
                noise = torch.randn(n, LATENT_DIM, device=DEVICE)
                fake = G(noise).detach()
                opt_D.zero_grad()
                loss_D = criterion(D(real), ones) + criterion(D(fake), zeros)
                loss_D.backward()
                opt_D.step()
                if sched_D:
                    sched_D.step()

            # Generator update
            noise = torch.randn(n, LATENT_DIM, device=DEVICE)
            opt_G.zero_grad()
            loss_G = criterion(D(G(noise)), ones)
            loss_G.backward()
            opt_G.step()
            if sched_G:
                sched_G.step()

            sum_D += loss_D.item()
            sum_G += loss_G.item()

        # Per-epoch mean losses
        losses_D.append(sum_D / len(dataloader))
        losses_G.append(sum_G / len(dataloader))

        if epoch % log_every == 0:
            lr = opt_G.param_groups[0]["lr"]
            print(
                f"[{mode.upper()}] Epoch {epoch}/{epochs} | "
                f"Loss_D: {losses_D[-1]:.4f}, Loss_G: {losses_G[-1]:.4f} | "
                f"LR_G: {lr:.6f}"
            )
            save_samples(G, mode, epoch, out_dir)

    return losses_D, losses_G


def plot_losses(results, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharex=True)
    for mode, (loss_D, loss_G) in results.items():
        axes[0].plot(loss_D, label=mode)
        axes[1].plot(loss_G, label=mode)
    axes[0].set_title("Discriminator loss")
    axes[1].set_title("Generator loss")
    for ax in axes:
        ax.set_xlabel("Epoch")
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "losses.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=(*MODES, "all"), default="all",
        help="training regime to run (default: all)",
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataloader = get_dataloader(args.data_dir, args.batch_size)

    modes = MODES if args.mode == "all" else (args.mode,)
    print(f"Device: {DEVICE} | modes: {', '.join(modes)} | epochs: {args.epochs}")

    results = {}
    for mode in modes:
        results[mode] = train_gan(
            dataloader, mode, args.epochs, args.log_every, out_dir
        )
    plot_losses(results, out_dir)


if __name__ == "__main__":
    main()
