#!/usr/bin/env python3
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('session', type=Path)
    args = parser.parse_args()
    steps = (1, 20, 100)
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), layout='constrained')
    for ax, k in zip(axes, steps):
        data = np.loadtxt(args.session / f'grid_K{k}.csv', delimiter=',')
        if data.shape != (256, 256) or not np.isfinite(data).all() or data.min() < -1e-10 or data.max() > 100 + 1e-10:
            raise ValueError(f'Invalid grid K={k}')
        if not (np.all(data[0, 1:-1] == 100) and np.all(data[-1, :] == 0) and np.all(data[:, [0, -1]] == 0)):
            raise ValueError(f'Invalid boundary K={k}')
        image = ax.imshow(data, cmap='inferno', vmin=0, vmax=100, origin='upper', interpolation='nearest')
        ax.set_title(f'K = {k}')
        ax.set_xlabel('Column')
    axes[0].set_ylabel('Row')
    fig.colorbar(image, ax=axes, label='Temperature', shrink=0.85)
    fig.savefig(args.session / 'heatmaps.png', dpi=240)
    plt.close(fig)
    print('Saved heatmaps.png (common temperature scale: 0–100).')

if __name__ == '__main__':
    main()
