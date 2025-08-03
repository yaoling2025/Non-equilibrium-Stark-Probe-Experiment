"""
This script visualizes the estimation vs. real values based on preprocessed data.

Before running this script, make sure to execute `prepare_plotting_data.py`
to generate the necessary data files required for plotting.
"""

import numpy as np
import matplotlib.pyplot as plt

custom_colors = ['#ff9a00', '#7E57C2', '#07689f', '#e84a5f', '#9df3c4']


def plot_est_vs_real():
    time_configs = {
        0: [80],
        1: [100],
        2: [140],
        3: [80, 100, 140]
    }

    data = np.load('./visualization_data/error_bar.npz')
    h_values = data['h_lst']
    mean_estimates = data['mean']
    std_estimates = data['std']

    for idx in range(4):
        fig, ax = plt.subplots(figsize=(6, 4))

        ax.plot(h_values, h_values,
                '--', color='gray', label='True $h$',
                linewidth=2.0, alpha=0.6)

        indices = slice(None, None, 4)

        ax.errorbar(h_values[indices],
                    mean_estimates[idx][indices],
                    yerr=std_estimates[idx][indices],
                    fmt='s',
                    color=custom_colors[idx],
                    ecolor=custom_colors[idx],
                    markerfacecolor=custom_colors[idx],
                    markeredgecolor=custom_colors[idx],
                    markersize=8,
                    capsize=4,
                    capthick=1.5,
                    elinewidth=2,
                    alpha=0.7,
                    label='Estimated $h$')

        font_size = 14

        time_points = time_configs[idx]
        if len(time_points) > 1:
            time_str = f"({', '.join(map(str, time_points))})"
        else:
            time_str = str(time_points[0])

        ax.text(0.95, 0.1, f'$t = {time_str}$ ns',
                transform=ax.transAxes,
                fontsize=font_size,
                horizontalalignment='right',
                verticalalignment='bottom',
                bbox=dict(boxstyle='round,pad=0.5',
                          facecolor='white',
                          edgecolor='gray',
                          alpha=0.8))

        ax.set_xlabel('True $h$ (MHz)', fontsize=font_size)
        ax.set_ylabel('Estimated $h$ (MHz)', fontsize=font_size)

        ax.tick_params(axis='both', labelsize=font_size, direction='in')
        ax.set_yticks([-0.03, -0.02, -0.01, 0])
        ax.set_xticks([-0.03, -0.02, -0.01, 0])
        ax.set_yticklabels([-30, -20, -10, 0])
        ax.set_xticklabels([-30, -20, -10, 0])

        ax.legend(loc='upper left', fontsize=14, framealpha=0.9)

        plt.tight_layout()
        plt.show()


if __name__ == '__main__':
    plot_est_vs_real()
