"""
This script visualizes the estimation vs. real values based on preprocessed data.

Before running this script, make sure to execute `prepare_plotting_data.py`
to generate the necessary data files required for plotting.
"""

import numpy as np
from pylab import plt

custom_colors = ['#07689f', '#07689f', '#07689f', '#e84a5f', '#07689f']

if __name__ == "__main__":
    results_2_excitations = np.load('./visualization_data/estimation_double_excitations.npz', allow_pickle=True)
    h_list = results_2_excitations['h_lst']
    fig, axes = plt.subplots(2, 2, squeeze=False, sharex=True, figsize=(14, 10))
    axes = axes.flatten()
    indices = slice(None, None, 4)

    for i in range(4):
        axes[i].plot(h_list, h_list, '--', color='k', label='True $h$', linewidth=2.0, alpha=0.6)
        axes[i].errorbar(h_list[indices], results_2_excitations['mean'][i][indices],
                         yerr=results_2_excitations['std'][i][indices], fmt='s',
                         color=custom_colors[i],
                         ecolor=custom_colors[i],
                         markerfacecolor=custom_colors[i],
                         markeredgecolor=custom_colors[i],
                         markersize=8,
                         capsize=4,
                         capthick=1.5,
                         elinewidth=2,
                         alpha=0.8,
                         label='Estimated $h$')

    for i in range(4):
        axes[i].tick_params(axis='both', labelsize=14, direction='in')
        axes[i].set_yticks([-0.03, -0.02, -0.01, 0])
        axes[i].set_xticks([-0.03, -0.02, -0.01, 0])
        axes[i].set_ylim([-0.034, 0.004])
        axes[i].set_xlim([-0.032, 0.002])
        axes[i].set_xlabel('True $h$ (GHz)', fontsize=18)
        axes[i].set_ylabel('Estimated $h$ (GHz)', fontsize=18)
    plt.tight_layout()
    plt.show()
