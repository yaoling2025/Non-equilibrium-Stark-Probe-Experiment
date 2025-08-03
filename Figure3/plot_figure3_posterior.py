"""
This script visualizes the posterior distribution based on preprocessed data.

Before running this script, make sure to execute `prepare_plotting_data.py`
to generate the necessary data files required for plotting.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import interpolate
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import matplotlib.colors as mcolors


def create_gaussian_like_curve(center=0, height=1, width=1, n_points=100):
    x = np.linspace(center - 4 * width, center + 4 * width, n_points)
    y = height * np.exp(-0.5 * ((x - center) / width) ** 2)
    return x, y


def plot_3d_curves(ax, curves_data, z_positions=None, colors=None, labels=None,
                   figsize=(14, 10), alpha=0.6, fill=True, smooth=True,
                   smooth_factor=1000, elevation=20, azimuth=45,
                   smooth_method='monotonic', clip_negative=True,
                   slice_x=None, slice_color='lightgray', slice_alpha=0.3,
                   occluded_alpha=0.25, occluded_style='-',
                   slice_grid=False, add_time_labels=True, t_labels=None,
                   add_shadows=True, gradient_fill=True,
                   x_ticks=None, x_tick_labels=None, x_axis_label=None):
    if colors is None:
        colors = ['#fecea8', '#ff847c', '#a2d5f2', '#e84a5f', '#07689f']

    edge_colors_map = {
        '#FF6B6B': '#CC5555',
        '#4ECDC4': '#3BA99C',
        '#45B7D1': '#3691A7',
        '#FFA07A': '#CC8062',
        '#98D8C8': '#7AB0A0',
        '#FFD93D': '#CCAC31',
        'default': lambda c: tuple(np.array(mcolors.to_rgb(c)) * 0.8)
    }

    if z_positions is None:
        z_positions = list(range(len(curves_data)))

    verts_front = []
    verts_back = []

    all_y_vals = []
    all_x_vals = []

    for i, (curve_data, z_pos) in enumerate(zip(curves_data, z_positions)):
        if isinstance(curve_data, tuple):
            x_vals, y_vals = curve_data
        elif isinstance(curve_data, dict):
            x_vals, y_vals = curve_data['x'], curve_data['y']
        else:
            raise ValueError("Each curve must be a tuple (x, y) or dict {'x': x, 'y': y}")

        x_vals = np.array(x_vals)
        y_vals = np.array(y_vals)

        all_x_vals.extend(x_vals)
        all_y_vals.extend(y_vals)

        if smooth and len(x_vals) > 3:
            try:
                sorted_indices = np.argsort(x_vals)
                x_sorted = x_vals[sorted_indices]
                y_sorted = y_vals[sorted_indices]

                if smooth_method == 'monotonic':
                    from scipy.interpolate import PchipInterpolator
                    f = PchipInterpolator(x_sorted, y_sorted)
                else:
                    f = interpolate.interp1d(x_sorted, y_sorted, kind='cubic', fill_value='extrapolate')

                x_smooth = np.linspace(x_sorted.min(), x_sorted.max(), smooth_factor)
                y_smooth = f(x_smooth)

                if clip_negative:
                    y_smooth = np.maximum(y_smooth, 0)

                x_plot, y_plot = x_smooth, y_smooth
            except:
                x_plot, y_plot = x_vals, y_vals
        else:
            x_plot, y_plot = x_vals, y_vals

        color = colors[i % len(colors)]
        if color in edge_colors_map:
            edge_color = edge_colors_map[color]
        else:
            edge_color = edge_colors_map['default'](color)

        if add_shadows:
            shadow_alpha = 0.15
            ax.plot(x_plot, np.full_like(x_plot, z_pos), np.zeros_like(x_plot),
                    color='gray', linewidth=2.5, alpha=shadow_alpha, zorder=1)

        if slice_x is not None:
            mask_front = x_plot <= slice_x
            mask_back = x_plot >= slice_x

            if np.any(mask_front) and np.any(mask_back):
                y_at_slice = np.interp(slice_x, x_plot, y_plot)

                ax.plot(x_plot, np.full_like(x_plot, z_pos), y_plot,
                        color=edge_color, linewidth=2.5, alpha=1,
                        zorder=15, solid_capstyle='round', solid_joinstyle='round')

                x_front = x_plot[mask_front]
                y_front = y_plot[mask_front]
                if len(x_front) > 0 and x_front[-1] < slice_x:
                    x_front = np.append(x_front, slice_x)
                    y_front = np.append(y_front, y_at_slice)

                ax.plot(x_front, np.full_like(x_front, z_pos), y_front,
                        color=edge_color, linewidth=2.5, zorder=20, alpha=1,
                        solid_capstyle='round', solid_joinstyle='round')

                if fill:
                    vertices_front = []
                    for j in range(len(x_front)):
                        vertices_front.append([x_front[j], y_front[j]])
                    vertices_front.append([x_front[-1], 0])
                    vertices_front.append([x_front[0], 0])

                    x_back = x_plot[mask_back]
                    y_back = y_plot[mask_back]
                    if len(x_back) > 0 and x_back[0] > slice_x:
                        x_back = np.insert(x_back, 0, slice_x)
                        y_back = np.insert(y_back, 0, y_at_slice)

                    vertices_back = []
                    for j in range(len(x_back)):
                        vertices_back.append([x_back[j], y_back[j]])
                    vertices_back.append([x_back[-1], 0])
                    vertices_back.append([x_back[0], 0])

                    verts_front.append((vertices_front, z_pos, color, edge_color, alpha))
                    verts_back.append((vertices_back, z_pos, color, edge_color, alpha * 0.3))

            elif np.all(mask_front):
                ax.plot(x_plot, np.full_like(x_plot, z_pos), y_plot,
                        color=edge_color, linewidth=2.5, zorder=20,
                        solid_capstyle='round', solid_joinstyle='round')

                if fill:
                    vertices = []
                    for j in range(len(x_plot)):
                        vertices.append([x_plot[j], y_plot[j]])
                    vertices.append([x_plot[-1], 0])
                    vertices.append([x_plot[0], 0])
                    verts_front.append((vertices, z_pos, color, edge_color, alpha))

            elif np.all(mask_back):
                ax.plot(x_plot, np.full_like(x_plot, z_pos), y_plot,
                        color=edge_color, linewidth=2.5, alpha=occluded_alpha,
                        linestyle=occluded_style, zorder=5,
                        solid_capstyle='round', solid_joinstyle='round')

                if fill:
                    vertices = []
                    for j in range(len(x_plot)):
                        vertices.append([x_plot[j], y_plot[j]])
                    vertices.append([x_plot[-1], 0])
                    vertices.append([x_plot[0], 0])
                    verts_back.append((vertices, z_pos, color, edge_color, alpha * 0.6))

        else:
            ax.plot(x_plot, np.full_like(x_plot, z_pos), y_plot,
                    color=edge_color, linewidth=2.5, zorder=10,
                    solid_capstyle='round', solid_joinstyle='round')

            if fill:
                vertices = []
                for j in range(len(x_plot)):
                    vertices.append([x_plot[j], y_plot[j]])
                vertices.append([x_plot[-1], 0])
                vertices.append([x_plot[0], 0])
                verts_front.append((vertices, z_pos, color, edge_color, alpha))

    if fill and verts_back:
        for vertices, z_pos, color, edge_color, alpha_val in verts_back:
            poly = PolyCollection([vertices], alpha=alpha_val, facecolors=[color],
                                  edgecolors='none', linewidths=0)
            ax.add_collection3d(poly, zs=[z_pos], zdir='y')

    if slice_x is not None:
        y_min, y_max = min(z_positions), max(z_positions)
        z_min = 0
        z_max = max(all_y_vals) * 1.1

        slice_verts = [
            [slice_x, y_min, z_min],
            [slice_x, y_min, z_max],
            [slice_x, y_max, z_max],
            [slice_x, y_max, z_min]
        ]

        slice_plane = Poly3DCollection([slice_verts], alpha=slice_alpha,
                                       facecolor='#E0E0E0',
                                       edgecolor='#BDBDBD',
                                       linewidth=1.5,
                                       zorder=10)
        ax.add_collection3d(slice_plane)

        if slice_grid:
            n_grid_lines = 4
            for z in np.linspace(z_min, z_max, n_grid_lines):
                ax.plot([slice_x, slice_x], [y_min, y_max], [z, z],
                        color='#CCCCCC', alpha=0.3, linewidth=0.8, zorder=11)

        for i, (curve_data, z_pos) in enumerate(zip(curves_data, z_positions)):
            if isinstance(curve_data, tuple):
                x_vals, y_vals = curve_data
            elif isinstance(curve_data, dict):
                x_vals, y_vals = curve_data['x'], curve_data['y']

            x_vals = np.array(x_vals)
            y_vals = np.array(y_vals)

            if x_vals.min() <= slice_x <= x_vals.max():
                sorted_indices = np.argsort(x_vals)
                x_sorted = x_vals[sorted_indices]
                y_sorted = y_vals[sorted_indices]

                y_at_slice = np.interp(slice_x, x_sorted, y_sorted)

                ax.scatter([slice_x], [z_pos], [y_at_slice],
                           color=colors[i % len(colors)],
                           s=120, edgecolor='white', linewidth=2.5, zorder=25,
                           alpha=0.9)

                ax.plot([slice_x, slice_x], [z_pos, z_pos], [y_at_slice, 0],
                        color=colors[i % len(colors)], linewidth=2.5, zorder=18,
                        alpha=0.6, linestyle='-')

                ax.scatter([slice_x], [z_pos], [0],
                           color=colors[i % len(colors)],
                           s=60, marker='o', alpha=0.4, zorder=19)

    if fill and verts_front:
        for vertices, z_pos, color, edge_color, alpha_val in verts_front:
            poly = PolyCollection([vertices], alpha=alpha_val, facecolors=[color],
                                  edgecolors='none', linewidths=0)
            ax.add_collection3d(poly, zs=[z_pos], zdir='y')

    ax.view_init(elev=elevation, azim=azimuth)

    ax.set_axis_off()

    x_range = ax.get_xlim()
    y_range = ax.get_ylim()

    x_grid = np.linspace(x_range[0], x_range[1], 15)
    y_grid = np.linspace(y_range[0], y_range[1], 15)

    for x in x_grid:
        ax.plot([x, x], [y_range[0], y_range[1]], [0, 0],
                color='#E0E0E0', alpha=0.4, linewidth=0.5)
    for y in y_grid:
        ax.plot([x_range[0], x_range[1]], [y, y], [0, 0],
                color='#E0E0E0', alpha=0.4, linewidth=0.5)

    if x_ticks is None:
        x_ticks = np.array([-0.03, -0.025, -0.020, -0.015, -0.010, -0.005, 0])

    if x_tick_labels is None:
        x_tick_labels = [-30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0]

    for i, (x_tick, x_label) in enumerate(zip(x_ticks, x_tick_labels)):
        ax.plot([x_tick, x_tick], [y_range[0], y_range[0] - 0.1], [0, 0],
                color='#424242', linewidth=1.5, alpha=0.8)

        ax.text(x_tick, y_range[0] - 0.5, 0, x_label,
                color='#424242', fontsize=14, fontweight='medium',
                horizontalalignment='center', verticalalignment='top',
                zorder=16, fontfamily='sans-serif')

    if x_axis_label is not None:
        x_center = (x_range[0] + x_range[1]) / 2
        ax.text(x_center, y_range[0] - 1.5, 0, x_axis_label,
                color='#424242', fontsize=14, fontweight='bold',
                horizontalalignment='center', verticalalignment='top',
                zorder=16, fontfamily='sans-serif')

        y_center = (y_range[0] + y_range[1]) / 2
        ax.text(x_range[1] * 4, y_center, 0, 'Time(ns)',
                color='#424242', fontsize=16, fontweight='bold',
                horizontalalignment='center', verticalalignment='center',
                rotation=0, zorder=17, fontfamily='sans-serif')

    ground_x = [x_range[0], x_range[1], x_range[1], x_range[0], x_range[0]]
    ground_y = [y_range[0], y_range[0], y_range[1], y_range[1], y_range[0]]
    ground_z = [0, 0, 0, 0, 0]
    ax.plot(ground_x, ground_y, ground_z, color='#757575', linewidth=1.5, alpha=0.8)

    ground_verts = [
        [x_range[0], y_range[0], 0],
        [x_range[1], y_range[0], 0],
        [x_range[1], y_range[1], 0],
        [x_range[0], y_range[1], 0]
    ]
    ground_plane = Poly3DCollection([ground_verts], alpha=0.02,
                                    facecolor='#9E9E9E',
                                    edgecolor='none')
    ax.add_collection3d(ground_plane)

    if add_time_labels and z_positions is not None:
        if not t_labels:
            t_labels = [f't{i + 1}' for i in range(len(z_positions))]

        for i, (y_pos, label) in enumerate(zip(z_positions, t_labels)):
            ax.plot([x_range[0], x_range[1]], [y_pos, y_pos], [0, 0],
                    color='#BDBDBD', linestyle='--', alpha=0.5, linewidth=1.2, zorder=15)

            ax.text(x_range[1] * 1.5, y_pos, 0, label,
                    color='#424242', fontsize=14, fontweight='medium',
                    horizontalalignment='left', verticalalignment='center',
                    zorder=16, fontfamily='sans-serif')

    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)

    return ax


def plot(ax):
    curve1 = (np.load('./visualization_data/posterior_curves.npz')['h_lst'],
              np.load('./visualization_data/posterior_curves.npz')['curve1'])
    curve2 = (np.load('./visualization_data/posterior_curves.npz')['h_lst'],
              np.load('./visualization_data/posterior_curves.npz')['curve2'])
    curve3 = (np.load('./visualization_data/posterior_curves.npz')['h_lst'],
              np.load('./visualization_data/posterior_curves.npz')['curve3'])
    curve4 = (np.load('./visualization_data/posterior_curves.npz')['h_lst'],
              np.load('./visualization_data/posterior_curves.npz')['curve4'])

    custom_colors = ['#ff9a00', '#c3bef0', '#07689f', '#e84a5f', '#9df3c4']

    custom_x_ticks = np.array([-0.03, -0.025, -0.02, -0.015, -0.01, -0.005, 0])
    custom_x_labels = [-30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0]

    ax = plot_3d_curves(ax=ax,
                        curves_data=[curve1, curve2, curve3, curve4],
                        z_positions=[0, 2, 4, 6],
                        colors=custom_colors,
                        labels=['Dataset A', 'Dataset B', 'Dataset C', 'Dataset D'],
                        alpha=0.6,
                        fill=True,
                        smooth=True,
                        smooth_method='monotonic',
                        clip_negative=True,
                        elevation=22,
                        azimuth=-60,
                        slice_x=-0.02,
                        slice_color='#424242',
                        slice_alpha=0.3,
                        occluded_alpha=0.25,
                        occluded_style='-',
                        slice_grid=False,
                        add_time_labels=True,
                        t_labels=['80', '100', '140', '(80,100,140)'],
                        add_shadows=True,
                        gradient_fill=True,
                        x_ticks=custom_x_ticks,
                        x_tick_labels=custom_x_labels,
                        x_axis_label='h(MHz)'
                        )

    return ax


if __name__ == "__main__":
    fig, ax = plt.subplots(figsize=(14, 10), subplot_kw={'projection': '3d'})
    plot(ax)
    plt.show()
