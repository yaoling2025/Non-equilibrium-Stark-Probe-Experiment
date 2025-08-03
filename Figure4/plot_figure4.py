import numpy as np
import matplotlib.pyplot as plt
from typing import Tuple, Optional
from scipy.optimize import curve_fit
from scipy import io
import utils
from matplotlib.lines import Line2D

EXPERIMENT_PATH = './'
COLORS = ['#293890', '#BF1D2D', '#BD9AAD', '#BD9AAD', '#BD9AAD', '#BD9AAD']


def load_data_for_fi(excited_qubit, tune_qubit, h, data_path, state_indices=[1]):
    file_path = f'{data_path}ExciteQ q{excited_qubit} TuneQ q{tune_qubit} J -8.0 MHz h {h} GHz with Corr with valid jointprobs.mat'
    mat_data = io.loadmat(file_path)

    probabilities = np.array(mat_data['single_probs'])
    total_states = probabilities.shape[0]

    if any(idx >= total_states for idx in state_indices):
        print('The index is overflow!')

    selected_probabilities = probabilities[state_indices]
    num_qubits = len(mat_data['single_probs'][0, 0, :])
    time_array = mat_data['delay'].flatten()
    coupling_strength = mat_data['targetCoupling'].item()
    center_frequency = mat_data['InteractFreq'].item()

    return selected_probabilities, num_qubits, time_array, coupling_strength, center_frequency


def load_data_for_variance(excited_qubit, tune_qubit, h_list, time_points, data_path,
                           state_indices=[0, 1, 2, 3, 4, 5, 6, 7]):
    count_data = []

    for h in h_list:
        file_path = f'{data_path}ExciteQ q{excited_qubit} TuneQ q{tune_qubit} J -8.0 MHz h {h} GHz with Corr with valid jointprobs.mat'
        mat_data = io.loadmat(file_path)
        time_array = mat_data['delay'].flatten()
        time_indices = []

        for t in time_points:
            indices = np.where(time_array == t)[0]
            if len(indices) == 0:
                print(f'Time point {t} does not exist in data, will be skipped')
                continue
            time_indices.append(indices[0])

        total_counts = np.sum(mat_data['ori_counts'][0][0])
        truncated_counts = np.array(mat_data['single_probs'] * total_counts)[state_indices]
        num_qubits = len(mat_data['single_probs'][0, 0, :])
        summed_counts = np.sum(truncated_counts, axis=0)
        count_data.append(summed_counts[time_indices])

    count_data = np.array(count_data)
    return (count_data.T / np.sum(count_data, axis=2).T).T, num_qubits


def extract_measurement_outcomes(excited_qubit, tune_qubit, h, time_point, data_path,
                                 num_qubits, outcome_indices=[-1]):
    file_path = f'{data_path}ExciteQ q{excited_qubit} TuneQ q{tune_qubit} J -8.0 MHz h {h} GHz with Corr with valid jointprobs.mat'
    mat_data = io.loadmat(file_path)

    time_array = mat_data['delay'].flatten()
    time_index = np.where(time_array == time_point)[0][0]
    outcomes = mat_data['states'][outcome_indices, time_index].flatten()

    powers_of_two = {2 ** i for i in range(num_qubits)}
    filtered_outcomes = [num for num in outcomes if num in powers_of_two]
    qubit_indices = [num_qubits - 1 - int(np.log2(i)) for i in filtered_outcomes]

    return qubit_indices


def create_batches(sequence, batch_size=10):
    return (sequence[i:i + batch_size] for i in range(0, len(sequence), batch_size))


def calculate_posterior_distribution(probability_matrix, measurement_sequence, parameter_values,
                                     prior_distribution, batch_size=120, iterations=1):
    num_outcomes = len(probability_matrix[0])
    num_parameters = len(parameter_values)

    posterior_means = []
    posterior_distributions = []
    posterior_variances = []
    maximum_aposteriori_estimates = []

    batch_iterator = create_batches(measurement_sequence, batch_size)

    for _ in range(iterations):
        batch_outcomes = next(batch_iterator)
        outcome_counts = np.bincount(batch_outcomes, minlength=num_outcomes)

        log_probabilities = np.array([
            np.log(prior_distribution[p_idx] + 1e-300) +
            np.sum(outcome_counts * np.log(probability_matrix[p_idx] + 1e-300))
            for p_idx in range(num_parameters)
        ])

        normalized_log_probs = log_probabilities - np.max(log_probabilities)
        posterior = np.exp(normalized_log_probs)
        posterior /= np.sum(posterior)

        prior_distribution = posterior
        mean_estimate = np.sum(parameter_values * posterior)

        posterior_means.append(mean_estimate)
        maximum_aposteriori_estimates.append(parameter_values[np.argmax(posterior)])
        posterior_variances.append(np.sum(posterior * (parameter_values - mean_estimate) ** 2))
        posterior_distributions.append(posterior)

    return posterior_distributions, posterior_means, posterior_variances, maximum_aposteriori_estimates


def compute_fisher_information_5point(likelihood, likelihood_p1, likelihood_p2,
                                      likelihood_m1, likelihood_m2, step_size):
    score = (-likelihood_p2 + 8 * likelihood_p1 - 8 * likelihood_m1 + likelihood_m2) / (12 * step_size)
    fisher_information = np.zeros(len(likelihood))

    for i in range(len(likelihood)):
        valid_mask = likelihood[i] > 0
        fisher_information[i] = np.sum((score[i][valid_mask] ** 2) / likelihood[i][valid_mask])

    return fisher_information


def compute_classical_fisher_information(excited_qubit=16, tune_qubit=12, h=-0.03,
                                         step_sizes=[0.0002, 0.0002], base_path=None,
                                         state_sets=range(30), num_seeds=4,
                                         apply_smoothing=False, smoothing_window=3,
                                         smoothing_gap=2):
    base_path = base_path or EXPERIMENT_PATH
    data_directory = f'{base_path}\\ExpeData\\'

    num_repetitions = len(state_sets)
    assert num_repetitions > num_seeds and num_repetitions % num_seeds == 0

    repetitions_per_seed = num_repetitions // num_seeds
    hs_experiment = np.round([h + 2 * step_sizes[0], h + step_sizes[0],
                              h, h - step_sizes[0], h - 2 * step_sizes[0]], 5)
    hs_simulation = np.round([h + 2 * step_sizes[1], h + step_sizes[1],
                              h, h - step_sizes[1], h - 2 * step_sizes[1]], 5)

    experiment_probabilities = []
    simulation_probabilities = []

    for idx, det_exp in enumerate(hs_experiment):
        probs_raw, num_qubits, time_points, coupling, frequency = load_data_for_fi(
            excited_qubit, tune_qubit, det_exp, data_directory, state_indices=state_sets)

        reorganized_probs = [
            np.mean(probs_raw[repetitions_per_seed * i:repetitions_per_seed * (i + 1)], axis=0)
            for i in range(num_seeds)
        ]
        reorganized_probs = np.array(reorganized_probs)

        h_simu = hs_simulation[idx]
        sim_probs = utils.run_quantum_walk(num_qubits, Ec=0, deltaFreq=h_simu, g_NN=coupling)

        experiment_probabilities.append(reorganized_probs)
        simulation_probabilities.append(sim_probs)

    experiment_probabilities = np.array(experiment_probabilities)
    simulation_probabilities = np.transpose(simulation_probabilities, [0, 2, 1])

    fisher_info_experiment = []

    for i in range(num_seeds):
        fi_exp = compute_fisher_information_5point(
            experiment_probabilities[2, i], experiment_probabilities[3, i],
            experiment_probabilities[4, i], experiment_probabilities[1, i],
            experiment_probabilities[0, i], step_sizes[0])
        if apply_smoothing:
            fi_exp, _ = apply_moving_average(fi_exp, window_size=smoothing_window, gap=smoothing_gap)
        fisher_info_experiment.append(fi_exp)

    fisher_info_experiment = np.array(fisher_info_experiment)
    fi_experiment_mean = np.mean(fisher_info_experiment, axis=0)
    fi_experiment_std = np.std(fisher_info_experiment, axis=0)

    fi_simulation = compute_fisher_information_5point(
        simulation_probabilities[2], simulation_probabilities[3],
        simulation_probabilities[4], simulation_probabilities[1],
        simulation_probabilities[0], step_sizes[1])
    if apply_smoothing:
        fi_simulation, _ = apply_moving_average(fi_simulation, window_size=smoothing_window, gap=smoothing_gap)

    return time_points, fi_experiment_mean, fi_experiment_std, fi_simulation


def apply_moving_average(data, window_size, gap):
    if window_size % 2 == 0:
        raise ValueError("Window size must be odd")

    data = np.array(data)
    smoothed_data = np.zeros_like(data)
    half_window = window_size // 2

    sample_indices_list = []

    for i in range(len(data)):
        indices = [i + j * gap for j in range(-half_window, half_window + 1)
                   if 0 <= i + j * gap < len(data)]

        smoothed_data[i] = np.mean(data[indices])
        sample_indices_list.append(indices)

    return smoothed_data, sample_indices_list


def compute_variance(excited_qubit=16, tune_qubit=12, true_h=-0.03,
                     h_range=[-0.029, -0.0311, -0.0002], time_points=np.arange(0, 151, 5),
                     training_states=range(9), test_states=[-1], window_size=3,
                     window_gap=2, batch_size=120, num_measurements=120,
                     num_seeds=10, base_path=EXPERIMENT_PATH):
    base_path = base_path or EXPERIMENT_PATH
    data_directory = f'{base_path}\\ExpeData\\'

    half_window = window_size // 2
    time_windows = []

    for i in range(len(time_points)):
        window_times = [time_points[idx] for j in range(-half_window, half_window + 1)
                        if 0 <= (idx := i + j * window_gap) < len(time_points)]
        time_windows.append(window_times)

    h_values = np.round(np.arange(*h_range), 5)
    variance_per_time = []

    for time_window in time_windows:
        print(f'Running time points for {time_window}')
        probability_distributions, num_qubits = load_data_for_variance(
            excited_qubit, tune_qubit, h_values, time_window, data_directory,
            state_indices=training_states)

        transposed_probabilities = np.transpose(probability_distributions, [1, 0, 2])
        uniform_prior = np.ones(len(h_values))

        batch_generators = {}
        measurement_batches = {}

        for time in time_window:
            observed_outcomes = extract_measurement_outcomes(
                excited_qubit, tune_qubit, true_h, time, data_directory,
                num_qubits, outcome_indices=test_states)
            total_measurements = num_seeds * num_measurements
            if total_measurements > len(observed_outcomes):
                print('Wrong!!! num_seed * M is too large')

            batch_generators[str(time)] = create_batches(observed_outcomes, num_measurements)

        parameter_estimates = []

        for seed_idx in range(num_seeds):
            for time in time_window:
                measurement_batches[str(time)] = next(batch_generators[str(time)])

            current_posterior = uniform_prior

            for i, time in enumerate(time_window):
                results = calculate_posterior_distribution(
                    transposed_probabilities[i], measurement_batches[str(time)],
                    h_values, batch_size=batch_size, iterations=1,
                    prior_distribution=current_posterior)
                current_posterior = results[0][-1]

                if i == len(time_window) - 1:
                    parameter_estimates.append(results[3][-1])

        variance_per_time.append(np.var(parameter_estimates))

    return variance_per_time


def fit_power_law_model(x: np.ndarray, y: np.ndarray) -> Tuple[Optional[float], Optional[float]]:
    def power_law(x, amplitude, exponent):
        return amplitude * x ** exponent

    valid_points = (y > 0) & (x > 0)
    x_valid = x[valid_points]
    y_valid = y[valid_points]

    if len(x_valid) < 3:
        print(f"Insufficient data points: only {len(x_valid)} valid points, need at least 3")
        return None, None

    try:
        bounds = ([1e-10, -10], [1e10, 10])
        optimal_params, _ = curve_fit(power_law, x_valid, y_valid, p0=[1, 2],
                                      bounds=bounds, maxfev=10000)

        print(f"Power law fitting completed: amplitude={optimal_params[0]:.4e}, "
              f"exponent={optimal_params[1]:.4f}")

        return optimal_params[0], optimal_params[1]
    except (RuntimeError, ValueError) as e:
        print(f"Fitting failed: {str(e)}")
        return None, None


def plot_estimation_results(ax, excited_qubit=16, tune_qubit=12, true_h=-0.03,
                            window_size=5, window_gap=2, step_sizes=[0.0002, 0.0002],
                            sample_size=120, variance_seeds=10, fisher_state_sets=range(0, 27),
                            fisher_seeds=4, training_states=range(9), test_states=[-1]):
    time_array, fisher_exp_mean, fisher_exp_std, fisher_sim = compute_classical_fisher_information(
        excited_qubit=excited_qubit, tune_qubit=tune_qubit, h=true_h,
        step_sizes=step_sizes, base_path=EXPERIMENT_PATH, state_sets=fisher_state_sets,
        num_seeds=fisher_seeds, apply_smoothing=True, smoothing_window=window_size,
        smoothing_gap=window_gap)

    variance_values = compute_variance(
        excited_qubit=excited_qubit, tune_qubit=tune_qubit, true_h=true_h,
        h_range=[-0.029, -0.0311, -0.0002], time_points=time_array,
        training_states=training_states, test_states=test_states,
        window_size=window_size, window_gap=window_gap, batch_size=sample_size,
        num_measurements=sample_size, num_seeds=variance_seeds, base_path=EXPERIMENT_PATH)

    fitting_interval = 1

    if len(time_array) >= 3:
        amplitude, exponent = fit_power_law_model(
            time_array[::fitting_interval], 1.0 / np.array(variance_values[::fitting_interval]))
    else:
        amplitude, exponent = None, None
        print("Insufficient data points for power law fitting")

    reciprocal_variance = 1 / np.array(variance_values)
    scaled_fisher_exp = fisher_exp_mean * sample_size * window_size
    scaled_fisher_sim = fisher_sim * sample_size * window_size
    plotting_interval = 1

    error_bars = ax.errorbar(
        time_array[::plotting_interval], scaled_fisher_exp[::plotting_interval],
        fisher_exp_std[::plotting_interval] * sample_size * window_size,
        fmt='o', ecolor=COLORS[0], color=COLORS[0], elinewidth=3, capsize=0,
        markeredgewidth=3, capthick=1, markeredgecolor=COLORS[0], markersize=8,
        alpha=0.6, label=r'Exp. $M\mathcal{F}_C^{\, \text{avg}}$')

    ax.plot(time_array, scaled_fisher_sim, color=COLORS[0], linestyle='-',
            label=r'Simu. $M\mathcal{F}_C^{\, \text{avg}}$', alpha=0.8, linewidth=3)

    ax.plot(time_array[::plotting_interval], reciprocal_variance[::plotting_interval],
            marker='s', linestyle='--', color=COLORS[1], label=r'$1/\delta^2 h$',
            alpha=0.8, linewidth=3, markersize=8)

    fitted_curve = None
    if amplitude is not None and exponent is not None:
        x_fit = np.linspace(np.min(time_array), np.max(time_array), 1000)
        y_fit = amplitude * x_fit ** exponent

        fitted_curve = ax.plot(x_fit, y_fit, color=COLORS[3],
                               linestyle=(2, (6, 2, 2, 2)),
                               label=rf'Fit: $\alpha$={amplitude:.2e}, $\beta$={exponent:.2f}',
                               linewidth=3)

    legend_elements = [
        Line2D([0], [0], color=COLORS[0], lw=3, linestyle='-'),
        error_bars,
        Line2D([0], [0], color=COLORS[1], lw=3, linestyle='--', marker='s', markersize=8),
    ]

    legend_labels = [r'Simu. $\mathcal{M}\mathcal{F}_C^{\, \text{avg}}$',
                     r'Exp. $\mathcal{M}\mathcal{F}_C^{\, \text{avg}}$',
                     '$1/\delta^{2}h$']

    if fitted_curve is not None:
        custom_line = Line2D([0], [0], color=COLORS[3], lw=3)
        custom_line.set_linestyle((2, (6, 2, 2, 2)))
        legend_elements.append(custom_line)
        legend_labels.append(rf'Fit: $\alpha$={amplitude:.2e}, $\beta$={exponent:.2f}')

    ax.legend()
    ax.set_xlabel('Time, $t$ (ns)', fontsize=16)

    for spine in ax.spines.values():
        spine.set_linewidth(1.5)
    ax.tick_params(width=1.5, length=4)

    return ax


def create_visualization(ax, window_size):
    plot_estimation_results(
        ax, excited_qubit=16, tune_qubit=12, true_h=-0.03,
        window_size=window_size, window_gap=1, sample_size=100,
        variance_seeds=200, fisher_state_sets=range(30), fisher_seeds=5,
        training_states=range(10), test_states=list(range(-20, 0)))
    ax.set_title(f'k={window_size}')


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    # The unit of Fiser information in the plots is set to GHz^-2
    create_visualization(axes[0], 5)
    create_visualization(axes[1], 7)
    plt.show()
