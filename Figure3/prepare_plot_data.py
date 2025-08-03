"""
This script processes raw experimental data and generates intermediate data
that can be directly used for plotting. The output is saved in the
"visualization_data" folder.

Before running this script, make sure the correct experimental data folder "ExpeData"
is located in the same directory as this script.
"""

import numpy as np
import scipy.io
from pathlib import Path
import os
from typing import List, Dict


def load_experimental_data(h_value: float, save_dir: str, excited_qubits: List[str]):
    path = Path(__file__).resolve().parent
    filename = (f"ExciteQ {' '.join(excited_qubits)} "
                f"TuneQ q12 J -8.0 MHz h {h_value} GHz with Corr with valid jointprobs.mat")
    file_path = path / "ExpeData" / filename
    return scipy.io.loadmat(str(file_path))


def extract_probability_distribution(
        h_values: np.ndarray,
        time_points: List[int],
        train_indices: range,
        save_dir: str,
        excited_qubits: List[str]
):
    probabilities = []

    for h in h_values:
        mat_data = load_experimental_data(h, save_dir, excited_qubits)
        delay_times = mat_data['delay'].flatten()

        time_indices = []
        for t in time_points:
            idx = np.where(delay_times == t)[0]
            if len(idx) == 0:
                print(f'Time point {t} not found in data, skipping')
                continue
            time_indices.append(idx[0])

        total_counts = np.sum(mat_data['ori_counts'][0][0])
        probs = np.array(mat_data['single_probs'] * total_counts)[train_indices]
        num_qubits = len(mat_data['single_probs'][0, 0, :])

        prob_sum = np.sum(probs, axis=0)
        probabilities.append(prob_sum[time_indices])

    probabilities = np.array(probabilities)
    for i in range(len(probabilities)):
        probabilities[i] = (probabilities[i].T / np.sum(probabilities[i], axis=1)).T

    return probabilities, num_qubits


def extract_test_data(
        h_value: float,
        time_point: int,
        test_indices: List[int],
        save_dir: str,
        excited_qubits: List[str]
):
    mat_data = load_experimental_data(h_value, save_dir, excited_qubits)
    delay_times = mat_data['delay'].flatten()
    time_idx = np.where(delay_times == time_point)[0][0]

    outcomes = mat_data['states'][test_indices, time_idx].flatten()
    num_qubits = len(mat_data['single_probs'][0, 0, :])

    powers_of_two = {2 ** i for i in range(num_qubits)}
    filtered = [num_qubits - 1 - int(np.log2(num))
                for num in outcomes if num in powers_of_two]

    return np.array(filtered)


def bayesian_update(
        probabilities: np.ndarray,
        observations: np.ndarray,
        prior: np.ndarray,
        h_values: np.ndarray,
        use_mean: bool = False
):
    num_outcomes = len(probabilities[0])
    pattern_counts = np.bincount(observations, minlength=num_outcomes)

    log_probs = []
    for p_index in range(len(h_values)):
        log_prob = np.log(prior[p_index] + 1e-300)
        log_prob += np.sum(pattern_counts * np.log(probabilities[p_index] + 1e-300))
        log_probs.append(log_prob)

    log_probs = np.array(log_probs)

    log_probs_shifted = log_probs - np.max(log_probs)
    posterior = np.exp(log_probs_shifted)
    posterior /= np.sum(posterior)

    if use_mean:
        estimate = np.sum(h_values * posterior)
    else:
        estimate = h_values[np.argmax(posterior)]

    return posterior, estimate


def get_data_indices_for_display(time_points: List[int], selected_times: List[int]):
    if selected_times == [time_points[0]]:
        return [1]
    elif selected_times == [time_points[1]]:
        return [3]
    elif selected_times == [time_points[2]]:
        return [2]
    else:
        return [1, 3, 2]


def estimate_posterior_for_h(
        h_true: float,
        selected_times: List[int],
        h_values: np.ndarray,
        time_points: List[int],
        batch_size: int,
        num_seeds: int,
        test_indices: List[int],
        save_dir: str,
        excited_qubits: List[str],
        train_indices: range,
        use_mean: bool = False
):
    prob_dist, num_qubits = extract_probability_distribution(
        h_values, time_points, train_indices, save_dir, excited_qubits
    )
    prob_transposed = np.transpose(prob_dist, [1, 0, 2])

    test_data_dict = {}
    for time_point in selected_times:
        test_data = extract_test_data(h_true, time_point, test_indices, save_dir, excited_qubits)
        num_needed = num_seeds * (batch_size // len(selected_times))

        if num_needed > len(test_data):
            raise ValueError('Error: num_seed * batch_size is too large for available data')

        test_data_dict[str(time_point)] = test_data[:num_needed]

    prior = np.ones(len(h_values))
    display_indices = get_data_indices_for_display(time_points, selected_times)

    for i, time_point in enumerate(selected_times):
        time_index = time_points.index(time_point)

        start_idx = display_indices[i] * (batch_size // len(selected_times))
        end_idx = (display_indices[i] + 1) * (batch_size // len(selected_times))
        observations = test_data_dict[str(time_point)][start_idx:end_idx]

        posterior, estimate_value = bayesian_update(
            prob_transposed[time_index], observations, prior, h_values, use_mean
        )
        prior = posterior

    return {
        'posterior': posterior,
        'estimate_value': estimate_value,
    }


def estimate_all_h_values(
        selected_times: List[int],
        h_values: np.ndarray,
        time_points: List[int],
        batch_size: int,
        num_seeds: int,
        test_indices: List[int],
        save_dir: str,
        excited_qubits: List[str],
        train_indices: range,
        use_mean: bool = False
):
    prob_dist, num_qubits = extract_probability_distribution(
        h_values, time_points, train_indices, save_dir, excited_qubits
    )
    prob_transposed = np.transpose(prob_dist, [1, 0, 2])

    all_estimates = []

    for h in h_values:
        h_estimates = []

        test_data_dict = {}
        for t in selected_times:
            test_data = extract_test_data(h, t, test_indices, save_dir, excited_qubits)
            num_needed = num_seeds * (batch_size // len(selected_times))

            if num_needed > len(test_data):
                raise ValueError('Error: num_seed * batch_size is too large for available data')

            test_data_dict[str(t)] = test_data[:num_needed]

        for seed in range(num_seeds):
            prior = np.ones(len(h_values))

            for i, t in enumerate(selected_times):
                time_index = time_points.index(t)

                start_idx = seed * (batch_size // len(selected_times))
                end_idx = (seed + 1) * (batch_size // len(selected_times))
                observations = test_data_dict[str(t)][start_idx:end_idx]

                posterior, estimate_value = bayesian_update(
                    prob_transposed[time_index], observations, prior, h_values, use_mean
                )
                prior = posterior

                if i == len(selected_times) - 1:
                    h_estimates.append(estimate_value)

        all_estimates.append(h_estimates)

    mean_estimates = np.mean(all_estimates, axis=1)
    std_estimates = np.std(all_estimates, axis=1)

    return mean_estimates, std_estimates


def save_results(results: Dict, h_values: np.ndarray, save_path: str = './visualization_data/'):
    os.makedirs(save_path, exist_ok=True)

    np.savez(
        save_path + 'posterior_curves.npz',
        h_lst=h_values,
        curve1=results[0]['posterior_curve'],
        curve2=results[1]['posterior_curve'],
        curve3=results[2]['posterior_curve'],
        curve4=results[3]['posterior_curve']
    )

    np.savez(
        save_path + 'error_bar.npz',
        h_lst=h_values,
        mean=[results[0]['mean_bayes'], results[1]['mean_bayes'],
              results[2]['mean_bayes'], results[3]['mean_bayes']],
        std=[results[0]['std_bayes'], results[1]['std_bayes'],
             results[2]['std_bayes'], results[3]['std_bayes']]
    )


def main():
    excited_qubits = ['q16']
    time_points = [80, 100, 140]
    h_start, h_end, h_step = -0.0, -0.0301, -0.0005
    h_true = -0.02
    save_dir = 'Figure3'
    train_indices = range(9)
    test_indices = [-1]
    batch_size = 60
    num_seeds = 50
    use_mean = False
    save_data = True

    h_values = np.round(np.arange(h_start, h_end, h_step), 5)

    time_configs = {
        0: [time_points[0]],
        1: [time_points[1]],
        2: [time_points[2]],
        3: time_points
    }

    results = {}
    for idx, selected_times in time_configs.items():
        print(f'Processing time configuration {idx}: {selected_times}')

        posterior_results = estimate_posterior_for_h(
            h_true, selected_times, h_values, time_points, batch_size,
            num_seeds, test_indices, save_dir, excited_qubits, train_indices, use_mean
        )

        mean_bayes, std_bayes = estimate_all_h_values(
            selected_times, h_values, time_points, batch_size,
            num_seeds, test_indices, save_dir, excited_qubits, train_indices, use_mean
        )

        results[idx] = {
            'posterior_curve': posterior_results['posterior'],
            'single_estimate_value': posterior_results['estimate_value'],
            'mean_bayes': mean_bayes,
            'std_bayes': std_bayes,
        }

    if save_data:
        save_results(results, h_values)
        print('Results saved successfully!')


if __name__ == '__main__':
    main()
