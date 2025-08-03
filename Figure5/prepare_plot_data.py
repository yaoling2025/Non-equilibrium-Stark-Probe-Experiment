"""
This script processes raw experimental data and generates intermediate data
that can be directly used for plotting. The output is saved in the
"visualization_data" folder.

Before running this script, make sure the correct experimental data folder "ExpeData"
is located in the same directory as this script.
"""

import os
import numpy as np
import scipy.io
from pathlib import Path
from typing import List, Tuple, Optional, Dict
from dataclasses import dataclass
import math


@dataclass
class ExperimentConfig:
    excited_qubits: List[str]
    time_points: List[int]
    h_range: Tuple[float, float, float]
    h_true: float
    save_dir: str
    train_index: range
    test_index: List[int]
    batch_size: int
    num_seed: int
    selected_seed_index_to_display: Optional[int] = None


class BayesianEstimator:
    def __init__(self, config: ExperimentConfig):
        self.config = config
        self.path = Path(__file__).resolve().parents
        self.h_list = np.round(np.arange(*config.h_range), 5)

    def round_up(self, number, decimals=0):
        multiplier = 10 ** decimals
        return math.ceil(number * multiplier) / multiplier

    def load_experimental_data(self, h_value: float) -> dict:
        filename = (f"ExciteQ {' '.join(self.config.excited_qubits)} "
                    f"TuneQ q12 J -8.0 MHz h {h_value} GHz with Corr with valid jointprobs.mat")
        file_path = "./ExpeData/" + filename
        return scipy.io.loadmat(str(file_path))

    def get_probability_distribution(self) -> Tuple[np.ndarray, int]:
        probabilities = []

        for h in self.h_list:
            mat_data = self.load_experimental_data(h)
            tlist = mat_data['delay'].flatten()

            time_indices = []
            for t in self.config.time_points:
                idx = np.where(tlist == t)[0]
                if len(idx) == 0:
                    print(f'Time point {t} not found in data, skipping')
                    continue
                time_indices.append(idx[0])

            stats = np.sum(mat_data['ori_counts'][0][0])
            probs = np.array(mat_data['single_probs'] * stats)[self.config.train_index]
            num_qubits = len(mat_data['single_probs'][0, 0, :])
            prob_sum = np.sum(probs, axis=0)
            probabilities.append(prob_sum[time_indices])

        probabilities = np.array(probabilities)
        for i in range(len(probabilities)):
            probabilities[i] = (probabilities[i].T / np.sum(probabilities[i], axis=1)).T

        return probabilities, num_qubits

    def get_test_data(self, h_value: float, time_point: int) -> np.ndarray:
        mat_data = self.load_experimental_data(h_value)
        tlist = mat_data['delay'].flatten()
        time_idx = np.where(tlist == time_point)[0][0]

        outcomes = mat_data['states'][self.config.test_index, time_idx].flatten()
        num_qubits = len(mat_data['single_probs'][0, 0, :])

        powers_of_two = {2 ** i for i in range(num_qubits)}
        filtered = [num_qubits - 1 - int(np.log2(num))
                    for num in outcomes if num in powers_of_two]
        return np.array(filtered)

    def batch_generator(self, sequence, batch_size):
        for i in range(0, len(sequence), batch_size):
            yield sequence[i:i + batch_size]

    def bayesian_update(self, probabilities: np.ndarray, observations: np.ndarray,
                        prior: np.ndarray, use_mean: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        num_outcomes = len(probabilities[0])
        current_prior = prior.copy()

        pattern_counts = np.bincount(observations, minlength=num_outcomes)

        log_probs = np.array([
            np.log(current_prior[p_index] + 1e-300) +
            np.sum(pattern_counts * np.log(probabilities[p_index] + 1e-300))
            for p_index in range(len(self.h_list))
        ])

        log_probs_shifted = log_probs - np.max(log_probs)
        posterior = np.exp(log_probs_shifted)
        posterior /= np.sum(posterior)

        if use_mean:
            estimate = np.sum(self.h_list * posterior)
        else:
            estimate = self.h_list[np.argmax(posterior)]

        return posterior, estimate

    def estimate_posterior(self, h_true: float, times_list: List[int],
                           use_mean: bool = False) -> Dict:
        prob_dist, num_qubits = self.get_probability_distribution()
        prob_transposed = np.transpose(prob_dist, [1, 0, 2])

        test_data_dict = {}
        for time_point in times_list:
            test_data = self.get_test_data(h_true, time_point)
            num_needed = self.config.num_seed * (self.config.batch_size // (len(times_list)))
            if num_needed > len(test_data):
                print('Wrong!!! num_seed * M is too large')
            test_data_dict[str(time_point)] = test_data[:num_needed]

        prior = np.ones(len(self.h_list))

        selected_index = [1, 3, 2]

        if times_list == [self.config.time_points[0]]:
            selected_data_for_inference_index = [selected_index[0]]
        elif times_list == [self.config.time_points[1]]:
            selected_data_for_inference_index = [selected_index[1]]
        elif times_list == [self.config.time_points[2]]:
            selected_data_for_inference_index = [selected_index[1]]
        else:
            selected_data_for_inference_index = selected_index

        for i, time_point in enumerate(times_list):
            time_index = self.config.time_points.index(time_point)
            start_idx = (selected_data_for_inference_index[i]) * (self.config.batch_size // (len(times_list)))
            end_idx = (selected_data_for_inference_index[i] + 1) * (self.config.batch_size // (len(times_list)))
            observations = test_data_dict[str(time_point)][start_idx:end_idx]

            posterior, estimate_value = self.bayesian_update(
                prob_transposed[time_index], observations, prior, use_mean
            )
            prior = posterior

        return {
            'posterior': posterior,
            'estimate_value': estimate_value,
        }

    def estimate_all_h(self, time_list: List[int], use_mean: bool = False) -> Tuple[np.ndarray, np.ndarray]:
        prob_dist, num_qubits = self.get_probability_distribution()
        prob_transposed = np.transpose(prob_dist, [1, 0, 2])

        all_estimates = []
        for h in self.h_list:
            h_estimate = []

            test_data_dict = {}
            for t in time_list:
                test_data = self.get_test_data(h, t)
                num_needed = self.config.num_seed * (self.config.batch_size // len(time_list))
                if num_needed > len(test_data):
                    print('Wrong!!! num_seed * M is too large')
                test_data_dict[str(t)] = test_data[:num_needed]

            for seed in range(self.config.num_seed):
                prior = np.ones(len(self.h_list))
                for i, t in enumerate(time_list):
                    time_index = self.config.time_points.index(t)

                    start_idx = seed * (self.config.batch_size // len(time_list))
                    end_idx = (seed + 1) * (self.config.batch_size // len(time_list))
                    observations = test_data_dict[str(t)][start_idx:end_idx]

                    posterior, estimate_value = self.bayesian_update(
                        prob_transposed[time_index], observations, prior, use_mean
                    )

                    prior = posterior

                    if i == len(time_list) - 1:
                        h_estimate.append(estimate_value)

            all_estimates.append(h_estimate)

        mean_estimates = np.mean(all_estimates, axis=1)
        std_estimates = np.std(all_estimates, axis=1)
        return mean_estimates, std_estimates

    def plot_bayesian(self,
                      use_mean: bool = False):
        time_list_dict = {
            0: [self.config.time_points[0]],
            1: [self.config.time_points[1]],
            2: [self.config.time_points[2]],
            3: self.config.time_points
        }

        results_overall = {}
        for idx in range(len(time_list_dict)):
            print(f'Processing time point: {time_list_dict[idx]}')
            ti = time_list_dict[idx]

            posterior_results = self.estimate_posterior(
                self.config.h_true, ti, use_mean
            )
            mle_bayes, std_bayes = self.estimate_all_h(ti, use_mean)
            results_overall[idx] = {
                'posterior_curve': posterior_results['posterior'],
                'single_estimate_value': posterior_results['estimate_value'],
                'mle_bayes': mle_bayes,
                'std_bayes': std_bayes,
            }

        return results_overall


def main():
    config2 = ExperimentConfig(
        excited_qubits=['q14', 'q18'],
        time_points=[80, 100, 140],
        h_range=(-0.0, -0.0301, -0.0005),
        h_true=-0.020,
        save_dir='Figure6',
        train_index=[0, 1, 2, 3, 4, 8, 9],
        test_index=[5, 6, 7],
        batch_size=75,
        num_seed=30,
    )

    estimator2 = BayesianEstimator(config2)

    results_2_excitations = estimator2.plot_bayesian(use_mean=False)
    h_list = np.round(np.arange(*config2.h_range), 5)

    os.makedirs('./visualization_data', exist_ok=True)
    np.savez('./visualization_data/estimation_double_excitations.npz', h_lst=h_list,
             mean=[results_2_excitations[0]['mle_bayes'], results_2_excitations[1]['mle_bayes'],
                   results_2_excitations[2]['mle_bayes'], results_2_excitations[3]['mle_bayes']],
             std=[results_2_excitations[0]['std_bayes'], results_2_excitations[1]['std_bayes'],
                  results_2_excitations[2]['std_bayes'], results_2_excitations[3]['std_bayes']])


if __name__ == '__main__':
    main()
