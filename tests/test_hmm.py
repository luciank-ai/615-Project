"""test_hmm.py - Mathematical Verification Suite for HMM Algorithms.

Tests:
1. Likelihood consistency: Forward total log-likelihood equals Backward total log-likelihood.
2. Posterior normalization: gamma_t(s) sums to 1.0 at every time step t.
3. Viterbi optimality: The chosen Viterbi path has log-prob >= any other candidate path.
4. Numerical stability: No NaN/underflow on long observation sequences (T >= 500).
5. Baum-Welch monotonicity: Total sequence log-likelihood is monotonically non-decreasing.
6. Deterministic baseline: Known textbook 2-state HMM test case.
"""

import os
import sys
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import math
import numpy as np
import pytest

from hmm_engine import (
    logsumexp,
    viterbi,
    forward,
    backward,
    compute_posteriors,
    baum_welch_step,
)


@pytest.fixture
def textbook_coin_hmm():
    """Textbook 2-state Coin HMM (0: Fair, 1: Biased).

    Observations: 0: Heads, 1: Tails.
    """
    pi = np.array([0.6, 0.4])
    A = np.array([
        [0.7, 0.3],
        [0.4, 0.6],
    ])
    B = np.array([
        [0.5, 0.5],  # Fair: P(H)=0.5, P(T)=0.5
        [0.8, 0.2],  # Biased: P(H)=0.8, P(T)=0.2
    ])
    log_pi = np.log(pi)
    log_A = np.log(A)
    log_B = np.log(B)
    return {
        "states": ["Fair", "Biased"],
        "log_pi": log_pi,
        "log_A": log_A,
        "log_B": log_B,
    }


def test_forward_backward_likelihood_agreement(textbook_coin_hmm):
    """Verify that Forward total log-likelihood equals Backward total log-likelihood."""
    model = textbook_coin_hmm
    # Observations: H, H, T, H, T, H
    obs = [0, 0, 1, 0, 1, 0]
    T = len(obs)
    emission_logprobs = np.zeros((T, 2))
    for t in range(T):
        emission_logprobs[t, :] = model["log_B"][:, obs[t]]

    fwd = forward(emission_logprobs, model["log_pi"], model["log_A"])
    bwd = backward(emission_logprobs, model["log_pi"], model["log_A"])

    assert math.isclose(
        fwd["total_log_likelihood"],
        bwd["total_log_likelihood"],
        rel_tol=1e-7,
        abs_tol=1e-7,
    ), f"Forward ({fwd['total_log_likelihood']}) and Backward ({bwd['total_log_likelihood']}) differ!"


def test_posterior_marginal_normalization(textbook_coin_hmm):
    """Verify that posterior gamma_t(s) forms a valid probability distribution."""
    model = textbook_coin_hmm
    obs = [0, 1, 1, 0, 0, 1, 0]
    T = len(obs)
    emission_logprobs = np.zeros((T, 2))
    for t in range(T):
        emission_logprobs[t, :] = model["log_B"][:, obs[t]]

    fwd = forward(emission_logprobs, model["log_pi"], model["log_A"])
    bwd = backward(emission_logprobs, model["log_pi"], model["log_A"])
    post = compute_posteriors(fwd["log_alpha"], bwd["log_beta"], fwd["total_log_likelihood"])

    gamma = post["gamma"]
    assert gamma.shape == (T, 2)
    # Check each row sums to 1.0
    row_sums = np.sum(gamma, axis=1)
    np.testing.assert_allclose(row_sums, np.ones(T), rtol=1e-6)
    # Check probabilities are bounded in [0, 1]
    assert np.all(gamma >= 0.0)
    assert np.all(gamma <= 1.0 + 1e-6)


def test_viterbi_optimality(textbook_coin_hmm):
    """Verify that the Viterbi path yields equal or higher joint prob than all other paths."""
    model = textbook_coin_hmm
    obs = [0, 1, 0, 0]
    T = len(obs)
    emission_logprobs = np.zeros((T, 2))
    for t in range(T):
        emission_logprobs[t, :] = model["log_B"][:, obs[t]]

    vit = viterbi(emission_logprobs, model["log_pi"], model["log_A"])
    best_path = vit["path"]
    best_logprob = vit["best_logprob"]

    # Brute-force check all 2^4 = 16 paths
    def path_joint_prob(path):
        lp = model["log_pi"][path[0]] + emission_logprobs[0, path[0]]
        for t in range(1, T):
            lp += model["log_A"][path[t - 1], path[t]] + emission_logprobs[t, path[t]]
        return lp

    import itertools
    for p in itertools.product([0, 1], repeat=T):
        prob_p = path_joint_prob(p)
        assert prob_p <= best_logprob + 1e-9, f"Found path {p} with logprob {prob_p} > {best_logprob}"

    # Verify best path matches calculated joint prob
    assert math.isclose(path_joint_prob(best_path), best_logprob, rel_tol=1e-7)


def test_numerical_stability_long_sequence(textbook_coin_hmm):
    """Verify that sequence of length T=1000 runs without overflow, underflow, or NaNs."""
    model = textbook_coin_hmm
    np.random.seed(42)
    obs = np.random.choice([0, 1], size=1000)
    T = len(obs)
    emission_logprobs = np.zeros((T, 2))
    for t in range(T):
        emission_logprobs[t, :] = model["log_B"][:, obs[t]]

    vit = viterbi(emission_logprobs, model["log_pi"], model["log_A"])
    fwd = forward(emission_logprobs, model["log_pi"], model["log_A"])
    bwd = backward(emission_logprobs, model["log_pi"], model["log_A"])
    post = compute_posteriors(fwd["log_alpha"], bwd["log_beta"], fwd["total_log_likelihood"])

    assert not np.isnan(vit["best_logprob"])
    assert not np.isnan(fwd["total_log_likelihood"])
    assert not np.isnan(bwd["total_log_likelihood"])
    assert not np.any(np.isnan(post["gamma"]))
    assert math.isclose(fwd["total_log_likelihood"], bwd["total_log_likelihood"], rel_tol=1e-6)


def test_baum_welch_monotonicity(textbook_coin_hmm):
    """Verify that Baum-Welch EM does not decrease total likelihood on training observations."""
    model = textbook_coin_hmm
    obs_seqs = [
        [0, 0, 0, 1, 0, 0, 1, 1],
        [1, 1, 0, 1, 1, 0, 0, 0],
    ]
    emissions_list = []
    for seq in obs_seqs:
        mat = np.zeros((len(seq), 2))
        for t, sym in enumerate(seq):
            mat[t, :] = model["log_B"][:, sym]
        emissions_list.append(mat)

    curr_pi = model["log_pi"].copy()
    curr_A = model["log_A"].copy()
    curr_B = model["log_B"].copy()

    prev_lik = -np.inf
    for step in range(5):
        curr_pi, curr_A, curr_B, lik = baum_welch_step(
            emissions_list,
            obs_seqs,
            curr_pi,
            curr_A,
            curr_B,
            vocab_size=2,
            pseudocount=1e-5,
        )
        if step > 0:
            assert lik >= prev_lik - 1e-4, f"Likelihood decreased at step {step}: {lik} < {prev_lik}"
        prev_lik = lik
