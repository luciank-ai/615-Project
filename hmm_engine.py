"""hmm_engine.py - Core Mathematical Engine for Hidden Markov Models in NLP.

Provides numerically stable (log-space) implementations of:
- Viterbi Algorithm (Optimal joint decoding + backpointer trellis)
- Forward Algorithm (Likelihood evaluation + forward trellis)
- Backward Algorithm (Backward trellis + verification)
- Posterior Decoding (Marginal state distributions gamma_t(s))
- Baum-Welch / EM Step (Unsupervised parameter re-estimation)
- Supervised MLE Count Updating (Interactive feedback)
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np


def logsumexp(a: np.ndarray, axis: Optional[int] = None, keepdims: bool = False) -> Union[float, np.ndarray]:
    """Numerically stable log-sum-exp trick: log(sum(exp(a))).

    Correctly handles -inf values without causing NaN warnings.
    Compatible with NumPy 2.x.
    """
    a = np.asarray(a, dtype=np.float64)
    if axis is None:
        max_val = np.max(a)
        if np.isneginf(max_val):
            return -np.inf
        diff = a - max_val
        sum_exp = np.sum(np.exp(diff))
        if sum_exp <= 0.0:
            return -np.inf
        res = float(max_val + np.log(sum_exp))
        if keepdims:
            return np.full((1,) * a.ndim, res, dtype=np.float64)
        return res

    max_val = np.max(a, axis=axis, keepdims=True)
    mask = np.isneginf(max_val)

    safe_max = np.where(mask, 0.0, max_val)
    diff = a - safe_max
    diff = np.where(mask, -np.inf, diff)

    sum_exp = np.sum(np.exp(diff), axis=axis, keepdims=True)
    result = np.where(sum_exp <= 0.0, -np.inf, np.log(np.maximum(sum_exp, 1e-300)))
    out = np.where(mask, -np.inf, result + safe_max)

    if not keepdims:
        out = np.squeeze(out, axis=axis)
    return out


def normalize_log_vector(log_v: np.ndarray) -> np.ndarray:
    """Normalize a log-probability vector so exp(result) sums to 1.0."""
    total = logsumexp(log_v)
    if np.isneginf(total):
        # Uniform if all are -inf
        return np.full_like(log_v, -np.log(len(log_v)))
    return log_v - total


def normalize_log_matrix(log_m: np.ndarray) -> np.ndarray:
    """Row-normalize a 2D log-probability matrix."""
    totals = logsumexp(log_m, axis=1, keepdims=True)
    # Handle rows where total is -inf
    n_cols = log_m.shape[1]
    uniform_row = -np.log(n_cols)
    out = np.zeros_like(log_m)
    for i in range(log_m.shape[0]):
        if np.isneginf(totals[i, 0]):
            out[i, :] = uniform_row
        else:
            out[i, :] = log_m[i, :] - totals[i, 0]
    return out


def viterbi(
    emission_logprobs: np.ndarray,
    log_pi: np.ndarray,
    log_A: np.ndarray,
) -> Dict[str, Any]:
    """Viterbi decoding algorithm using log-space dynamic programming.

    Parameters
    ----------
    emission_logprobs : np.ndarray
        Array of shape (T, N) where emission_logprobs[t, s] = log P(o_t | state s).
    log_pi : np.ndarray
        Initial state log-probabilities of shape (N,).
    log_A : np.ndarray
        Transition log-probabilities of shape (N, N), where log_A[i, j] = log P(s_j | s_i).

    Returns
    -------
    dict:
        'path': List[int] of length T representing the most probable state sequence.
        'best_logprob': float, log P(O, Q* | lambda).
        'trellis': np.ndarray of shape (T, N) containing Viterbi lattice values V[t, s].
        'backpointers': np.ndarray of shape (T, N) containing integer state backpointers.
        'step_details': List[dict] detailing incoming transition scores for each step.
    """
    T, N = emission_logprobs.shape
    assert log_pi.shape[0] == N, f"log_pi shape {log_pi.shape} does not match N={N}"
    assert log_A.shape == (N, N), f"log_A shape {log_A.shape} does not match (N, N)={(N, N)}"

    V = np.full((T, N), -np.inf, dtype=np.float64)
    backpointers = np.zeros((T, N), dtype=int)
    step_details = []

    # t = 0: Initialization
    V[0, :] = log_pi + emission_logprobs[0, :]
    step_details.append({
        "t": 0,
        "incoming_candidates": None,  # initial step uses log_pi
        "emission": emission_logprobs[0, :].copy(),
        "v_values": V[0, :].copy(),
    })

    # t = 1 to T - 1: Dynamic programming recursion
    for t in range(1, T):
        # V[t-1, :] has shape (N,)
        # log_A has shape (N, N): rows are prev_state i, cols are curr_state j
        # candidates[i, j] = V[t-1, i] + log_A[i, j]
        candidates = V[t - 1, :][:, np.newaxis] + log_A  # shape (N, N)

        # For each curr_state j, max over prev_state i (axis=0)
        best_prev = np.argmax(candidates, axis=0)  # shape (N,)
        best_prev_val = np.max(candidates, axis=0)  # shape (N,)

        V[t, :] = best_prev_val + emission_logprobs[t, :]
        backpointers[t, :] = best_prev

        step_details.append({
            "t": t,
            "candidates": candidates.copy(),  # (prev_state, curr_state)
            "best_prev": best_prev.copy(),
            "emission": emission_logprobs[t, :].copy(),
            "v_values": V[t, :].copy(),
        })

    # Termination: Find best final state
    best_final_state = int(np.argmax(V[T - 1, :]))
    best_logprob = float(V[T - 1, best_final_state])

    # Backtracking
    path = [0] * T
    path[T - 1] = best_final_state
    for t in range(T - 2, -1, -1):
        path[t] = int(backpointers[t + 1, path[t + 1]])

    return {
        "path": path,
        "best_logprob": best_logprob,
        "trellis": V,
        "backpointers": backpointers,
        "step_details": step_details,
    }


def forward(
    emission_logprobs: np.ndarray,
    log_pi: np.ndarray,
    log_A: np.ndarray,
) -> Dict[str, Any]:
    """Forward algorithm in log-space computing log alpha_t(i) and total likelihood.

    Parameters
    ----------
    emission_logprobs : np.ndarray
        Array of shape (T, N) where emission_logprobs[t, s] = log P(o_t | state s).
    log_pi : np.ndarray
        Initial state log-probabilities of shape (N,).
    log_A : np.ndarray
        Transition log-probabilities of shape (N, N).

    Returns
    -------
    dict:
        'log_alpha': np.ndarray of shape (T, N).
        'total_log_likelihood': float, log P(O | lambda).
    """
    T, N = emission_logprobs.shape
    log_alpha = np.full((T, N), -np.inf, dtype=np.float64)

    # t = 0
    log_alpha[0, :] = log_pi + emission_logprobs[0, :]

    # t = 1 to T - 1
    for t in range(1, T):
        # prev_terms[i, j] = log_alpha[t-1, i] + log_A[i, j]
        prev_terms = log_alpha[t - 1, :][:, np.newaxis] + log_A
        # Sum over prev_state i (axis=0)
        sum_prev = logsumexp(prev_terms, axis=0)  # shape (N,)
        log_alpha[t, :] = sum_prev + emission_logprobs[t, :]

    total_log_likelihood = float(logsumexp(log_alpha[T - 1, :]))

    return {
        "log_alpha": log_alpha,
        "total_log_likelihood": total_log_likelihood,
    }


def backward(
    emission_logprobs: np.ndarray,
    log_pi: np.ndarray,
    log_A: np.ndarray,
) -> Dict[str, Any]:
    """Backward algorithm in log-space computing log beta_t(i).

    Parameters
    ----------
    emission_logprobs : np.ndarray
        Array of shape (T, N) where emission_logprobs[t, s] = log P(o_t | state s).
    log_pi : np.ndarray
        Initial state log-probabilities of shape (N,).
    log_A : np.ndarray
        Transition log-probabilities of shape (N, N).

    Returns
    -------
    dict:
        'log_beta': np.ndarray of shape (T, N).
        'total_log_likelihood': float, log P(O | lambda) evaluated at t=0.
    """
    T, N = emission_logprobs.shape
    log_beta = np.full((T, N), -np.inf, dtype=np.float64)

    # t = T - 1: beta_T(i) = 1.0 => log_beta = 0.0
    log_beta[T - 1, :] = 0.0

    # t = T - 2 down to 0
    for t in range(T - 2, -1, -1):
        # next_terms[i, j] = log_A[i, j] + emission_logprobs[t+1, j] + log_beta[t+1, j]
        next_state_contrib = emission_logprobs[t + 1, :] + log_beta[t + 1, :]  # shape (N,)
        combined = log_A + next_state_contrib[np.newaxis, :]  # shape (N, N)
        # Sum over next_state j (axis=1)
        log_beta[t, :] = logsumexp(combined, axis=1)

    # Verification: total log likelihood at t=0
    init_terms = log_pi + emission_logprobs[0, :] + log_beta[0, :]
    total_log_likelihood = float(logsumexp(init_terms))

    return {
        "log_beta": log_beta,
        "total_log_likelihood": total_log_likelihood,
    }


def compute_posteriors(
    log_alpha: np.ndarray,
    log_beta: np.ndarray,
    total_log_likelihood: float,
) -> Dict[str, Any]:
    """Computes posterior marginal distributions gamma_t(i) = P(q_t = s_i | O, lambda).

    Returns
    -------
    dict:
        'gamma': np.ndarray of shape (T, N) where row t sums to 1.0.
        'log_gamma': np.ndarray of shape (T, N).
        'marginal_path': List[int] representing state with highest posterior at each t.
        'confidence': np.ndarray of shape (T,) giving the maximum posterior probability per token.
    """
    T, N = log_alpha.shape
    # log gamma = log alpha + log beta - total_log_likelihood
    log_gamma = log_alpha + log_beta - total_log_likelihood

    # Exponentiate and normalize per row for exact probability simplex guarantees
    gamma = np.zeros((T, N), dtype=np.float64)
    for t in range(T):
        row = log_gamma[t, :]
        row_norm = normalize_log_vector(row)
        gamma[t, :] = np.exp(row_norm)
        # Force strict sum = 1.0
        s = np.sum(gamma[t, :])
        if s > 0:
            gamma[t, :] /= s

    marginal_path = [int(x) for x in np.argmax(gamma, axis=1)]
    confidence = np.max(gamma, axis=1)

    return {
        "gamma": gamma,
        "log_gamma": log_gamma,
        "marginal_path": marginal_path,
        "confidence": confidence,
    }


def baum_welch_step(
    sequences_emissions: List[np.ndarray],
    sequences_obs_ids: List[List[Optional[int]]],
    log_pi: np.ndarray,
    log_A: np.ndarray,
    log_B: np.ndarray,
    vocab_size: int,
    pseudocount: float = 1e-4,
    prior_weight: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Executes a single Baum-Welch (Expectation-Maximization) iteration.

    Parameters
    ----------
    sequences_emissions : List[np.ndarray]
        List of emission log-prob matrices, each of shape (T_k, N).
    sequences_obs_ids : List[List[Optional[int]]]
        List of word token IDs for each sequence (None for unknown words).
    log_pi : np.ndarray
        Current initial log-probabilities (N,).
    log_A : np.ndarray
        Current transition log-probabilities (N, N).
    log_B : np.ndarray
        Current emission log-probabilities (N, M).
    vocab_size : int
        Size of vocabulary M.
    pseudocount : float
        Additive smoothing constant to prevent zero probabilities.
    prior_weight : float
        Optional Dirichlet/MAP prior weight preserving pretrained parameters
        when adapting on small user-provided text batches.

    Returns
    -------
    tuple:
        (updated_log_pi, updated_log_A, updated_log_B, total_dataset_log_likelihood)
    """
    N = len(log_pi)
    M = vocab_size

    # Accumulated expected counts initialized with pseudocount (+ optional MAP prior)
    if prior_weight > 0.0:
        expected_pi_counts = prior_weight * np.exp(log_pi) + pseudocount
        expected_A_counts = prior_weight * np.exp(log_A) + pseudocount
        expected_B_counts = prior_weight * np.exp(log_B) + (pseudocount / max(M, 1))
    else:
        expected_pi_counts = np.full(N, pseudocount, dtype=np.float64)
        expected_A_counts = np.full((N, N), pseudocount, dtype=np.float64)
        expected_B_counts = np.full((N, M), pseudocount, dtype=np.float64)

    total_dataset_log_lik = 0.0

    for emission_logprobs, obs_ids in zip(sequences_emissions, sequences_obs_ids):
        T = emission_logprobs.shape[0]
        if T == 0:
            continue

        fwd = forward(emission_logprobs, log_pi, log_A)
        bwd = backward(emission_logprobs, log_pi, log_A)
        log_lik = fwd["total_log_likelihood"]
        total_dataset_log_lik += log_lik

        log_alpha = fwd["log_alpha"]
        log_beta = bwd["log_beta"]

        # Posterior state occupancy gamma
        post = compute_posteriors(log_alpha, log_beta, log_lik)
        gamma = post["gamma"]

        # Accumulate pi counts from t = 0
        expected_pi_counts += gamma[0, :]

        # Accumulate B counts
        for t in range(T):
            w_id = obs_ids[t]
            if w_id is not None and 0 <= w_id < M:
                expected_B_counts[:, w_id] += gamma[t, :]

        # Transition occupancy xi_t(i, j) for t = 0 to T - 2
        for t in range(T - 1):
            # log xi_t(i, j) = log_alpha[t, i] + log_A[i, j] + emission[t+1, j] + log_beta[t+1, j] - log_lik
            log_xi_t = (
                log_alpha[t, :][:, np.newaxis]
                + log_A
                + emission_logprobs[t + 1, :][np.newaxis, :]
                + log_beta[t + 1, :][np.newaxis, :]
                - log_lik
            )
            xi_t = np.exp(np.clip(log_xi_t, -700, 0))
            expected_A_counts += xi_t

    # M-Step: Normalize expected counts to form new probability matrices
    new_pi = expected_pi_counts / np.sum(expected_pi_counts)
    new_log_pi = np.log(np.maximum(new_pi, 1e-300))

    new_A = expected_A_counts / np.sum(expected_A_counts, axis=1, keepdims=True)
    new_log_A = np.log(np.maximum(new_A, 1e-300))

    new_B = expected_B_counts / np.sum(expected_B_counts, axis=1, keepdims=True)
    new_log_B = np.log(np.maximum(new_B, 1e-300))

    return new_log_pi, new_log_A, new_log_B, total_dataset_log_lik


def supervised_update(
    token_strings: List[str],
    corrected_state_indices: List[int],
    vocab: Dict[str, int],
    log_pi: np.ndarray,
    log_A: np.ndarray,
    log_B: np.ndarray,
    weight: float = 5.0,
    pseudocount: float = 1e-4,
    case_sensitive: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, int]]:
    """Updates model parameters via supervised counts from user feedback.

    Parameters
    ----------
    token_strings : List[str]
        Tokens in the corrected sentence.
    corrected_state_indices : List[int]
        Target state indices for each token.
    vocab : Dict[str, int]
        Current word-to-index mapping.
    log_pi, log_A, log_B : np.ndarray
        Current log-probability parameters.
    weight : float
        Pseudocount weight applied to the user-corrected sequence.
    pseudocount : float
        Baseline smoothing constant.
    case_sensitive : bool
        Whether vocabulary keys preserve casing (True for NER, False for POS).

    Returns
    -------
    tuple:
        (new_log_pi, new_log_A, new_log_B, updated_vocab)
    """
    N = len(log_pi)
    T = len(token_strings)
    updated_vocab = dict(vocab)

    # Convert log-probabilities back to approximate empirical frequency counts
    N_eff = 1000.0
    pi_counts = np.exp(log_pi) * N_eff
    A_counts = np.exp(log_A) * N_eff

    # Expand B matrix if new vocabulary words were introduced
    for word in token_strings:
        w_key = word if case_sensitive else word.lower()
        if w_key not in updated_vocab:
            updated_vocab[w_key] = len(updated_vocab)

    M = len(updated_vocab)
    B_counts = np.full((N, M), pseudocount / max(M, 1), dtype=np.float64)
    old_M = log_B.shape[1]
    B_counts[:, :old_M] += np.exp(log_B) * N_eff

    # Incorporate user corrections
    if T > 0:
        s0 = corrected_state_indices[0]
        pi_counts[s0] += weight

        for t in range(T):
            st = corrected_state_indices[t]
            w_key = token_strings[t] if case_sensitive else token_strings[t].lower()
            w_idx = updated_vocab[w_key]
            B_counts[st, w_idx] += weight

            if t < T - 1:
                st_next = corrected_state_indices[t + 1]
                A_counts[st, st_next] += weight

    # Re-normalize
    new_pi = pi_counts / np.sum(pi_counts)
    new_log_pi = np.log(np.maximum(new_pi, 1e-300))

    new_A = A_counts / np.sum(A_counts, axis=1, keepdims=True)
    new_log_A = np.log(np.maximum(new_A, 1e-300))

    new_B = B_counts / np.sum(B_counts, axis=1, keepdims=True)
    new_log_B = np.log(np.maximum(new_B, 1e-300))

    return new_log_pi, new_log_A, new_log_B, updated_vocab

