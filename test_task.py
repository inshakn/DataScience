"""
Protein Sequence Decoding Stub
------------------------------
This file provides a simple environment to experiment with sequence decoding strategies.
It contains:
1. A toy probability generator for amino acid distributions and ground-truth sequences.
2. An implementation of temperature sampling.

Your task:
- Implement an alternative decoding strategy in `custom_decoding`.
- Compare its performance against `temperature_sampling`.
"""
import sys

import numpy as np
import random
from logging import getLogger, StreamHandler, DEBUG, Formatter, INFO

ROOT = getLogger()
ROOT.setLevel(INFO)
LOGGER = getLogger(__name__)
sys_out_handler = StreamHandler(sys.stdout)
sys_out_handler.setFormatter(Formatter('[%(asctime)s]  %(name)s - %(levelname)s: %(message)s'))
LOGGER.addHandler(sys_out_handler)
LOGGER.setLevel(DEBUG)

# Define a small amino acid alphabet for simplicity
AMINO_ACIDS = list("ACDEFGHIKLMNPQRSTVWY")
# Approximates from LigandMPNN not ProteinMPNN, but doesn't really matter. Should just look somewhat realistic
AMINO_ACID_FREQ = np.array([0.08, 0.02, 0.06, 0.05, 0.06, 0.09, 0.02, 0.07, 0.03,  0.15, 0.02, 0.03, 0.03, 0.01, 0.03, 0.05, 0.04, 0.09, 0.02, 0.05])


def generate_sequence_and_probabilties(seq_length: int) -> tuple[np.ndarray, str]:
    """
    Generate a toy sequence of amino acid probability distributions of shape (seq_length, |AMINO_ACIDS|).
    Each position has a probability vector of length |AMINO_ACIDS| that sums to 1.

    Args:
        seq_length (int): Length of the synthetic protein sequence to generate.
        seed (int): Random seed for reproducibility.

    Returns:
        np.ndarray: Array of shape (seq_length, len(AMINO_ACIDS)) with probability distributions.
    """

    probs = np.random.dirichlet(AMINO_ACID_FREQ, size=seq_length)
    ground_truth_indices = np.argmax(probs, axis=1)
    ground_truth = "".join(AMINO_ACIDS[i] for i in ground_truth_indices)
    # Now we add a little bit of noise - the top probabilities up until difficulty level are reliable
    # not that efficient, but does the trick for a test task
    difficulty_level = np.random.randint(low=3, high=10)
    for i in range(seq_length):
        if np.random.randint(low=1, high=10) > 6:
            # 33% chance to have a distribution where unlikely probs are suddenly almost as likely as the top-prob
            ar = np.copy(probs[i])
            indices = np.argpartition(ar, -difficulty_level)
            min_of_top_prob = np.min(ar[indices[-difficulty_level:]])
            max_of_low_prob = np.max(ar[indices[:-difficulty_level]])
            ar[indices[:-difficulty_level]] += min_of_top_prob - max_of_low_prob
            ar /= np.sum(ar) # normalize to prob-distribution
            probs[i] = ar

    return probs, ground_truth


def temperature_sampling(probs: np.ndarray, temperature: float = 1.0) -> str:
    """
    Sample a single amino acid index from a probability distribution using temperature scaling.

    Args:
        prob_dist (np.ndarray): Probability distribution over amino acids (1D array).
        temperature (float): Temperature parameter (>0). Lower = greedier, higher = more random.

    Returns:
        str: Decoded sequence.
    """
    if temperature <= 0:
        raise ValueError(f'Temperature was {temperature} but must be > 0.')
    selected_indices = []
    for prob_dist in probs:
        scaled_logits = np.log(prob_dist + 1e-9) / temperature
        scaled_probs = np.exp(scaled_logits) / np.sum(np.exp(scaled_logits))
        selected_indices.append(np.random.choice(len(AMINO_ACIDS), p=scaled_probs))
    return "".join(AMINO_ACIDS[i] for i in selected_indices)

def custom_decoding(probs: np.ndarray, k: int = 5, seed: int | None = None) -> str:
    """
    Top-k sampling (k=5). Keep the k most probable AAs at each position, renormalize, sample.
    """
    if k <= 0:
        raise ValueError("k must be >= 1")
    rng = np.random.default_rng(seed)
    seq_indices = []
    V = probs.shape[1]
    kk = min(k, V)
    for p in probs:  # p: [vocab]
        topk_idx = np.argpartition(p, -kk)[-kk:]
        topk_p = p[topk_idx]
        topk_p = topk_p / topk_p.sum()
        choice = rng.choice(len(topk_idx), p=topk_p)
        seq_indices.append(topk_idx[choice])
    return "".join(AMINO_ACIDS[i] for i in seq_indices)
