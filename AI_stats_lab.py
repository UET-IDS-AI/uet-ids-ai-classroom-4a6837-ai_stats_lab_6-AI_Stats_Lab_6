import math
import numpy as np


# -------------------------------------------------
# Bernoulli Log-Likelihood
# -------------------------------------------------

def bernoulli_log_likelihood(data, theta):

    data = np.array(data)

    if len(data) == 0:
        raise ValueError

    if not (0 < theta < 1):
        raise ValueError

    if not np.all((data == 0) | (data == 1)):
        raise ValueError

    log_likelihood = 0

    for x in data:
        log_likelihood += x * math.log(theta) + (1 - x) * math.log(1 - theta)

    return log_likelihood


# -------------------------------------------------
# Bernoulli MLE Analysis
# -------------------------------------------------

def bernoulli_mle_with_comparison(data, candidate_thetas=None):

    data = np.array(data)

    if len(data) == 0:
        raise ValueError

    if not np.all((data == 0) | (data == 1)):
        raise ValueError

    if candidate_thetas is None:
        candidate_thetas = [0.2, 0.5, 0.8]

    num_successes = int(np.sum(data))
    num_failures = len(data) - num_successes

    mle = num_successes / len(data)

    log_likelihoods = {}

    for theta in candidate_thetas:
        ll = bernoulli_log_likelihood(data, theta)
        log_likelihoods[theta] = ll

    best_candidate = None
    best_value = -float("inf")

    for theta in candidate_thetas:
        if log_likelihoods[theta] > best_value:
            best_value = log_likelihoods[theta]
            best_candidate = theta

    return {
        "mle": mle,
        "num_successes": num_successes,
        "num_failures": num_failures,
        "log_likelihoods": log_likelihoods,
        "best_candidate": best_candidate
    }


# -------------------------------------------------
# Poisson Log-Likelihood
# -------------------------------------------------

def poisson_log_likelihood(data, lam):

    data = np.array(data)

    if len(data) == 0:
        raise ValueError

    if lam <= 0:
        raise ValueError

    if not np.all(data >= 0):
        raise ValueError

    if not np.all(data == data.astype(int)):
        raise ValueError

    log_likelihood = 0

    for x in data:
        log_likelihood += x * math.log(lam) - lam - math.lgamma(x + 1)

    return log_likelihood


# -------------------------------------------------
# Poisson MLE Analysis
# -------------------------------------------------

def poisson_mle_analysis(data, candidate_lambdas=None):

    data = np.array(data)

    if len(data) == 0:
        raise ValueError

    if not np.all(data >= 0):
        raise ValueError

    if not np.all(data == data.astype(int)):
        raise ValueError

    if candidate_lambdas is None:
        candidate_lambdas = [1.0, 3.0, 5.0]

    n = len(data)
    total_count = int(np.sum(data))
    sample_mean = total_count / n

    mle = sample_mean

    log_likelihoods = {}

    for lam in candidate_lambdas:
        ll = poisson_log_likelihood(data, lam)
        log_likelihoods[lam] = ll

    best_candidate = None
    best_value = -float("inf")

    for lam in candidate_lambdas:
        if log_likelihoods[lam] > best_value:
            best_value = log_likelihoods[lam]
            best_candidate = lam

    return {
        "mle": mle,
        "sample_mean": sample_mean,
        "total_count": total_count,
        "n": n,
        "log_likelihoods": log_likelihoods,
        "best_candidate": best_candidate
    }
