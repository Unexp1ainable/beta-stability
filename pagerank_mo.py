import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    from beta_stability.algorithm_preparation import prepare_common

    import beta_stability.config as config_module
    from argparse import Namespace
    import logging
    from beta_stability import init_logger
    from data_utils import load_raw
    import numpy as np
    import pandas as pd


    logger = logging.getLogger("beta_stability")
    init_logger()
    return load_raw, np, pd


@app.cell
def _():
    BATCH_SIZE = 16384//16
    NUM_WORKERS = 32
    k = 10
    cuda_device = 0

    datasets = [
        "beluga",
        "forestelephants",
        "giraffe",
        "GZCD",
        "lion",
        "plainszebra",
        "whaleshark",
    ]
    return


@app.cell
def _(pd):
    def ensure_key(data, key):
        if key not in data:
            data[key] = 0

    def get_df(tp, fp, tn, fn):
        data = []
        all_keys = set(tp.keys()).union(set(fp.keys())).union(set(tn.keys())).union(set(fn.keys()))
        for key in all_keys:
            ensure_key(tp, key)
            ensure_key(fp, key)
            ensure_key(tn, key)
            ensure_key(fn, key)
            t = int(tp[key] + fp[key] + tn[key] + fn[key])
            p = int(tp[key] + fp[key])
            r = int(tp[key] + fn[key])
            acc = float((tp[key] + tn[key]) / t if t > 0 else 0)
            precision = float(tp[key] / p if p > 0 else 0)
            recall = float(tp[key] / r if r > 0 else 0)
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
            data.append([key, t, int(tp[key]), int(fp[key]), int(tn[key]), int(fn[key]), acc, precision, recall, f1])
        df = pd.DataFrame(data, columns=["dataset", "total", "tp", "fp", "tn", "fn", "accuracy", "precision", "recall", "f1"])
        return df

    return


@app.cell
def _(load_raw, np):
    from collections import defaultdict
    from tqdm.auto import tqdm

    gmm_thresholds = {
        "beluga": 0.6662,
        "forestelephants": 0.6464,
        "giraffe": 0.7057,
        "GZCD": 0.8078,
        "lion": 0.7055,
        "plainszebra": 0.8573,
        "whaleshark": 0.6703,
    }

    # for dataset in  dl.dataset.datasets:
    dn = "beluga"
    embeddings, uuids, identities = load_raw(dn)
    cutoff = None
    identities = identities[:cutoff]
    stacked_embs = np.stack(list(embeddings)[:cutoff])
    vec_norm = stacked_embs
    norms = np.linalg.norm(vec_norm, axis=1, keepdims=True)
    vec_norm = vec_norm / norms
    simm = vec_norm @ vec_norm.T
    np.fill_diagonal(simm, -2)
    ranks = np.argsort(simm, axis=1, descending=True)
    ranks = ranks[:, :-1]

    simm = simm / 2 + 0.5
    np.fill_diagonal(simm, 0)

    n = len(identities)
    max_nbhs = 8
    closest_nbhs = ranks[:, :max_nbhs]
    # closest_nbhs = np.ones_like(ranks[:,:max_nbhs])

    P = np.zeros_like(simm)
    P[np.arange(n)[:, None], closest_nbhs] = simm[np.arange(n)[:, None], closest_nbhs]
    P = P.T
    return P, identities, ranks, simm


@app.cell
def _(P, np):
    def power_iteration(q, P, beta=0.9, epsilon=0.001, max_iterations=30):
        columnwise_sum = P.sum(axis=0)
        max_sum = columnwise_sum.max()
        P_adjusted = P / max_sum
        # this rescales similarities per-column, which is probably not what we want
        # P_adjusted = (P / columnwise_sum)
        columnwise_sum = P_adjusted.sum(axis=0)
        remainder = 1 - columnwise_sum
        mask = P_adjusted == 0.0

        columnwise_zeros = mask.sum(axis=0)
        zero_fill = remainder / columnwise_zeros
        P_adjusted = P_adjusted + (mask * zero_fill)
        rank_vector = np.zeros(P.shape[0]) / P.shape[0]
        rank_vector[q] = 1
        P_adjusted = beta * P_adjusted
        P_adjusted[q] += 1 - beta


        i = 0
        # power iteration
        while True:
            rank_vector_new = P_adjusted @ rank_vector
            diff = np.linalg.norm(rank_vector_new - rank_vector, ord=1)
            rank_vector = rank_vector_new
            if diff < epsilon:
                print(f"Converged after {i} iterations")
                break
            if i > max_iterations:
                print(f"Max iterations reached, diff={diff}")
                break

            i += 1
        return rank_vector

    q = 20
    rank_vector = power_iteration(q, P)
    return power_iteration, q, rank_vector


@app.cell
def _(identities, np, q, rank_vector, ranks, simm):
    print(f"Query identity: {identities[q]}")


    best_id = np.argmax(rank_vector)
    best_ids = np.argsort(rank_vector)[::-1][:20]
    nnbhs = ranks[q]
    print(f"Nearest neighbor: {identities[np.argmax(simm[q])]} with score {simm[q].max()}")
    print(f"Best match identity: {identities[best_id]} with score {rank_vector[best_id]}")
    print(f"Top 10 matches:")
    for j in range(len(best_ids)):
        print(f"Identity: {identities[best_ids[j]]:>7}, Score: {rank_vector[best_ids[j]]:.04f}, NN identity:{identities[nnbhs[j]]:>7}, Score: {simm[q][nnbhs[j]]:.04f}")
    return


@app.cell
def _(P, identities, np, power_iteration):
    predicted = []
    for iq in range(len(identities)):
        qid = identities[iq]
        rv = power_iteration(iq, P, beta=0.8)
        ranks_sorted = np.argsort(rv, descending=True)
        best = ranks_sorted[0] if ranks_sorted[0] != iq else ranks_sorted[1]
        b_id = identities[best]
        predicted.append(b_id)
    return (predicted,)


@app.cell
def _(identities, predicted):
    acc = (identities == predicted).sum() / identities.size
    acc
    return


@app.cell
def _(identities, ranks):
    (identities == identities[ranks[:,0]]).sum() / identities.size
    return


if __name__ == "__main__":
    app.run()
