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
    import models
    from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint, StochasticWeightAveraging
    from lightning.pytorch.loggers.tensorboard import TensorBoardLogger
    import lightning
    import pandas as pd
    from data_utils import TopKDataModule


    logger = logging.getLogger("beta_stability")
    init_logger()
    return TopKDataModule, models, pd


@app.cell
def _():
    BATCH_SIZE = 16384//4
    NUM_WORKERS = 32
    k = 10
    cuda_device = 1

    datasets = [
        "beluga",
        "forestelephants",
        "giraffe",
        "GZCD",
        "lion",
        "plainszebra",
        "whaleshark",
    ]
    return BATCH_SIZE, NUM_WORKERS, cuda_device, datasets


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

    return (get_df,)


@app.cell
def _(BATCH_SIZE, NUM_WORKERS, TopKDataModule, cuda_device, datasets):
    from graph_creation import create_graph_2node_2hop_fc, create_graph_2node_2hop_recip
    from collections import defaultdict
    from data_utils import PairwiseTopKDataset
    from tqdm.auto import tqdm
    import torch

    torch.cuda.set_device(cuda_device)


    local_k = 10
    datamodule = TopKDataModule(datasets, None, NUM_WORKERS, BATCH_SIZE, PairwiseTopKDataset, dataset_kwargs={"local_k": local_k, "constr_func": create_graph_2node_2hop_fc})
    dl : torch.utils.data.DataLoader = datamodule.test_dataloader()

    gmm_thresholds = {
        "beluga":  0.6662,
        "forestelephants": 0.6464,
        "giraffe": 0.7057,
        "GZCD": 0.8078,
        "lion": 0.7055,
        "plainszebra": 0.8573,
        "whaleshark": 0.6703,
    }

    tp_b = defaultdict(int)
    fp_b = defaultdict(int)
    tn_b = defaultdict(int)
    fn_b = defaultdict(int)

    # for batch in tqdm(dl0):
    #     for i in range(batch.num_graphs):
    #         graph = batch.get_example(i)
    #         dn = graph.dataset_name
    #         target_edges = graph.target_edge_idx
    #         total[dn] += target_edges.numel()
    #         correct[dn] += ((graph.edge_attr[target_edges][:,0] > gmm_thresholds[dn]) == graph.edge_y[target_edges].T).sum()
    #         # print(graph.edge_attr.min(), graph.edge_attr.max())
    for dataset in  dl.dataset.datasets:
        simm_full = dataset.simm
        ids = dataset.identities
        dn = dataset.dataset_name
        n = len(ids)

        mask = ~torch.eye(n, dtype=torch.bool, device=simm_full.device)
        simm = simm_full[mask].view(n, n - 1)
        ids_eq_mat = torch.as_tensor(ids[:, None] == ids[None, :], device=simm_full.device)
        ids_eq_mat_wd = ids_eq_mat[mask].view(n, n - 1)

        tp_b[dn] = ((simm > gmm_thresholds[dn]) & ids_eq_mat_wd).sum()
        fp_b[dn] = ((simm > gmm_thresholds[dn]) & ~ids_eq_mat_wd).sum()
        tn_b[dn] = ((simm <= gmm_thresholds[dn]) & ~ids_eq_mat_wd).sum()
        fn_b[dn] = ((simm <= gmm_thresholds[dn]) & ids_eq_mat_wd).sum()

    # def print_results(totals, corrects):
    #     for key in totals:
    #         t = totals[key]
    #         c = corrects[key]
    #         print(f"{key:15s} | total: {t:7} | \tcorrect: {c:7} | \tacc: {c/t:.05f}")
    return defaultdict, dl, fn_b, fp_b, tn_b, torch, tp_b, tqdm


@app.cell
def _(cuda_device, dl: "torch.utils.data.DataLoader", models, torch, tqdm):
    model_path = "logs/true_pairwise/bar_whaleshark/version_1/checkpoints/val_f1-epoch=9-step=1520-val_f1=0.900.ckpt"
    device = f"cuda:{cuda_device}"
    best_model = models.OneEdgeClassifierGINE.load_from_checkpoint(model_path, map_location=device).eval()

    preds = []
    targets = []
    dataset_names = []

    with torch.inference_mode():
        for batch in tqdm(iter(dl)):
            batch = batch.to(device)
            edge_out = best_model(batch.x, batch.edge_index, batch.edge_attr, batch.target_edge_idx)
            tei = batch.target_edge_idx
            pred = torch.sigmoid(edge_out)
            target = batch.edge_y[tei]
            dnames = batch.dataset_name
            preds.append(pred.detach().cpu())
            targets.append(target.detach().cpu())
            dataset_names.append(dnames)
    return dataset_names, preds, targets


@app.cell
def _(dataset_names, defaultdict, preds, targets):
    from tqdm.auto import trange

    tp_o = defaultdict(int)
    fp_o = defaultdict(int)
    tn_o = defaultdict(int)
    fn_o = defaultdict(int)

    for i in trange(len(preds)):
        # print(len(preds[i]), len(targets[i]), len(dataset_names[i]))
        for j in range(len(preds[i])):
            dn_o = dataset_names[i][j//2]
            # our_totals[dn_o] += 1
            # our_corr[dn_o] += ((preds[i][j] > 0.5) == targets[i][j]).item()
            if targets[i][j] == 1:
                if preds[i][j] > 0.5:
                    tp_o[dn_o] += 1
                else:
                    fn_o[dn_o] += 1
            else:
                if preds[i][j] > 0.5:
                    fp_o[dn_o] += 1
                else:
                    tn_o[dn_o] += 1
    return fn_o, fp_o, tn_o, tp_o


@app.cell
def _(fn_b, fn_o, fp_b, fp_o, get_df, tn_b, tn_o, tp_b, tp_o):
    df_b = get_df(tp_b, fp_b, tn_b, fn_b)

    def hc(counts):
        res = {key: val//2 for key, val in counts.items()}
        return res

    df_o = get_df(hc(tp_o), hc(fp_o), hc(tn_o), hc(fn_o))

    diff = df_o.set_index("dataset").subtract(df_b.set_index("dataset"))
    diff
    return (diff,)


@app.cell
def _(diff):
    diff.drop(columns=["total", "tp", "fp", "tn", "fn"])
    diff.loc[:, ["accuracy", "precision", "recall", "f1"]].style.format("{:.4f}")
    return


if __name__ == "__main__":
    app.run()
