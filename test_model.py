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
    return TopKDataModule, models


@app.cell
def _():
    BATCH_SIZE = 16384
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
    return BATCH_SIZE, NUM_WORKERS, cuda_device, datasets


@app.cell
def _(BATCH_SIZE, NUM_WORKERS, TopKDataModule, cuda_device, datasets):
    from collections import defaultdict
    from data_utils import PairwiseTopKDataset
    from tqdm.auto import tqdm
    import torch

    torch.cuda.set_device(cuda_device)


    local_k = 10
    datamodule = TopKDataModule(datasets, None, NUM_WORKERS, BATCH_SIZE, PairwiseTopKDataset, dataset_kwargs={"local_k": local_k})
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

    total = defaultdict(int)
    correct = defaultdict(int)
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

        correct[dn] = ((simm > gmm_thresholds[dn]) == ids_eq_mat_wd).sum()
        total[dn] = simm.numel()
        # print(f"baseline: total: {b_total * 2}, correct: {b_corr * 2}, acc: {b_corr / b_total}")

    def print_results(totals, corrects):
        for key in totals:
            t = totals[key]
            c = corrects[key]
            print(f"{key:15s} | total: {t:7} | \tcorrect: {c:7} | \tacc: {c/t:.05f}")


    return correct, defaultdict, dl, print_results, torch, total, tqdm


@app.cell
def _(cuda_device, dl: "torch.utils.data.DataLoader", models, torch, tqdm):
    model_path = "logs/true_pairwise/gine/version_1/checkpoints/val_loss-epoch=14-step=6300-top1_acc=0.000.ckpt"
    device = f"cuda:{cuda_device}"
    best_model = models.OneEdgeClassifierGINE.load_from_checkpoint(model_path, map_location=device)

    preds = []
    targets = []
    dataset_names = []

    for batch in tqdm(iter(dl)):
        batch = batch.to(device)
        edge_out = best_model(batch.x, batch.edge_index, batch.edge_attr, batch.target_edge_idx)
        pred = torch.sigmoid(edge_out)
        tei = batch.target_edge_idx
        target = batch.edge_y[tei]
        dnames = batch.dataset_name
        preds.append(pred.detach().cpu())
        targets.append(target.detach().cpu())
        dataset_names.append(dnames)
    return dataset_names, preds, targets


@app.cell
def _(dataset_names, defaultdict, preds, targets):
    from tqdm.auto import trange
    our_totals = defaultdict(int)
    our_corr = defaultdict(int)

    for i in trange(len(preds)):
        # print(len(preds[i]), len(targets[i]), len(dataset_names[i]))
        for j in range(len(preds[i])):
            dn_o = dataset_names[i][j//2]
            our_totals[dn_o] += 1
            our_corr[dn_o] += ((preds[i][j] > 0.5) == targets[i][j]).item()
    return our_corr, our_totals


@app.cell
def _(correct, our_corr, our_totals, print_results, total):
    print("beta_stability")
    print_results(total, correct)

    # our_corr2 = {key: val.item() for key, val in our_corr.items()}

    print("\nours")
    print_results(our_totals, our_corr)
    return


if __name__ == "__main__":
    app.run()
