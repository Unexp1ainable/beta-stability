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


    return load_raw, np


@app.cell
def _():
    return


@app.cell
def _():
    from data_utils import TopKDataModule

    return


@app.cell
def _():
    import lightning
    import pandas as pd



    return (pd,)


@app.cell
def _(load_raw, np, pd):
    from pathlib import Path
    from data_utils import PairwiseTopKDataset

    BATCH_SIZE = 16000
    NUM_WORKERS = 16
    local_k = 10

    dataset_names = [
        "beluga",
        "forestelephants",
        "giraffe",
        "GZCD",
        "lion",
        "plainszebra",
        "whaleshark",
    ]

    datasets_train = {}
    datasets_val = {}
    datasets_test = {}

    for dataset_name in dataset_names:
        embeddings, uuids, identities = load_raw(dataset_name)

        folder = Path("data/splits") / dataset_name

        train_df = pd.read_csv(folder / "train.csv")
        val_df = pd.read_csv(folder / "val.csv")
        test_df = pd.read_csv(folder / "test.csv")

        train_mask = np.isin(np.asarray(uuids), np.asarray(train_df.uuid))
        val_mask = np.isin(np.asarray(uuids), np.asarray(val_df.uuid))
        test_mask = np.isin(np.asarray(uuids), np.asarray(test_df.uuid))

        train_identities = identities[train_mask]
        is_train_identity_val = np.isin(identities[val_mask], train_identities)
        is_train_identity_test = np.isin(identities[test_mask], train_identities)

        topkdataset_train = PairwiseTopKDataset(embeddings[train_mask], identities[train_mask], train_mask.sum() - 1, dataset_name, np.ones_like(train_mask, dtype=bool), local_k)
        topkdataset_val = PairwiseTopKDataset(embeddings[val_mask], identities[val_mask], val_mask.sum() - 1, dataset_name, is_train_identity_val, local_k)
        topkdataset_test = PairwiseTopKDataset(embeddings[test_mask], identities[test_mask], test_mask.sum() - 1, dataset_name, is_train_identity_test, local_k)

        datasets_train[dataset_name] = topkdataset_train
        datasets_val[dataset_name] = topkdataset_val
        datasets_test[dataset_name] = topkdataset_test
    return (datasets_train,)


@app.cell
def _(datasets_train):
    for a in datasets_train:
        print(len(datasets_train[a]))
    return


@app.cell
def _():
    3906399865 / 318660 * 17930990
    return


@app.cell
def _():
    219813019881.11575/1e6
    return


@app.cell
def _():
    # from tqdm.auto import tqdm
    # import torch
    # for dn in datasets_train:
    #     graphs = []
    #     for graph in tqdm(datasets_train[dn]):
    #         graphs.append(graph)
    #     output_dir = Path("data/graphs")
    #     output_dir.mkdir(parents=True, exist_ok=True)
    #     torch.save(graphs, output_dir / f"{dn}_train.pt")
    return


if __name__ == "__main__":
    app.run()
