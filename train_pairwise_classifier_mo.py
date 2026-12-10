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


    logger = logging.getLogger("beta_stability")
    init_logger()


    # embeddings = {}
    # identities = {}
    # uuids = {}
    # for dataset_name in datasets:
    #     es, us, ids = load_raw(dataset_name)
    #     embeddings[dataset_name] = es
    #     identities[dataset_name] = ids
    #     uuids[dataset_name] = us
    return ModelCheckpoint, TensorBoardLogger, models


@app.cell
def _():
    return


@app.cell
def _():
    from data_utils import TopKDataModule

    return (TopKDataModule,)


@app.cell
def _():
    import lightning
    import pandas as pd



    return (lightning,)


@app.cell
def _():
    BATCH_SIZE = 16384//4
    NUM_WORKERS = 32
    # BATCH_SIZE = 1024*4
    # NUM_WORKERS = 0
    local_k = 8

    datasets = [
        "beluga",
        "forestelephants",
        "giraffe",
        "GZCD",
        "lion",
        "plainszebra",
        #"whaleshark",
    ]
    return BATCH_SIZE, NUM_WORKERS, datasets, local_k


@app.cell
def _():
    # dts = [
    #     "beluga",
    #     "forestelephants",
    #     "giraffe",
    #     "GZCD",
    #     "lion",
    #     "plainszebra",
    #     "whaleshark",
    # ]
    # dm = TopKDataModule(dts, None, NUM_WORKERS, BATCH_SIZE, PairwiseTopKDataset, dataset_kwargs={"local_k": 10})
    # next(iter(dm.train_dataloader()))
    return


@app.cell
def _():
    # from tqdm.auto import tqdm
    # pos, neg, total = 0, 0, 0
    # for batch in tqdm(dm.train_dataloader()):
    #     total += batch.edge_y[batch.target_edge_idx].numel()
    #     pos += batch.edge_y[batch.target_edge_idx].sum().int().item()
    #     neg += total - pos

    # print(total, pos, neg,  neg / pos)
    return


@app.cell
def _(
    BATCH_SIZE,
    ModelCheckpoint,
    NUM_WORKERS,
    TensorBoardLogger,
    TopKDataModule,
    datasets,
    lightning,
    local_k,
    models,
):
    from graph_creation import create_graph_2node_2hop_fc, create_graph_2node_2hop_recip
    from data_utils import PairwiseTopKDataset
    import torch

    cuda_device = 0
    torch.cuda.set_device(cuda_device)

    note = f"accumulate 8 batches, gat_one_fc, limited 0.2"
    model_name = "bar_whaleshark"

    datamodule = TopKDataModule(datasets, None, NUM_WORKERS, BATCH_SIZE, PairwiseTopKDataset, dataset_kwargs={"local_k": local_k, "constr_func": create_graph_2node_2hop_fc})


    test_batch = next(iter(datamodule.val_dataloader()))

    # import sys
    # sys.exit()

    model = models.OneEdgeClassifier(
        in_channels=test_batch.x.shape[1],
        hidden_channels=16,
        out_channels=1,
        num_layers=2,
        batch_size=BATCH_SIZE,
        lr=0.001,
        edge_dim=test_batch.edge_attr.shape[1],
        edge_hidden_channels=16,
        note=note,
        k=local_k,
        heads=1,
        pos_weight=3
    )

    # model = models.OneEdgeClassifierGINE(
    #     in_channels=test_batch.x.shape[1],
    #     hidden_channels=16,
    #     out_channels=1,
    #     num_layers=2,
    #     batch_size=BATCH_SIZE,
    #     lr=0.001,
    #     edge_dim=test_batch.edge_attr.shape[1],
    #     edge_hidden_channels=16,
    #     note=note,
    #     k=local_k,
    #     pos_weight=3
    # )

    model(test_batch.x, test_batch.edge_index, test_batch.edge_attr, test_batch.target_edge_idx)

    val_loss_callback = ModelCheckpoint(
        save_top_k=2,
        filename="val_loss-{epoch}-{step}-{top1_acc:.3f}",
        monitor="val_loss",
        mode="min",
        save_last=False,
    )

    val_edge_acc_callback = ModelCheckpoint(
        save_top_k=2,
        filename="val_edge_acc-{epoch}-{step}-{val_edge_acc:.3f}",
        monitor="val_edge_acc",
        mode="max",
        save_last=False,
    )

    val_f1_callback = ModelCheckpoint(
        save_top_k=2,
        filename="val_f1-{epoch}-{step}-{val_f1:.3f}",
        monitor="val_f1",
        mode="max",
        save_last=False,
    )

    save_last_callback = ModelCheckpoint(filename="latest", save_top_k=1, mode="max", monitor="epoch")

    trainer = lightning.Trainer(
        accelerator="gpu",
        devices=[cuda_device],
        log_every_n_steps=1,
        max_epochs=40,
        accumulate_grad_batches=8,
        callbacks=[
            val_loss_callback,
            save_last_callback,
            # top1acc_callback,
            val_edge_acc_callback,
            val_f1_callback,
            # StochasticWeightAveraging(swa_lrs=1e-2)
            # EarlyStopping(monitor="val_loss", mode="min", patience=3, min_delta=0.01),
        ],
        logger=TensorBoardLogger("logs/true_pairwise", name=model_name),
        # num_sanity_val_steps=0,
        # fast_dev_run=True
        # profiler="simple",
        limit_train_batches=0.1
    )

    ckpt_path = None
    if ckpt_path is None:
        trainer.validate(model, datamodule)
    trainer.fit(model, datamodule=datamodule, ckpt_path=ckpt_path)
    return


@app.cell
def _():
    # best_model = models.EdgeClassifier.load_from_checkpoint(top1acc_callback.best_model_path)
    # trainer.test(best_model, datamodule)
    # print("\n--- Baseline ---")
    # # trainer.test(best_model, datamodule)
    # tr_model = best_model.get_test_results()
    # tr_rank1 = datamodule.get_rank_1_acc_test()
    # # tr_model["method"]="Model"
    # # tr_rank1["method"]="Baseline"

    # print(f"Best model: {top1acc_callback.best_model_path}")
    # print(f"Alpha: {best_model.alpha}")

    # # res = pd.concat([tr_model, tr_rank1], axis=0)
    # diff = tr_model - tr_rank1

    # import marimo as mo

    # if mo.app_meta().mode == "script":
    #     print(diff)
    # diff
    return


if __name__ == "__main__":
    app.run()
