import gc
from collections import defaultdict

import lightning
import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn.functional as F
import torchmetrics
from torch_geometric.data import Batch
from torch_geometric.nn.conv import GATv2Conv, GINEConv
from torch_geometric.nn.models import GAT
from torch_geometric.utils import scatter
from torchmetrics.functional.classification import binary_accuracy, binary_confusion_matrix


class EdgeUpdater(torch.nn.Module):
    """A neural network module for updating edge features in a graph neural network."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.lin = torch.nn.Sequential(
            torch.nn.Linear(in_channels, in_channels),
            torch.nn.Mish(),
            torch.nn.Linear(in_channels, out_channels),
            # torch.nn.Mish(),
        )

    def forward(self, x):
        return self.lin(x)


class EdgeClassifier(lightning.LightningModule):
    def __init__(self, input_size, hidden_size, output_size, num_layers, batch_size, lr, heads=1, note="", **kwargs):
        super().__init__()
        self.reduction = torch.nn.Linear(input_size, hidden_size)
        self.gnn = GAT(hidden_size, hidden_size, num_layers, hidden_size, v2=True, edge_dim=1, heads=heads)
        self.edge_updater = EdgeUpdater(hidden_size * 2 + 1, output_size)
        self.alpha = torch.nn.Parameter(torch.tensor(0.1))
        self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(2.2464))
        self.batch_size = batch_size
        self.lr = lr

        self.save_hyperparameters()

    def forward(self, x, edge_index, edge_attr):
        node_out = self.reduction(x)
        node_out = self.gnn(node_out, edge_index, edge_attr)

        node_out_act = torch.relu(node_out)

        edge_feat = torch.cat([node_out_act[edge_index[0]], edge_attr, node_out_act[edge_index[1]]], dim=-1)
        correction = self.edge_updater(edge_feat)

        prior_logit = torch.logit(edge_attr.clamp(1e-4, 1 - 1e-4))
        return prior_logit + self.alpha * correction
        # sim_to_q = x[:, -2].reshape(-1, 1)
        # return edge_attr + self.alpha * edge_out

        # return sim_to_q + self.alpha * out

    def training_step(self, batch: Batch, batch_idx):
        edge_out = self.forward(batch.x, batch.edge_index, batch.edge_attr)
        loss = self.criterion(edge_out, batch.edge_y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=self.batch_size)
        return loss

    def validation_step(self, batch: Batch, batch_idx):
        edge_out = self.forward(batch.x, batch.edge_index, batch.edge_attr)
        loss = self.criterion(edge_out, batch.edge_y)
        edge_out = torch.sigmoid(edge_out)
        edge_pred = (edge_out > 0.5).float()
        edge_acc = torchmetrics.functional.accuracy(edge_pred, batch.edge_y.int(), task="binary")
        edge_recall = torchmetrics.functional.recall(edge_pred, batch.edge_y.int(), task="binary")
        edge_precision = torchmetrics.functional.precision(edge_pred, batch.edge_y.int(), task="binary")

        self.log("val_edge_acc", edge_acc, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_edge_recall", edge_recall, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_edge_precision", edge_precision, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)

        edges_out_start = 0
        corr_in_train = 0
        in_train_count = 0
        corr_out_train = 0
        out_train_count = 0
        corr5_in_train = 0
        corr5_out_train = 0
        for i in range(batch.num_graphs):
            graph = batch.get_example(i)
            pred = edge_out[edges_out_start : edges_out_start + graph.edge_index.shape[1]]
            # filter out edges connected to the query node
            query_edge_mask = (graph.edge_index[0] == graph.query) | (graph.edge_index[1] == graph.query)
            candidate_pred = pred[query_edge_mask]
            candidate_labels = graph.edge_y[query_edge_mask]
            edges_out_start += graph.edge_index.shape[1]
            top_pred = torch.argmax(candidate_pred)
            correct = bool(candidate_labels[top_pred].item())

            top5_pred = candidate_pred.ravel().topk(min(5, candidate_pred.numel())).indices
            correct_top5 = bool(candidate_labels[top5_pred].any().item())

            if graph.in_train:
                in_train_count += 1
                if correct:
                    corr_in_train += 1
                if correct_top5:
                    corr5_in_train += 1
            else:
                out_train_count += 1
                if correct:
                    corr_out_train += 1
                if correct_top5:
                    corr5_out_train += 1

        if in_train_count > 0:
            in_train_acc = corr_in_train / in_train_count
            self.log("top1_acc_IT", in_train_acc, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        if out_train_count > 0:
            out_train_acc = corr_out_train / out_train_count
            self.log("top1_acc_OT", out_train_acc, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        if in_train_count > 0:
            self.log("top5_acc_IT", corr5_in_train / in_train_count, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        if out_train_count > 0:
            self.log("top5_acc_OT", corr5_out_train / out_train_count, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)

        top1acc = (corr_in_train + corr_out_train) / (in_train_count + out_train_count)
        self.log("top1_acc", top1acc, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        top5acc = (corr5_in_train + corr5_out_train) / (in_train_count + out_train_count)
        self.log("top5_acc", top5acc, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        return optimizer


class OneEdgeClassifier(lightning.LightningModule):
    def __init__(
        self, in_channels, hidden_channels, out_channels, num_layers, batch_size, lr, edge_dim, edge_hidden_channels, heads=1, activation="mish", pos_weight=1, note="", **kwargs
    ):
        super().__init__()
        self.node_layers = torch.nn.ModuleList([GATv2Conv(in_channels, hidden_channels, concat=True, edge_dim=edge_dim, heads=heads, fill_value=torch.tensor(0.0))])
        self.edge_layers = torch.nn.ModuleList([EdgeUpdater(hidden_channels * 2 + edge_dim, edge_hidden_channels)])

        for _ in range(num_layers - 2):
            self.node_layers.append(GATv2Conv(hidden_channels, hidden_channels, concat=True, edge_dim=edge_hidden_channels, heads=heads, fill_value=torch.tensor(0.0)))
            self.edge_layers.append(EdgeUpdater(hidden_channels * 2 + edge_hidden_channels, edge_hidden_channels))

        self.node_layers.append(GATv2Conv(hidden_channels, hidden_channels, concat=False, edge_dim=edge_hidden_channels, heads=heads, fill_value=torch.tensor(0.0)))
        self.edge_layers.append(EdgeUpdater(hidden_channels * 2 + edge_hidden_channels, edge_hidden_channels))

        self.classification = torch.nn.Linear(hidden_channels * 2 + edge_hidden_channels, out_channels)
        self.act_f = F.relu if activation == "relu" else F.mish

        self.alpha = torch.nn.Parameter(torch.tensor(0.1))
        self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        self.batch_size = batch_size
        self.lr = lr
        self.val_preds = []
        self.val_targets = []

        self.save_hyperparameters()

    def forward(self, x, edge_index, edge_attr, target_edge_idxs):
        node_out = x
        edge_out = edge_attr

        if edge_out.ndim == 1:
            edge_out = edge_out.unsqueeze(-1)

        # run it through layers
        for i in range(len(self.node_layers) - 1):
            node_out = self.node_layers[i](node_out, edge_index, edge_attr=edge_out)
            node_out = self.act_f(node_out)
            edge_feat = torch.cat([node_out[edge_index[0]], edge_out, node_out[edge_index[1]]], dim=-1)
            edge_out = self.edge_layers[i](edge_feat)

        # last layers
        node_out = self.node_layers[-1](node_out, edge_index, edge_attr=edge_out)
        node_out_act = self.act_f(node_out)
        edge_feat = torch.cat([node_out_act[edge_index[0]], edge_out, node_out_act[edge_index[1]]], dim=-1)
        edge_out = self.edge_layers[-1](edge_feat)

        # classify edges
        edge_feat = torch.cat([node_out_act[edge_index[:, target_edge_idxs][0]], edge_out[target_edge_idxs], node_out_act[edge_index[:, target_edge_idxs][1]]], dim=-1)
        correction = self.classification(edge_feat)

        prior_logit = torch.logit(edge_attr[target_edge_idxs].mean(dim=1).clamp(1e-4, 1 - 1e-4)).reshape(-1, 1)
        return prior_logit + self.alpha * correction.reshape(-1, 1)

    def training_step(self, batch: Batch, batch_idx):
        target_edge_idxs = batch.target_edge_idx

        edge_out = self.forward(batch.x, batch.edge_index, batch.edge_attr, target_edge_idxs)
        loss = self.criterion(edge_out, batch.edge_y[target_edge_idxs])
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=self.batch_size)
        return loss

    def validation_step(self, batch: Batch, batch_idx):
        target_edge_idxs = batch.target_edge_idx

        edge_out = self.forward(batch.x, batch.edge_index, batch.edge_attr, target_edge_idxs)
        target = batch.edge_y[target_edge_idxs]
        loss = self.criterion(edge_out, target)
        edge_out = torch.sigmoid(edge_out)
        edge_pred = (edge_out > 0.5).float()
        edge_acc = torchmetrics.functional.accuracy(edge_pred, target.int(), task="binary")
        edge_recall = torchmetrics.functional.recall(edge_pred, target.int(), task="binary")
        edge_precision = torchmetrics.functional.precision(edge_pred, target.int(), task="binary")

        self.log("val_edge_acc", edge_acc, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_edge_recall", edge_recall, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_edge_precision", edge_precision, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)

        self.val_preds.append(edge_pred.detach())
        self.val_targets.append(target.detach().int())

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        return optimizer

    def on_validation_epoch_end(self):
        if not self.val_preds or not self.val_targets:
            return super().on_validation_epoch_end()

        preds = torch.cat(self.val_preds)
        targets = torch.cat(self.val_targets)
        cm = binary_confusion_matrix(preds, targets).detach().cpu().numpy().astype(float)
        tn, fp, fn, tp = cm.flatten()
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        self.log("val_f1", f1, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        tnfp = tn + fp
        fntp = fn + tp
        tn /= tnfp
        fp /= tnfp
        fn /= fntp
        tp /= fntp
        cm = torch.tensor([[tn, fp], [fn, tp]])

        self.log("val_tp", tp, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_fp", fp, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_tn", tn, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_fn", fn, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)

        if self.logger is not None and hasattr(self.logger, "experiment"):
            exp = self.logger.experiment
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title("Validation Confusion Matrix")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([0, 1], labels=["Different", "Same"])
            ax.set_yticks([0, 1], labels=["Different", "Same"])
            for i in range(2):
                for j in range(2):
                    text_color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                    ax.text(j, i, f"{cm[i, j]:.02f}", ha="center", va="center", color=text_color)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            exp.add_figure("val_confusion_matrix", fig, global_step=self.current_epoch)
            plt.close(fig)

        self.val_preds.clear()
        self.val_targets.clear()

        return super().on_validation_epoch_end()

    def on_train_epoch_end(self):
        torch.cuda.empty_cache()
        gc.collect()
        return super().on_train_epoch_end()


class OneEdgeClassifierGINE(lightning.LightningModule):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, batch_size, lr, edge_dim, edge_hidden_channels, activation="mish", pos_weight=1, note="", **kwargs):
        super().__init__()

        def get_gine_nn(in_channels, hidden_channels):
            return torch.nn.Sequential(
                torch.nn.Linear(in_channels, hidden_channels),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_channels, hidden_channels),
            )

        # self.node_layers = torch.nn.ModuleList([GINEConv(in_channels, hidden_channels, concat=True, edge_dim=edge_dim, heads=heads, fill_value=torch.tensor(0.0))])
        self.node_layers = torch.nn.ModuleList([GINEConv(get_gine_nn(in_channels, hidden_channels), edge_dim=edge_dim)])
        self.edge_layers = torch.nn.ModuleList([EdgeUpdater(hidden_channels * 2 + edge_dim, edge_hidden_channels)])

        for _ in range(num_layers - 2):
            self.node_layers.append(GINEConv(get_gine_nn(hidden_channels, hidden_channels), edge_dim=edge_hidden_channels))
            self.edge_layers.append(EdgeUpdater(hidden_channels * 2 + edge_hidden_channels, edge_hidden_channels))

        self.node_layers.append(GINEConv(get_gine_nn(hidden_channels, hidden_channels), edge_dim=edge_hidden_channels))
        self.edge_layers.append(EdgeUpdater(hidden_channels * 2 + edge_hidden_channels, edge_hidden_channels))

        self.classification = torch.nn.Linear(hidden_channels * 2 + edge_hidden_channels, out_channels)
        self.act_f = F.relu if activation == "relu" else F.mish

        self.alpha = torch.nn.Parameter(torch.tensor(0.1))
        self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        # self.criterion = torch.nn.BCELoss()
        # self.criterion = ListwiseLoss(mode="sum")
        self.batch_size = batch_size
        self.lr = lr
        self.val_preds = []
        self.val_targets = []

        self.save_hyperparameters()

    def forward(self, x, edge_index, edge_attr, target_edge_idxs):
        node_out = x
        edge_out = edge_attr

        if edge_out.ndim == 1:
            edge_out = edge_out.unsqueeze(-1)

        # run it through layers
        for i in range(len(self.node_layers) - 1):
            node_out = self.node_layers[i](node_out, edge_index, edge_attr=edge_out)
            node_out = self.act_f(node_out)
            edge_feat = torch.cat([node_out[edge_index[0]], edge_out, node_out[edge_index[1]]], dim=-1)
            edge_out = self.edge_layers[i](edge_feat)

        # last layers
        node_out = self.node_layers[-1](node_out, edge_index, edge_attr=edge_out)
        node_out_act = self.act_f(node_out)
        edge_feat = torch.cat([node_out_act[edge_index[0]], edge_out, node_out_act[edge_index[1]]], dim=-1)
        edge_out = self.edge_layers[-1](edge_feat)

        # classify edges
        edge_feat = torch.cat([node_out_act[edge_index[:, target_edge_idxs][0]], edge_out[target_edge_idxs], node_out_act[edge_index[:, target_edge_idxs][1]]], dim=-1)
        correction = self.classification(edge_feat)

        prior_logit = torch.logit(edge_attr[target_edge_idxs].mean(dim=1).clamp(1e-4, 1 - 1e-4)).reshape(-1, 1)
        return prior_logit + self.alpha * correction.reshape(-1, 1)

    def training_step(self, batch: Batch, batch_idx):
        target_edge_idxs = batch.target_edge_idx

        edge_out = self.forward(batch.x, batch.edge_index, batch.edge_attr, target_edge_idxs)
        loss = self.criterion(edge_out, batch.edge_y[target_edge_idxs])
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=self.batch_size)
        return loss

    def validation_step(self, batch: Batch, batch_idx):
        target_edge_idxs = batch.target_edge_idx

        edge_out = self.forward(batch.x, batch.edge_index, batch.edge_attr, target_edge_idxs)
        target = batch.edge_y[target_edge_idxs]
        loss = self.criterion(edge_out, target)
        edge_out = torch.sigmoid(edge_out)
        edge_pred = (edge_out > 0.5).float()
        edge_acc = torchmetrics.functional.accuracy(edge_pred, target.int(), task="binary")
        edge_recall = torchmetrics.functional.recall(edge_pred, target.int(), task="binary")
        edge_precision = torchmetrics.functional.precision(edge_pred, target.int(), task="binary")

        self.log("val_edge_acc", edge_acc, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_edge_recall", edge_recall, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_edge_precision", edge_precision, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)

        self.val_preds.append(edge_pred.detach())
        self.val_targets.append(target.detach().int())

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        return optimizer

    def on_validation_epoch_end(self):
        if not self.val_preds or not self.val_targets:
            return super().on_validation_epoch_end()

        preds = torch.cat(self.val_preds)
        targets = torch.cat(self.val_targets)
        cm = binary_confusion_matrix(preds, targets).detach().cpu().numpy().astype(float)
        tn, fp, fn, tp = cm.flatten()
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        self.log("val_f1", f1, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        tnfp = tn + fp
        fntp = fn + tp
        tn /= tnfp
        fp /= tnfp
        fn /= fntp
        tp /= fntp
        cm = torch.tensor([[tn, fp], [fn, tp]])

        self.log("val_tp", tp, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_fp", fp, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_tn", tn, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_fn", fn, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)

        if self.logger is not None and hasattr(self.logger, "experiment"):
            exp = self.logger.experiment
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title("Validation Confusion Matrix")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([0, 1], labels=["Different", "Same"])
            ax.set_yticks([0, 1], labels=["Different", "Same"])
            for i in range(2):
                for j in range(2):
                    text_color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                    ax.text(j, i, f"{cm[i, j]:.02f}", ha="center", va="center", color=text_color)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            exp.add_figure("val_confusion_matrix", fig, global_step=self.current_epoch)
            plt.close(fig)

        self.val_preds.clear()
        self.val_targets.clear()

        return super().on_validation_epoch_end()

    def on_train_epoch_end(self):
        torch.cuda.empty_cache()
        gc.collect()
        return super().on_train_epoch_end()


class AllEdgeClassifierGINE(lightning.LightningModule):
    def __init__(self, in_channels, hidden_channels, out_channels, num_layers, batch_size, lr, edge_dim, edge_hidden_channels, activation="mish", pos_weight=1, note="", **kwargs):
        super().__init__()

        def get_gine_nn(in_channels, hidden_channels):
            return torch.nn.Sequential(
                torch.nn.Linear(in_channels, hidden_channels),
                torch.nn.ReLU(),
                torch.nn.Linear(hidden_channels, hidden_channels),
            )

        self.node_layers = torch.nn.ModuleList([GINEConv(get_gine_nn(in_channels, hidden_channels), edge_dim=edge_dim)])
        self.edge_layers = torch.nn.ModuleList([EdgeUpdater(hidden_channels * 2 + edge_dim, edge_hidden_channels)])

        for _ in range(num_layers - 2):
            self.node_layers.append(GINEConv(get_gine_nn(hidden_channels, hidden_channels), edge_dim=edge_hidden_channels))
            self.edge_layers.append(EdgeUpdater(hidden_channels * 2 + edge_hidden_channels, edge_hidden_channels))

        self.node_layers.append(GINEConv(get_gine_nn(hidden_channels, hidden_channels), edge_dim=edge_hidden_channels))
        self.edge_layers.append(EdgeUpdater(hidden_channels * 2 + edge_hidden_channels, edge_hidden_channels))

        self.classification = torch.nn.Linear(hidden_channels * 2 + edge_hidden_channels, out_channels)
        self.act_f = F.relu if activation == "relu" else F.mish

        self.alpha = torch.nn.Parameter(torch.tensor(0.1))
        self.criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))
        self.batch_size = batch_size
        self.lr = lr
        self.val_preds = []
        self.val_targets = []

        self.save_hyperparameters()

    def forward(self, x, edge_index, edge_attr, target_edge_idxs):
        node_out = x
        edge_out = edge_attr

        if edge_out.ndim == 1:
            edge_out = edge_out.unsqueeze(-1)

        # run it through layers
        for i in range(len(self.node_layers) - 1):
            node_out = self.node_layers[i](node_out, edge_index, edge_attr=edge_out)
            node_out = self.act_f(node_out)
            edge_feat = torch.cat([node_out[edge_index[0]], edge_out, node_out[edge_index[1]]], dim=-1)
            edge_out = self.edge_layers[i](edge_feat)

        # last layers
        node_out = self.node_layers[-1](node_out, edge_index, edge_attr=edge_out)
        node_out_act = self.act_f(node_out)
        edge_feat = torch.cat([node_out_act[edge_index[0]], edge_out, node_out_act[edge_index[1]]], dim=-1)
        edge_out = self.edge_layers[-1](edge_feat)

        # classify edges
        edge_feat = torch.cat([node_out_act[edge_index[0]], edge_out, node_out_act[edge_index[1]]], dim=-1)
        correction = self.classification(edge_feat)

        prior_logit = torch.logit(edge_attr.mean(dim=1).clamp(1e-4, 1 - 1e-4)).reshape(-1, 1)
        return prior_logit + self.alpha * correction.reshape(-1, 1)

    def training_step(self, batch: Batch, batch_idx):
        target_edge_idxs = batch.target_edge_idx

        edge_out = self.forward(batch.x, batch.edge_index, batch.edge_attr, target_edge_idxs)
        loss = self.criterion(edge_out, batch.edge_y)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, batch_size=self.batch_size)
        return loss

    def validation_step(self, batch: Batch, batch_idx):
        target_edge_idxs = batch.target_edge_idx

        edge_out = self.forward(batch.x, batch.edge_index, batch.edge_attr, target_edge_idxs)
        target = batch.edge_y
        loss = self.criterion(edge_out, target)
        edge_out = torch.sigmoid(edge_out)
        edge_pred = (edge_out > 0.5).float()
        edge_acc = torchmetrics.functional.accuracy(edge_pred, target.int(), task="binary")
        edge_recall = torchmetrics.functional.recall(edge_pred, target.int(), task="binary")
        edge_precision = torchmetrics.functional.precision(edge_pred, target.int(), task="binary")

        self.log("val_edge_acc", edge_acc, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_edge_recall", edge_recall, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_edge_precision", edge_precision, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)
        self.log("val_loss", loss, on_step=True, on_epoch=True, prog_bar=False, logger=True, batch_size=self.batch_size)

        selected_edge_pred = edge_pred[target_edge_idxs]
        selected_target = target[target_edge_idxs]
        self.val_preds.append(selected_edge_pred.detach())
        self.val_targets.append(selected_target.detach().int())

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr)
        return optimizer

    def on_validation_epoch_end(self):
        if not self.val_preds or not self.val_targets:
            return super().on_validation_epoch_end()

        preds = torch.cat(self.val_preds)
        targets = torch.cat(self.val_targets)
        cm = binary_confusion_matrix(preds, targets).detach().cpu().numpy().astype(float)
        # cm = cm / max(len(preds), 1)
        tn, fp, fn, tp = cm.flatten()
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        self.log("val_f1", f1, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        tnfp = tn + fp
        fntp = fn + tp
        tn /= tnfp
        fp /= tnfp
        fn /= fntp
        tp /= fntp
        cm = torch.tensor([[tn, fp], [fn, tp]])

        self.log("val_tp", tp, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_fp", fp, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_tn", tn, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)
        self.log("val_fn", fn, on_step=False, on_epoch=True, prog_bar=False, batch_size=self.batch_size)

        if self.logger is not None and hasattr(self.logger, "experiment"):
            exp = self.logger.experiment
            fig, ax = plt.subplots(figsize=(4, 4))
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title("Validation Confusion Matrix")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_xticks([0, 1], labels=["Negative", "Positive"])
            ax.set_yticks([0, 1], labels=["Negative", "Positive"])
            for i in range(2):
                for j in range(2):
                    text_color = "white" if cm[i, j] > cm.max() * 0.5 else "black"
                    ax.text(j, i, f"{cm[i, j]:.04f}", ha="center", va="center", color=text_color)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            fig.tight_layout()
            exp.add_figure("val_confusion_matrix", fig, global_step=self.current_epoch)
            plt.close(fig)

        self.val_preds.clear()
        self.val_targets.clear()

        return super().on_validation_epoch_end()

    def on_train_epoch_end(self):
        torch.cuda.empty_cache()
        gc.collect()
        return super().on_train_epoch_end()
