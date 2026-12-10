import torch

from torch_geometric.data import Data
from torch_geometric.utils import to_undirected


def create_graph_2hop_recip(ranks, simm, q, k, identities, embeddings):
    one_hop = ranks[q, :k]
    two_hop = ranks[one_hop, :k]

    source_nodes = torch.cat([torch.tensor([q]), one_hop]).repeat_interleave(k)
    dst_nodes = torch.cat([one_hop, two_hop.ravel()])
    edge_index = torch.stack([source_nodes, dst_nodes])
    node_ids, edge_index = torch.unique(edge_index, sorted=True, return_inverse=True)
    remapped_query_node = torch.where(node_ids == q)[0].item()
    # numnodes = node_ids.numel() + 1
    # nodes = torch.arange(0, numnodes, dtype=torch.int64)
    edge_attr = simm[source_nodes, dst_nodes][:, None]
    y = torch.tensor(identities[q] == identities[node_ids]).reshape(-1, 1).to(torch.float32)

    # emb = torch.nn.functional.normalize(embeddings, dim=1)
    emb = embeddings
    sim_to_q = emb[node_ids] @ emb[q]  # (N,)
    is_reciprocal = (ranks[node_ids, :k] == q).any(dim=1).to(torch.float32)
    is_reciprocal[node_ids == q] = 1.0
    is_query = (node_ids == q).float()
    # similarity to the own nns?
    # rank_feat = torch.zeros(len(node_ids));
    x = torch.cat([is_reciprocal[:, None], sim_to_q[:, None], is_query[:, None]], dim=1)
    edge_index, edge_attr = to_undirected(edge_index, edge_attr, reduce="max")
    edge_y = torch.from_numpy(identities[node_ids[edge_index[0]]] == identities[node_ids[edge_index[1]]]).float().reshape(-1, 1)

    # y = torch.cat([torch.tensor([1]), y]).reshape(-1, 1).to(torch.float32)

    graph = Data(x, edge_index, edge_attr, y, query=remapped_query_node, edge_y=edge_y)
    return graph


def to_undirected_forgiving(ei, ea):
    if ea.dim() == 1:
        ea = ea.unsqueeze(1)

    # Remove self-loops.
    keep = ei[0] != ei[1]
    ei, ea = ei[:, keep], ea[keep]
    if ei.size(1) == 0:
        return ei, ea

    # Group both (a, b) and (b, a) under the same undirected pair.
    pairs = torch.stack(
        (torch.minimum(ei[0], ei[1]), torch.maximum(ei[0], ei[1])),
        dim=1,
    )

    _, group = torch.unique(pairs, dim=0, return_inverse=True)

    # Keep the last edge in each group.
    positions = torch.arange(ei.size(1), device=ei.device)
    last = torch.full((int(group.max()) + 1,), -1, dtype=torch.long, device=ei.device)
    last.scatter_reduce_(0, group, positions, reduce="amax", include_self=True)
    keep = positions == last[group]

    ei, ea = ei[:, keep], ea[keep]

    return torch.cat((ei, ei.flip(0)), dim=1), torch.cat((ea, ea), dim=0)


class PairwiseGraphData(Data):
    def __inc__(self, key, value, *args, **kwargs):
        if key == "target_edge_idx":
            return self.num_edges
        return super().__inc__(key, value, *args, **kwargs)


def create_graph_2node_2hop_recip(ranks, simm, q1, q2, k, identities):
    assert q1 != q2
    edge_indices = []
    reciprocity_flags = []
    # get neighborhood of both query nodes
    for i, q in enumerate([q1, q2]):
        other = q2 if i == 0 else q1
        one_hop = ranks[q, :k]
        # remove other from one_hop if it exists
        one_hop = one_hop[one_hop != other]
        two_hop = ranks[one_hop, :k]

        source_nodes = torch.cat([torch.tensor([q]).repeat(one_hop.shape[0]), one_hop.repeat_interleave(k)])
        dst_nodes = torch.cat([one_hop, two_hop.ravel()])
        edge_indices.append(torch.stack([source_nodes, dst_nodes]))

        reciprocity = (ranks[dst_nodes, :k] == source_nodes[:, None]).any(dim=1)
        reciprocity_flags.append(reciprocity)

    # add an edge between query nodes
    edge_indices.append(torch.tensor([[q1], [q2]]))
    reciprocity_flags.append(torch.tensor([(ranks[q1, :k] == q2).any() & (ranks[q2, :k] == q1).any()]))

    reciprocity_flags = torch.cat(reciprocity_flags, dim=0)
    edge_index = torch.cat(edge_indices, dim=1)

    node_ids, edge_index = torch.unique(edge_index, sorted=True, return_inverse=True)

    source_nodes = node_ids[edge_index[0]]
    dst_nodes = node_ids[edge_index[1]]

    simms = simm[source_nodes, dst_nodes][:, None]
    edge_y = (identities[source_nodes] == identities[dst_nodes]).float().reshape(-1, 1)
    edge_attr = torch.cat([simms, reciprocity_flags[:, None]], dim=1)
    y = torch.ones((len(node_ids), 1), dtype=torch.float32)
    is_query = ((node_ids == q1) | (node_ids == q2)).float()

    edge_attr_size = edge_attr.size(1)
    edge_data = torch.cat([edge_attr, edge_y], dim=1)
    edge_index, edge_data = to_undirected_forgiving(edge_index, edge_data)
    edge_attr, edge_y = edge_data[:, :edge_attr_size], edge_data[:, edge_attr_size:]

    x = torch.cat([is_query[:, None]], dim=1)
    target_edge_idx = torch.tensor((edge_index.shape[1] // 2 - 1, edge_index.shape[1] - 1))
    graph = PairwiseGraphData(x, edge_index, edge_attr, y, edge_y=edge_y, target_edge_idx=target_edge_idx)
    return graph


def create_graph_2node_2hop_fc(ranks, simm, q1, q2, k, identities):
    assert q1 != q2
    # get neighborhood of both query nodes
    nodes2include = [torch.tensor([q1]), torch.tensor([q2])]
    for q in [q1, q2]:
        one_hop = ranks[q, :k]
        two_hop = ranks[one_hop, :k]
        nodes2include += [one_hop]
        nodes2include += two_hop

    node_ids = torch.unique(torch.cat(nodes2include), sorted=True)
    n = node_ids.numel()
    edge_index = torch.triu_indices(n, n, offset=1, device=node_ids.device)

    source_nodes = node_ids[edge_index[0]]
    dst_nodes = node_ids[edge_index[1]]

    # reciprocity_flags = (ranks[source_nodes, :k] == dst_nodes[:, None]).any(dim=1) & (ranks[dst_nodes, :k] == source_nodes[:, None]).any(dim=1)

    simms = simm[source_nodes, dst_nodes][:, None]
    edge_attr = torch.cat([simms], dim=1)
    y = torch.ones((len(node_ids), 1), dtype=torch.float32)
    is_query = ((node_ids == q1) | (node_ids == q2)).float()
    # edge_index, edge_attr = to_undirected(edge_index, edge_attr)
    edge_y = (identities[source_nodes] == identities[dst_nodes]).float().reshape(-1, 1)
    # node_labels = identities[node_ids]
    # edge_y = (
    #     node_labels[edge_index[0]] == node_labels[edge_index[1]]
    # ).to(torch.float32).unsqueeze(1)

    edge_index = torch.cat((edge_index, edge_index.flip(0)), dim=1)
    edge_attr = torch.cat((edge_attr, edge_attr))
    edge_y = torch.cat((edge_y, edge_y))

    q1_local = torch.searchsorted(node_ids, torch.tensor(q1, device=node_ids.device))
    q2_local = torch.searchsorted(node_ids, torch.tensor(q2, device=node_ids.device))
    target_edge_idx = torch.stack(
        [
            ((edge_index[0] == q1_local) & (edge_index[1] == q2_local)).nonzero(as_tuple=True)[0].squeeze(0),
            ((edge_index[0] == q2_local) & (edge_index[1] == q1_local)).nonzero(as_tuple=True)[0].squeeze(0),
        ]
    )

    x = torch.cat([is_query[:, None]], dim=1)
    graph = PairwiseGraphData(x, edge_index, edge_attr, y, edge_y=edge_y, target_edge_idx=target_edge_idx)
    return graph
