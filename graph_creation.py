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
    remapped_query_node1 = torch.where(node_ids == q1)[0].item()
    remapped_query_node2 = torch.where(node_ids == q2)[0].item()
    simms = simm[node_ids[edge_index[0]], node_ids[edge_index[1]]][:, None]
    edge_attr = torch.cat([simms, reciprocity_flags[:, None]], dim=1)
    y = torch.ones((len(node_ids), 1), dtype=torch.float32)
    is_query = ((node_ids == q1) | (node_ids == q2)).float()
    edge_index, edge_attr = to_undirected_forgiving(edge_index, edge_attr)

    x = torch.cat([is_query[:, None]], dim=1)
    edge_y = torch.from_numpy(identities[node_ids[edge_index[0]]] == identities[node_ids[edge_index[1]]]).float().reshape(-1, 1)
    target_edge_idx = torch.tensor((edge_index.shape[1]//2-1, edge_index.shape[1]-1))
    graph = PairwiseGraphData(x, edge_index, edge_attr, y, query1=remapped_query_node1, query2=remapped_query_node2, edge_y=edge_y, target_edge_idx=target_edge_idx)
    return graph



# def create_graph_2node_2hop_recip_fc(ranks, simm, q1, q2, k, identities):
#     assert q1 != q2
#     edge_indices = []
#     reciprocity_flags = []
#     # get neighborhood of both query nodes
#     nodes2include = [q1, q2]
#     for i, q in enumerate([q1, q2]):
#         other = q2 if i == 0 else q1
#         one_hop = ranks[q, :k]
#         # remove other from one_hop if it exists
#         one_hop = one_hop[one_hop != other]
#         two_hop = ranks[one_hop, :k]
#         nodes2include += one_hop
#         nodes2include += two_hop

#     node_ids, inverse = torch.unique(torch.tensor(nodes2include), sorted=True, return_inverse=True)
#     edge_index = torch.combinations(torch.tensor(node_ids), r=2).t()

#     # source_nodes = torch.cat([torch.tensor([q]).repeat(one_hop.shape[0]), one_hop.repeat_interleave(k)])
#     # dst_nodes = torch.cat([one_hop, two_hop.ravel()])
#     # edge_indices.append(torch.stack([source_nodes, dst_nodes]))

#     # reciprocity = (ranks[dst_nodes, :k] == source_nodes[:, None]).any(dim=1)
#     # reciprocity_flags.append(reciprocity)

#     # add an edge between query nodes
#     # edge_indices.append(torch.tensor([[q1], [q2]]))
#     # reciprocity_flags.append(torch.tensor([(ranks[q1, :k] == q2).any() & (ranks[q2, :k] == q1).any()]))

#     # reciprocity_flags = torch.cat(reciprocity_flags, dim=0)
#     # edge_index = torch.cat(edge_indices, dim=1)

#     # node_ids, edge_index = torch.unique(edge_index, sorted=True, return_inverse=True)
#     remapped_query_node1 = torch.where(node_ids == q1)[0].item()
#     remapped_query_node2 = torch.where(node_ids == q2)[0].item()
#     simms = simm[node_ids[edge_index[0]], node_ids[edge_index[1]]][:, None]
#     edge_attr = torch.cat([simms, reciprocity_flags[:, None]], dim=1)
#     y = torch.ones((len(node_ids), 1), dtype=torch.float32)
#     is_query = ((node_ids == q1) | (node_ids == q2)).float()
#     edge_index, edge_attr = to_undirected_forgiving(edge_index, edge_attr)

#     x = torch.cat([is_query[:, None]], dim=1)
#     edge_y = torch.from_numpy(identities[node_ids[edge_index[0]]] == identities[node_ids[edge_index[1]]]).float().reshape(-1, 1)
#     target_edge_idx = torch.tensor((edge_index.shape[1]//2-1, edge_index.shape[1]-1))
#     graph = PairwiseGraphData(x, edge_index, edge_attr, y, query1=remapped_query_node1, query2=remapped_query_node2, edge_y=edge_y, target_edge_idx=target_edge_idx)
#     return graph
