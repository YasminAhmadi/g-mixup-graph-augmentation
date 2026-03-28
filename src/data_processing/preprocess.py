import numpy as np
import torch
from torch_geometric.utils import to_dense_adj, dense_to_sparse
from torch_geometric.data import Data
import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import find_degree, pad_matrix, sort_adj_matrix_by_degree

# Estimate a graphon using USVT
def estimate_graphon_usvt(sorted_graphs, threshold=0.2):
    dimensions = [len(graph) for graph in sorted_graphs]
    if len(set(dimensions)) > 1:
        max_dim = max(dimensions)
        padded_graphs = []
        for graph in sorted_graphs:
            if len(graph) < max_dim:
                padded = pad_matrix(graph, max_dim)
                padded_graphs.append(padded)
            else:
                padded_graphs.append(graph)
        sorted_graphs = padded_graphs

    sorted_graphs = torch.from_numpy(np.array(sorted_graphs)).float()

    if sorted_graphs.size(0) < 1:
        sum_graph = sorted_graphs[0, :, :]
    else:
        sum_graph = torch.mean(sorted_graphs, dim=0)

    u, s, v = torch.svd(sum_graph)
    singular_threshold = threshold * (sum_graph.size(0) ** 0.5)
    s[torch.lt(s, singular_threshold)] = 0
    graphon = u @ torch.diag(s) @ torch.t(v)
    graphon[graphon > 1] = 1
    graphon[graphon < 0] = 0

    return graphon.numpy()

# Estimate a graphon using SAS
def estimate_graphon_sas(matrix, window_size=3):
    deg = find_degree(matrix)
    sorted_adj = sort_adj_matrix_by_degree(matrix, deg)
    sorted_adj_np = np.array(sorted_adj)
    n = sorted_adj_np.shape[0]
    smoothed_adj = np.zeros_like(sorted_adj_np, dtype=float)
    padded = np.pad(sorted_adj_np, window_size // 2, mode='edge')

    # Apply smoothing with a sliding window.
    for i in range(n):
        for j in range(n):
            i_start = i
            j_start = j
            window = padded[i_start:i_start+window_size, j_start:j_start+window_size]
            smoothed_adj[i, j] = np.mean(window)

    return smoothed_adj

# Process a batch of graphs with the SAS method
def sas_batch_process(sorted_graphs, window_size=3):
    dimensions = [len(graph) for graph in sorted_graphs]
    if len(set(dimensions)) > 1:
        max_dim = max(dimensions)
        padded_graphs = []
        for graph in sorted_graphs:
            if len(graph) < max_dim:
                padded = pad_matrix(graph, max_dim)
                padded_graphs.append(padded)
            else:
                padded_graphs.append(graph)
        sorted_graphs = padded_graphs

    sorted_graphs = np.array(sorted_graphs)
    avg_graph = np.mean(sorted_graphs, axis=0)
    return estimate_graphon_sas(avg_graph, window_size)

# Generate graphs from interpolated graphons with consistent sizes
def graphons_generation(two_graphons, la=0.5, num_sample=20, standard_size=295):
    first_graphon_label = two_graphons[0][0]
    first_graphon = two_graphons[0][1]
    second_graphon_label = two_graphons[1][0]
    second_graphon = two_graphons[1][1]

    if first_graphon.shape[0] != standard_size or second_graphon.shape[0] != standard_size:
        first_graphon_resized = pad_matrix(first_graphon, standard_size)
        second_graphon_resized = pad_matrix(second_graphon, standard_size)
        if isinstance(first_graphon_resized, list):
            first_graphon_resized = np.array(first_graphon_resized)
        if isinstance(second_graphon_resized, list):
            second_graphon_resized = np.array(second_graphon_resized)
    else:
        first_graphon_resized = first_graphon
        second_graphon_resized = second_graphon

    label = la * first_graphon_label + (1 - la) * second_graphon_label
    new_graphon = la * first_graphon_resized + (1 - la) * second_graphon_resized
    mixed_up_label = torch.from_numpy(label).type(torch.float32)
    graphons = []

    for _ in range(num_sample):
        graphon = np.random.rand(*new_graphon.shape) <= new_graphon
        graphon = graphon.astype(np.int32)
        graphon = np.triu(graphon)
        graphon = graphon + graphon.T - np.diag(np.diag(graphon))
        non_isolated = graphon.sum(axis=1) != 0
        if np.any(non_isolated):  # Only remove if there are non-isolated nodes
            graphon = graphon[non_isolated][:, non_isolated]
        if graphon.shape[0] == 0 or graphon.sum() == 0: # If graphon is empty, create a simple edge
            graphon = np.zeros((2, 2))
            graphon[0, 1] = graphon[1, 0] = 1
        edge_index, _ = dense_to_sparse(torch.from_numpy(graphon))
        new_graph = Data()
        new_graph.y = mixed_up_label
        new_graph.edge_index = edge_index
        if edge_index.numel() > 0:
            new_graph.num_nodes = int(torch.max(edge_index)) + 1
        else:
            new_graph.num_nodes = graphon.shape[0]
        graphons.append(new_graph)

    return graphons 