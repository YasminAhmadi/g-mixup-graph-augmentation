import torch
import torch.nn.functional as F
import random
import numpy as np
from torch_geometric.datasets import TUDataset
from torch_geometric.utils import degree, to_dense_adj
from torch_geometric.data import DataLoader
import sys
import os

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.helpers import median_graphs

# Split dataset by class label
def check_class_label(dataset):
    data_y_list = []
    all_graphs_list = []
    for d in dataset:
        y = tuple(d.y.tolist())
        data_y_list.append(y)
        graph = to_dense_adj(d.edge_index)
        all_graphs_list.append(graph[0].numpy())

    class_graphs = []
    unique_classes = set(data_y_list)
    for c_l in unique_classes:
        c_graph_list = []
        for i in range(len(data_y_list)):
            if data_y_list[i] == c_l:
                c_graph_list.append(all_graphs_list[i])
        class_graphs.append((np.array(c_l), c_graph_list))

    return class_graphs

# Add node features if not present
def process_x(dataset):
    if dataset[0].x is None:
        max_deg = 0
        degrees = []
        for d in dataset:
            degrees += [degree(d.edge_index[0], dtype=torch.long)]
            max_deg = max(max_deg, degrees[-1].max().item())
            d.num_nodes = int(torch.max(d.edge_index)) + 1
        if max_deg > 2000:
            deg = torch.cat(degrees, dim=0).to(torch.float)
            mean = deg.mean().item()
            std = deg.std().item()
            for d in dataset:
                degrees = degree(d.edge_index[0], dtype=torch.long)
                d.x = ((degrees - mean) / std).view(-1, 1)
        else:
            for d in dataset:
                degrees = degree(d.edge_index[0], dtype=torch.long)
                d.x = F.one_hot(degrees, num_classes=max_deg + 1).to(torch.float)

    return dataset

# One-hot encode labels
def process_y(dataset):
    for d in dataset:
        d.y = F.one_hot(d.y, num_classes=2).to(torch.float)[0]
    return dataset

# Load and prepare the dataset
def load_dataset(dataset_name, data_path="./", seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Load dataset
    dataset = TUDataset(data_path + dataset_name, name=dataset_name)
    dataset = dataset[:10] # Remove this line for full dataset in production
    dataset_list = list(dataset)
    
    for i in range(len(dataset_list)):
        dataset_list[i].y = dataset_list[i].y.view(-1)

    # Prepare dataset
    resolution = median_graphs(dataset_list)
    dataset_list = process_y(dataset_list)
    dataset_list = process_x(dataset_list)
    
    return dataset_list, resolution

# Split dataset into train, validation, and test sets
def split_dataset(dataset_list, train_ratio=0.7, val_ratio=0.1, seed=42):
    random.seed(seed)
    
    # Shuffle dataset
    random.shuffle(dataset_list)
    
    # Calculate split indices
    train_nums = int(len(dataset_list) * train_ratio)
    val_nums = int(len(dataset_list) * val_ratio) 
    train_val_nums = train_nums + val_nums
    
    # Split dataset
    train_dataset = dataset_list[:train_nums]
    random.shuffle(train_dataset)
    val_dataset = dataset_list[train_nums:train_val_nums]
    test_dataset = dataset_list[train_val_nums:]
    
    return train_dataset, val_dataset, test_dataset

# Create dataloaders for training
def create_loaders(train_dataset, val_dataset, test_dataset, batch_size=128):
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, num_workers=4)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, num_workers=4)
    
    return train_loader, val_loader, test_loader 