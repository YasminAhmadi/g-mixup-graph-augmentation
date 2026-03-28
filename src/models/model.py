import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GINConv, GCNConv, global_mean_pool
from torch.nn import Linear

# Graph Isomorphism Network 
class GIN(nn.Module):
    def __init__(self, num_features=1, num_classes=2, num_hidden=64):
        super(GIN, self).__init__()
        self.d = num_hidden
        self.mlp1 = nn.Sequential(nn.Linear(num_features, self.d), nn.ReLU(), nn.Linear(self.d, self.d))
        self.gin1 = GINConv(self.mlp1)
        self.norm1 = nn.BatchNorm1d(self.d)
        self.mlp2 = nn.Sequential(nn.Linear(self.d, self.d), nn.ReLU(), nn.Linear(self.d, self.d))
        self.gin2 = GINConv(self.mlp2)
        self.norm2 = nn.BatchNorm1d(self.d)
        self.mlp3 = nn.Sequential(nn.Linear(self.d, self.d), nn.ReLU(), nn.Linear(self.d, self.d))
        self.gin3 = GINConv(self.mlp3)
        self.norm3 = nn.BatchNorm1d(self.d)
        self.mlp4 = nn.Sequential(nn.Linear(self.d, self.d), nn.ReLU(), nn.Linear(self.d, self.d))
        self.gin4 = GINConv(self.mlp4)
        self.norm4 = nn.BatchNorm1d(self.d)
        self.mlp5 = nn.Sequential(nn.Linear(self.d, self.d), nn.ReLU(), nn.Linear(self.d, self.d))
        self.gin5 = GINConv(self.mlp5)
        self.norm5 = nn.BatchNorm1d(self.d)
        self.linear1 = nn.Linear(self.d, self.d)
        self.linear2 = nn.Linear(self.d, num_classes)

    def forward(self, x, edge_index, batch):
        h = F.relu(self.gin1(x, edge_index))
        h = self.norm1(h)
        h = F.relu(self.gin2(h, edge_index))
        h = self.norm2(h)
        h = F.relu(self.gin3(h, edge_index))
        h = self.norm3(h)
        h = F.relu(self.gin4(h, edge_index))
        h = self.norm4(h)
        h = F.relu(self.gin5(h, edge_index))
        h = self.norm5(h)
        h = global_mean_pool(h, batch)
        h = F.relu(self.linear1(h))
        h = self.linear2(h)
        return F.log_softmax(h, dim=-1)

# Graph Convolutional Network 
class GCN(torch.nn.Module):
    def __init__(self, num_features=1, num_classes=2, num_hidden=64):
        super(GCN, self).__init__()
        self.d = num_hidden
        self.gcn1 = GCNConv(num_features, self.d)
        self.norm1 = torch.nn.BatchNorm1d(self.d)
        self.gcn2 = GCNConv(self.d, self.d)
        self.norm2 = torch.nn.BatchNorm1d(self.d)
        self.gcn3 = GCNConv(self.d, self.d)
        self.norm3 = torch.nn.BatchNorm1d(self.d)
        self.linear1 = Linear(self.d, self.d)
        self.linear2 = Linear(self.d, num_classes)

    def forward(self, x, edge_index, batch):
        h = F.relu(self.gcn1(x, edge_index))
        h = self.norm1(h)
        h = F.relu(self.gcn2(h, edge_index))
        h = self.norm2(h)
        h = F.relu(self.gcn3(h, edge_index))
        h = self.norm3(h)
        h = global_mean_pool(h, batch)
        h = F.relu(self.linear1(h))
        h = self.linear2(h)
        return F.log_softmax(h, dim=-1) 