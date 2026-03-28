import torch
import sys
import os
import unittest

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.models.model import GIN, GCN

class TestModels(unittest.TestCase):
    def setUp(self):
        # Initialize test variables
        self.batch_size = 4
        self.num_nodes = 10
        self.num_features = 5
        self.num_classes = 2
        self.hidden_dim = 32

        # Create a sample graph with random features and edges
        self.x = torch.randn(self.num_nodes, self.num_features)
        self.edge_index = torch.tensor([[0, 1, 1, 2, 2, 3, 3, 4, 4, 0],
                                       [1, 0, 2, 1, 3, 2, 4, 3, 0, 4]], dtype=torch.long)
        self.batch = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 3, 3], dtype=torch.long)

    def test_gin_model(self):
        # Test GIN model
        model = GIN(num_features=self.num_features, 
                   num_classes=self.num_classes, 
                   num_hidden=self.hidden_dim)
        
        # Test forward pass
        output = model(self.x, self.edge_index, self.batch)
        
        # Check output shape
        self.assertEqual(output.shape, (self.batch.max().item() + 1, self.num_classes))
        
        # Check output is a valid probability distribution
        self.assertTrue(torch.allclose(torch.exp(output).sum(dim=1), 
                                      torch.ones(self.batch.max().item() + 1)))

    def test_gcn_model(self):
        # Test GCN model
        model = GCN(num_features=self.num_features, 
                   num_classes=self.num_classes, 
                   num_hidden=self.hidden_dim)
        
        # Test forward pass
        output = model(self.x, self.edge_index, self.batch)
        
        # Check output shape
        self.assertEqual(output.shape, (self.batch.max().item() + 1, self.num_classes))
        
        # Check output is a valid probability distribution
        self.assertTrue(torch.allclose(torch.exp(output).sum(dim=1), 
                                      torch.ones(self.batch.max().item() + 1)))

if __name__ == '__main__':
    unittest.main() 