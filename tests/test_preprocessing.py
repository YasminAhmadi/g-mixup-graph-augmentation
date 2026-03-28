import torch
import numpy as np
import sys
import os
import unittest

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.utils.helpers import find_degree, pad_matrix, sort_adj_matrix_by_degree
from src.data_processing.preprocess import estimate_graphon_usvt, estimate_graphon_sas

class TestPreprocessing(unittest.TestCase):
    def setUp(self):
        # Create a sample adjacency matrix
        self.adj_matrix = [
            [0, 1, 1, 0],
            [1, 0, 1, 0],
            [1, 1, 0, 1],
            [0, 0, 1, 0]
        ]
        
        # Create a list of sample adjacency matrices for graphon estimation
        self.adj_matrices = [
            [
                [0, 1, 1, 0],
                [1, 0, 1, 0],
                [1, 1, 0, 1],
                [0, 0, 1, 0]
            ],
            [
                [0, 1, 0, 0],
                [1, 0, 1, 1],
                [0, 1, 0, 1],
                [0, 1, 1, 0]
            ],
            [
                [0, 1, 1, 1],
                [1, 0, 0, 1],
                [1, 0, 0, 0],
                [1, 1, 0, 0]
            ]
        ]

    def test_find_degree(self):
        # Test finding degrees
        degrees = find_degree(self.adj_matrix)
        expected_degrees = [2, 2, 3, 1]
        self.assertEqual(degrees, expected_degrees)

    def test_pad_matrix(self):
        # Test padding to a larger size
        padded_matrix = pad_matrix(self.adj_matrix, 6)
        self.assertEqual(padded_matrix.shape, (6, 6))
        
        # Check that original values are preserved
        for i in range(4):
            for j in range(4):
                self.assertEqual(padded_matrix[i, j], self.adj_matrix[i][j])
        
        # Check that new values are zeros
        for i in range(4, 6):
            for j in range(6):
                self.assertEqual(padded_matrix[i, j], 0)
        for i in range(4):
            for j in range(4, 6):
                self.assertEqual(padded_matrix[i, j], 0)
        
        # Test truncating to a smaller size
        truncated_matrix = pad_matrix(self.adj_matrix, 2)
        self.assertEqual(truncated_matrix.shape, (2, 2))
        
        # Check that truncated values match original
        for i in range(2):
            for j in range(2):
                self.assertEqual(truncated_matrix[i, j], self.adj_matrix[i][j])

    def test_sort_adj_matrix_by_degree(self):
        # Test sorting adjacency matrix by degree
        degrees = find_degree(self.adj_matrix)
        sorted_matrix = sort_adj_matrix_by_degree(self.adj_matrix, degrees)
        
        # Expected order after sorting: node 2 (degree 3), nodes 0/1 (degree 2), node 3 (degree 1)
        # But since there's a tie between nodes 0 and 1, we need to check the connections
        
        # Check shape
        self.assertEqual(sorted_matrix.shape, (4, 4))
        
        # Check that the highest degree node is first
        self.assertEqual(sorted_matrix[0, 1], 1)  # Connection to second highest degree
        self.assertEqual(sorted_matrix[0, 2], 1)  # Connection to third highest degree
        self.assertEqual(sorted_matrix[0, 3], 1)  # Connection to lowest degree

    def test_estimate_graphon_usvt(self):
        # Test USVT graphon estimation
        graphon = estimate_graphon_usvt(self.adj_matrices, threshold=0.2)
        
        # Check shape and bounds
        self.assertEqual(graphon.shape, (4, 4))
        self.assertTrue(np.all(graphon >= 0) and np.all(graphon <= 1))
        
        # Check symmetry
        self.assertTrue(np.allclose(graphon, graphon.T))

    def test_estimate_graphon_sas(self):
        # Test SAS graphon estimation
        graphon = estimate_graphon_sas(self.adj_matrix, window_size=3)
        
        # Check shape and bounds
        self.assertEqual(graphon.shape, (4, 4))
        self.assertTrue(np.all(graphon >= 0) and np.all(graphon <= 1))
        
        # Check that the smoothed values are not just the original values
        # At least some values should be fractional after smoothing
        self.assertTrue(np.any((graphon > 0) & (graphon < 1)))

if __name__ == '__main__':
    unittest.main() 