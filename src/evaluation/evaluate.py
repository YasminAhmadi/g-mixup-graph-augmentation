import torch
import pandas as pd
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
from tqdm import tqdm

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model import GIN, GCN
from data_processing.load_data import load_dataset, split_dataset, create_loaders
from models.train import test
from utils.helpers import plot_csv_files

def load_model(model_path, model_name, num_features, num_classes=2, num_hidden=128, device='cpu'):
    """Load a trained model from a checkpoint file."""
    if model_name == "GIN":
        model = GIN(num_features=num_features, num_classes=num_classes, num_hidden=num_hidden).to(device)
    elif model_name == "GCN":
        model = GCN(num_features=num_features, num_classes=num_classes, num_hidden=num_hidden).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    return model

def evaluate_model(model, test_loader, device, num_classes=2):
    """Evaluate a model on the given test loader."""
    test_acc, test_loss = test(model, test_loader, device, num_classes)
    return test_acc, test_loss

def evaluate_saved_models(results_dir, dataset_name, model_name, graphon_method, data_path="./", batch_size=128, seed=42):
    """Evaluate a saved model on the test dataset."""
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load dataset
    dataset_list, _ = load_dataset(dataset_name, data_path, seed)
    _, _, test_dataset = split_dataset(dataset_list, train_ratio=0.7, val_ratio=0.1, seed=seed)
    _, _, test_loader = create_loaders([], [], test_dataset, batch_size)
    
    # Get feature dimension
    num_features = dataset_list[0].x.shape[1]
    
    # Load model
    model_path = os.path.join(results_dir, f"best_model_{model_name}_{graphon_method}_{dataset_name}.pt")
    if not os.path.exists(model_path):
        print(f"Model file not found: {model_path}")
        return None
    
    model = load_model(model_path, model_name, num_features, device=device)
    
    # Evaluate
    test_acc, test_loss = evaluate_model(model, test_loader, device)
    
    return {
        'dataset': dataset_name,
        'model': model_name,
        'graphon_method': graphon_method,
        'test_accuracy': test_acc,
        'test_loss': test_loss
    }

def analyze_metrics(csv_path):
    """Analyze training metrics from a CSV file."""
    if not os.path.exists(csv_path):
        print(f"CSV file not found: {csv_path}")
        return None
    
    df = pd.read_csv(csv_path)
    
    # Plot the metrics
    save_path = f"{os.path.splitext(csv_path)[0]}_analysis.png"
    plot_csv_files(csv_path)
    
    # Calculate key statistics
    stats = {
        'max_test_acc': df['test_accuracy'].max(),
        'final_test_acc': df['test_accuracy'].iloc[-1],
        'min_train_loss': df['train_loss'].min(),
        'final_train_loss': df['train_loss'].iloc[-1],
        'convergence_epoch': df['train_loss'].idxmin() + 1,
        'epochs_trained': len(df),
        'val_test_correlation': df['val_accuracy'].corr(df['test_accuracy'])
    }
    
    # Calculate moving averages for smoothed metrics
    df['test_acc_ma5'] = df['test_accuracy'].rolling(window=5, min_periods=1).mean()
    df['train_loss_ma5'] = df['train_loss'].rolling(window=5, min_periods=1).mean()
    
    # Find the epoch with highest smoothed test accuracy
    max_smooth_epoch = df['test_acc_ma5'].idxmax() + 1
    stats['max_smooth_test_acc_epoch'] = max_smooth_epoch
    stats['max_smooth_test_acc'] = df.loc[max_smooth_epoch-1, 'test_accuracy']
    
    return stats

def batch_evaluate(results_base_dir, save_path=None):
    """Batch evaluate all models in the results directory."""
    results = []
    
    # Find all metric CSV files
    for root, dirs, files in os.walk(results_base_dir):
        for file in files:
            if file.endswith('_metrics.csv'):
                csv_path = os.path.join(root, file)
                print(f"Analyzing: {csv_path}")
                
                # Extract model details from file path
                parts = file.split('_')
                if len(parts) >= 3:
                    dataset_name = parts[0]
                    model_name = parts[1]
                    graphon_method = parts[2]
                    
                    # Analyze metrics
                    stats = analyze_metrics(csv_path)
                    if stats:
                        stats['dataset'] = dataset_name
                        stats['model'] = model_name
                        stats['graphon_method'] = graphon_method
                        results.append(stats)
    
    # Create a summary DataFrame
    if results:
        df = pd.DataFrame(results)
        if save_path:
            df.to_csv(save_path, index=False)
        
        # Create a summary pivot table
        pivot = df.pivot_table(
            values=['max_test_acc', 'final_test_acc'],
            index=['dataset', 'model'],
            columns=['graphon_method'],
            aggfunc='mean'
        )
        
        print("\nSummary of Results:")
        print(pivot)
        
        return df
    else:
        print("No results found")
        return None

def main():
    # Set the paths
    results_base_dir = "./results"
    save_path = "./results/evaluation_summary.csv"
    
    # Run batch evaluation
    results = batch_evaluate(results_base_dir, save_path)
    
    if results is not None:
        # Create additional visualizations
        plt.figure(figsize=(12, 8))
        
        # Group by model and graphon method
        grouped = results.groupby(['model', 'graphon_method']).agg({
            'max_test_acc': 'mean',
            'final_test_acc': 'mean',
            'convergence_epoch': 'mean'
        }).reset_index()
        
        # Plot bar chart of accuracies
        plt.subplot(2, 1, 1)
        bar_width = 0.35
        indices = np.arange(len(grouped['model'].unique()))
        
        for i, method in enumerate(grouped['graphon_method'].unique()):
            method_data = grouped[grouped['graphon_method'] == method]
            plt.bar(indices + i*bar_width, method_data['max_test_acc'], 
                    width=bar_width, label=f'{method} - Max', alpha=0.8)
            
        plt.xlabel('Model')
        plt.ylabel('Test Accuracy')
        plt.title('Maximum Test Accuracy by Model and Graphon Method')
        plt.xticks(indices + bar_width/2, grouped['model'].unique())
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # Plot convergence epochs
        plt.subplot(2, 1, 2)
        for i, method in enumerate(grouped['graphon_method'].unique()):
            method_data = grouped[grouped['graphon_method'] == method]
            plt.bar(indices + i*bar_width, method_data['convergence_epoch'], 
                    width=bar_width, label=method, alpha=0.8)
            
        plt.xlabel('Model')
        plt.ylabel('Convergence Epoch')
        plt.title('Convergence Speed by Model and Graphon Method')
        plt.xticks(indices + bar_width/2, grouped['model'].unique())
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(os.path.join(results_base_dir, 'model_comparison.png'), dpi=300)
        plt.close()
        
        print(f"Evaluation completed. Summary saved to {save_path}")
    else:
        print("Evaluation could not be completed due to missing data.")

if __name__ == "__main__":
    main() 