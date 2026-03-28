import torch
import torch.nn.functional as F
import random
import copy
import os
import logging
import time
import numpy as np
from datetime import datetime
from tqdm import tqdm
import pandas as pd
import sys
import random

# Add the parent directory to the Python path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from models.model import GIN, GCN
from data_processing.load_data import load_dataset, split_dataset, create_loaders, check_class_label
from data_processing.preprocess import estimate_graphon_usvt, sas_batch_process, graphons_generation
from utils.helpers import find_degree, pad_matrix, sort_adj_matrix_by_degree, create_performance_plots
from utils.helpers import create_comparison_plots, create_results_table, create_insights_visualization, generate_insights

# Custom cross entropy loss
def cross_entropy_loss(input, labels, size_average=True):
    assert input.size() == labels.size()
    loss = -torch.sum(input * labels)
    return loss / input.size()[0] if size_average else loss

# Train model for one epoch
def train(model, dataset, optimizer, device, num_classes):
    model.train()
    loss_total = 0
    graph_total = 0

    for d in tqdm(dataset, desc="Training"):
        d = d.to(device)
        optimizer.zero_grad()
        output = model(d.x, d.edge_index, d.batch)
        y = d.y.view(-1, num_classes)
        loss = cross_entropy_loss(output, y)
        loss.backward()
        loss_total += loss.item() * d.num_graphs
        graph_total += d.num_graphs
        optimizer.step()

    average_loss = loss_total / graph_total
    return model, average_loss

# Test model on dataset
def test(model, dataset, device, num_classes):
    model.eval()
    accurate = 0
    total = 0
    loss = 0

    for d in tqdm(dataset, desc="Testing"):
        d = d.to(device)
        output = model(d.x, d.edge_index, d.batch)
        pred = output.max(dim=1)[1]
        y = d.y.view(-1, num_classes)
        num_graphs = d.num_graphs
        loss += cross_entropy_loss(output, y).item() * num_graphs
        y = y.max(dim=1)[1]
        accurate += pred.eq(y).sum().item()
        total += num_graphs

    accuracy = accurate / total
    average_loss = loss / total
    return accuracy, average_loss

# Run a complete experiment with specific parameters
def run_experiment(dataset_name, model_name, graphon_method, data_path="./", num_epochs=200,
                   batch_size=128, learning_rate=0.01, num_hidden=128, lam_range=[0.01, 0.5],
                   aug_ratio=0.3, aug_num=10, seed=42):
    results_dir = f"./results/{dataset_name}/{model_name}/{graphon_method}"
    os.makedirs(results_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(results_dir, f"gmixup_{dataset_name}_{model_name}_{graphon_method}.log")),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger()
    logger.info("=" * 80)
    logger.info(f"Starting G-Mixup GNN training: {dataset_name}, {model_name}, {graphon_method}")
    logger.info("=" * 80)

    # Initiate parameters
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    logger.info(f"Random seeds set to {seed} for reproducibility")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    logger.info(f"Parameters:")
    logger.info(f"Dataset: {dataset_name}")
    logger.info(f"Model: {model_name}")
    logger.info(f"Graphon method: {graphon_method}")
    logger.info(f"Epochs: {num_epochs}")
    logger.info(f"Batch size: {batch_size}")
    logger.info(f"Learning rate: {learning_rate}")
    logger.info(f"Hidden dim: {num_hidden}")
    logger.info(f"Lambda range: {lam_range}")
    logger.info(f"Augmentation ratio: {aug_ratio}")
    logger.info(f"Augmentation number: {aug_num}")

    # Load dataset
    logger.info(f"Loading dataset from {data_path + dataset_name}")
    start_time = time.time()
    dataset_list, resolution = load_dataset(dataset_name, data_path, seed)
    logger.info(f"Dataset loaded with {len(dataset_list)} graphs in {time.time() - start_time:.2f} seconds")
    logger.info(f"Using full dataset with {len(dataset_list)} samples")
    num_classes = 2
    logger.info(f"Using {num_classes} classes for classification")

    # Train-validation-test split
    train_dataset, val_dataset, test_dataset = split_dataset(dataset_list, train_ratio=0.7, val_ratio=0.1, seed=seed)
    logger.info(f"Split sizes:")
    logger.info(f"Train: {len(train_dataset)}")
    logger.info(f"Validation: {len(val_dataset)}")
    logger.info(f"Test: {len(test_dataset)}")
    
    logger.info(f"Graph resolution set to {resolution}")
    logger.info("Preparing one-hot encoded labels and node features")
    dataset_before_gmixup = train_dataset + val_dataset + test_dataset

    # G-Mixup augmentation
    logger.info("="*80)
    logger.info("Beginning G-Mixup augmentation")
    logger.info("="*80)
    start_time = time.time()
    class_graphs = check_class_label(train_dataset)
    logger.info(f"Class splitting completed in {time.time() - start_time:.2f} seconds")
    graphons = []
    graphon_estimator = estimate_graphon_usvt if graphon_method == "USVT" else sas_batch_process

    # Processing for graphon computation 
    logger.info(f"Creating graphons for {len(class_graphs)} classes using {graphon_method}")
    for i, (label, graphs) in enumerate(class_graphs):
        logger.info(f"Processing class {i+1}/{len(class_graphs)}, label={label}, {len(graphs)} graphs")
        graphon_start_time = time.time()
        align_graphs = []
        max_graphs_per_batch = 50  # Adjust based on memory constraints
        for batch_idx in range(0, len(graphs), max_graphs_per_batch):
            batch_graphs = graphs[batch_idx:batch_idx + max_graphs_per_batch]
            logger.info(f"Processing batch {batch_idx//max_graphs_per_batch + 1}/{(len(graphs)-1)//max_graphs_per_batch + 1} ({len(batch_graphs)} graphs)")
            batch_align_graphs = []
            for adj_matrix in batch_graphs:
                degrees = find_degree(adj_matrix.tolist())
                sorted_adj = sort_adj_matrix_by_degree(adj_matrix.tolist(), degrees)
                padded_adj = pad_matrix(sorted_adj, resolution)
                batch_align_graphs.append(padded_adj)
            align_graphs.extend(batch_align_graphs)
        if len(align_graphs) == 0:
            logger.warning(f"No aligned graphs for class {i+1}, skipping")
            continue
        logger.info(f"Computing {graphon_method} for class {i+1}")
        graphon = graphon_estimator(align_graphs)
        graphons.append((label, graphon))
        logger.info(f"Graphon created for class {i+1} with shape {graphon.shape} in {time.time() - graphon_start_time:.2f} seconds")

    # Check if we have enough graphons
    if len(graphons) < 2:
        logger.error(f"Only have {len(graphons)} graphons, need at least 2 for G-Mixup")
        logger.info("Proceeding to training without augmentation")
        dataset_after_gmixup = dataset_before_gmixup
        train_dataset_aug = train_dataset
    else:
        aug_start_time = time.time()
        num_sample = max(1, int(len(train_dataset) * aug_ratio / aug_num))
        lams = np.random.uniform(low=lam_range[0], high=lam_range[1], size=(aug_num,))
        logger.info(f"Generating {aug_num} sets of mixed graphs with {num_sample} samples each")
        logger.info(f"Lambda values: {lams}")
        new_graph = []
        for i, lam in enumerate(lams):
            logger.info(f"Generating batch {i+1}/{len(lams)} with lambda={lam:.4f}")
            two_graphons = random.sample(graphons, 2)
            new_graph += graphons_generation(two_graphons, la=lam, num_sample=num_sample, standard_size=resolution)
        logger.info(f"Generated {len(new_graph)} new augmented graphs in {time.time() - aug_start_time:.2f} seconds")

        # Add augmented data
        train_dataset_aug = new_graph + train_dataset
        logger.info(f"Updated train dataset size: {len(train_dataset_aug)}")

        logger.info("Processing augmented dataset features")
        dataset_after_gmixup = train_dataset_aug + val_dataset + test_dataset

    # Create dataloaders
    logger.info("Creating dataloaders")
    train_loader, val_loader, test_loader = create_loaders(train_dataset_aug, val_dataset, test_dataset, batch_size)

    # Initialize model based on model_name
    num_features = dataset_after_gmixup[0].x.shape[1]
    logger.info(f"Dataset stats:")
    logger.info(f"Features dimension: {num_features}")
    logger.info(f"Number of classes: {num_classes}")
    logger.info(f"Initializing {model_name} model")
    if model_name == "GIN":
        model = GIN(num_features=num_features, num_classes=num_classes, num_hidden=num_hidden).to(device)
    elif model_name == "GCN":
        model = GCN(num_features=num_features, num_classes=num_classes, num_hidden=num_hidden).to(device)
    else:
        raise ValueError(f"Unknown model: {model_name}")
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=10, verbose=True)

    # Training loop
    train_losses = []
    test_losses = []
    val_losses = []
    val_accs = []
    test_accs = []
    best_val_acc = 0
    best_model = None
    logger.info("="*80)
    logger.info("Beginning training loop")
    logger.info("="*80)
    patience = 20 # For early stopping
    counter = 0
    best_val_loss = float('inf')
    for epoch in range(1, num_epochs+1):
        epoch_start_time = time.time()
        logger.info(f"\nEpoch {epoch}/{num_epochs}")
        logger.info(f"Current learning rate: {optimizer.param_groups[0]['lr']}")
        model, train_loss = train(model, train_loader, optimizer, device, num_classes)
        val_acc, val_loss = test(model, val_loader, device, num_classes)
        test_acc, test_loss = test(model, test_loader, device, num_classes)
        lr_scheduler.step(val_loss) # Update scheduler based on validation loss
        epoch_time = time.time() - epoch_start_time
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        val_losses.append(val_loss)
        test_accs.append(test_acc)
        val_accs.append(val_acc)
        if val_acc > best_val_acc: # Save best model
            best_val_acc = val_acc
            best_model = copy.deepcopy(model)
            torch.save(model.state_dict(), os.path.join(results_dir, f"best_model_{model_name}_{graphon_method}_{dataset_name}.pt"))
            logger.info(f"New best model saved with validation accuracy: {best_val_acc:.4f}")
        logger.info(f'Epoch: {epoch:03d}, Time: {epoch_time:.2f}s, Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}, '
                   f'Test Loss: {test_loss:.6f}, Val Acc: {val_acc:.6f}, Test Acc: {test_acc:.6f}')
        if val_loss < best_val_loss: # Early stopping check
            best_val_loss = val_loss
            counter = 0
        else:
            counter += 1
        if counter >= patience:
            logger.info(f"Early stopping triggered after {epoch} epochs (patience={patience})")
            break

    logger.info("="*80)
    logger.info("Training complete!")
    logger.info("="*80)

    # Evaluate best model
    if best_model is not None:
        logger.info("Evaluating best model")
        best_val_acc, best_val_loss = test(best_model, val_loader, device, num_classes)
        best_test_acc, best_test_loss = test(best_model, test_loader, device, num_classes)
        logger.info(f"Best model performance:")
        logger.info(f"Validation Accuracy: {best_val_acc:.6f}")
        logger.info(f"Test Accuracy: {best_test_acc:.6f}")

    # Create detailed plots
    create_performance_plots(train_losses, val_losses, test_losses, val_accs, test_accs,
                            os.path.join(results_dir, f"{dataset_name}_{model_name}_{graphon_method}_plots.png"))

    # Save metrics as CSV for later analysis
    metrics_df = pd.DataFrame({
        'epoch': list(range(1, len(train_losses) + 1)),
        'train_loss': train_losses,
        'val_loss': val_losses,
        'test_loss': test_losses,
        'val_accuracy': val_accs,
        'test_accuracy': test_accs
    })
    metrics_df.to_csv(os.path.join(results_dir, f"{dataset_name}_{model_name}_{graphon_method}_metrics.csv"), index=False)

    logger.info("="*80)
    logger.info(f"Final test accuracy: {test_accs[-1] * 100:.2f}%")
    if best_model is not None:
        logger.info(f"Best model test accuracy: {best_test_acc * 100:.2f}%")
    logger.info(f"Results saved to {results_dir}")
    logger.info("="*80)

    return {
        'dataset': dataset_name,
        'model': model_name,
        'graphon_method': graphon_method,
        'final_test_acc': test_accs[-1],
        'best_test_acc': best_test_acc if best_model is not None else test_accs[-1],
        'epochs_trained': len(train_losses),
        'augmented_size': len(train_dataset_aug)
    }

def main():
    results_dir = f"./results/gmixup_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    os.makedirs(results_dir, exist_ok=True)

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(results_dir, "gmixup_experiment.log")),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger()
    logger.info("=" * 80)
    logger.info("Starting G-Mixup comprehensive experiment")
    logger.info("=" * 80)

    datasets = ["IMDB-BINARY", "REDDIT-BINARY"]
    models = ["GIN", "GCN"]
    graphon_methods = ["USVT", "SAS"]
    all_results = []

    for dataset_name in datasets:
        for model_name in models:
            for graphon_method in graphon_methods:
                logger.info(f"Starting experiment: {dataset_name}, {model_name}, {graphon_method}")
                try:
                    result = run_experiment(
                        dataset_name=dataset_name,
                        model_name=model_name,
                        graphon_method=graphon_method,
                        data_path="./",
                        num_epochs=200,
                        batch_size=128,
                        learning_rate=0.01,
                        num_hidden=128,
                        lam_range=[0.01, 0.5],
                        aug_ratio=0.3,
                        aug_num=10,
                        seed=42
                    )
                    all_results.append(result)
                    logger.info(f"Experiment completed: {dataset_name}, {model_name}, {graphon_method}")
                    logger.info(f"Test accuracy: {result['best_test_acc']*100:.2f}%")
                except Exception as e:
                    logger.error(f"Error in experiment: {dataset_name}, {model_name}, {graphon_method}")
                    logger.error(str(e))
                    logger.exception("Exception details:")

    if all_results:
        logger.info("Generating comparison plots and tables")
        create_comparison_plots(all_results, os.path.join(results_dir, "comparison_plots"))
        table = create_results_table(all_results, os.path.join(results_dir, "results_table.csv"))
        logger.info("Results summary table:")
        logger.info("\n" + str(table))

        # Generate and save insights
        logger.info("Generating automatic insights from experiment results")
        insights = generate_insights(all_results, os.path.join(results_dir, "experiment_insights.md"))
        logger.info("Key insights from experiments:")
        logger.info("\n" + insights)

        # Create a visualization of key insights
        create_insights_visualization(all_results, os.path.join(results_dir, "insights_visualization.png"))

        logger.info("=" * 80)
        logger.info("Experiment completed. Results saved to:")
        logger.info(results_dir)
        logger.info("=" * 80)


if __name__ == "__main__":
    main() 