import numpy as np
import torch
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import os

# Calculate node degrees in an adjacency matrix
def find_degree(adj_matrix):
    n = len(adj_matrix)
    degree = [0] * n
    for i in range(n):
        row_sum = sum(adj_matrix[i])
        col_sum = sum(adj_matrix[j][i] for j in range(n))
        degree[i] = (row_sum + col_sum) // 2
    return degree

# Pad or truncate adjacency matrix to the given size
def pad_matrix(adj_matrix, size):
    if isinstance(adj_matrix, list):
        adj_matrix = np.array(adj_matrix)

    orig_size = adj_matrix.shape[0]
    result_matrix = np.zeros((size, size))
    copy_size = min(orig_size, size)
    result_matrix[:copy_size, :copy_size] = adj_matrix[:copy_size, :copy_size]

    if isinstance(adj_matrix, list):
        return result_matrix.tolist()
    else:
        return result_matrix

# Sort adjacency matrix by node degree in descending order
def sort_adj_matrix_by_degree(adj_matrix, degree):
    if isinstance(adj_matrix, list):
        adj_matrix = np.array(adj_matrix)

    if isinstance(degree, list):
        degree = np.array(degree)

    sorted_indices = np.argsort(-degree)
    n = adj_matrix.shape[0]
    sorted_matrix = np.zeros((n, n))

    for i in range(n):
        for j in range(n):
            sorted_matrix[i, j] = adj_matrix[sorted_indices[i], sorted_indices[j]]

    if isinstance(adj_matrix, list):
        return sorted_matrix.tolist()
    else:
        return sorted_matrix

# Get median number of nodes in a list of graphs
def median_graphs(graphs_list):
    num_total_nodes = []
    for g in graphs_list:
        num_total_nodes.append(g.num_nodes)
    median_num_nodes = np.median(num_total_nodes)
    reso = int(median_num_nodes)
    return reso

# Create detailed performance plots
def create_performance_plots(train_losses, val_losses, test_losses, val_accs, test_accs, save_path):
    plt.figure(figsize=(20, 15))

    # Plot 1: Training curves
    plt.subplot(3, 2, 1)
    plt.plot(train_losses, 'b-', label='Train Loss')
    plt.plot(val_losses, 'r-', label='Validation Loss')
    plt.plot(test_losses, 'g-', label='Test Loss')
    plt.title('Loss Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)

    # Plot 2: Accuracy curves
    plt.subplot(3, 2, 2)
    plt.plot(val_accs, 'r-', label='Validation Accuracy')
    plt.plot(test_accs, 'g-', label='Test Accuracy')
    plt.title('Accuracy Curves')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    # Plot 3: Detailed train loss
    plt.subplot(3, 2, 3)
    plt.plot(train_losses, 'b-')
    plt.title('Training Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    # Plot 4: Detailed validation loss
    plt.subplot(3, 2, 4)
    plt.plot(val_losses, 'r-')
    plt.title('Validation Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    # Plot 5: Detailed test loss
    plt.subplot(3, 2, 5)
    plt.plot(test_losses, 'g-')
    plt.title('Test Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.grid(True)

    # Plot 6: Validation vs Test accuracy
    plt.subplot(3, 2, 6)
    epochs = list(range(1, len(val_accs) + 1))
    plt.scatter(epochs, val_accs, color='red', label='Validation Accuracy', alpha=0.7)
    plt.scatter(epochs, test_accs, color='green', label='Test Accuracy', alpha=0.7)
    plt.title('Validation vs Test Accuracy')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

# Create comparison plots across different experiments
def create_comparison_plots(results, save_dir):
    os.makedirs(save_dir, exist_ok=True)

    dataset_results = {}
    for result in results:
        dataset = result['dataset']
        if dataset not in dataset_results:
            dataset_results[dataset] = []
        dataset_results[dataset].append(result)

    for dataset, results_list in dataset_results.items():
        df = pd.DataFrame(results_list)

        # 1. Model and Graphon Method comparison (bar chart)
        plt.figure(figsize=(12, 8))
        ax = sns.barplot(x='model', y='best_test_acc', hue='graphon_method', data=df)
        plt.title(f'Test Accuracy by Model and Graphon Method on {dataset}')
        plt.ylabel('Test Accuracy')
        plt.xlabel('Model')
        for i, bars in enumerate(ax.containers):
            ax.bar_label(bars, fmt='%.4f', padding=3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{dataset}_model_graphon_comparison.png'), dpi=300)
        plt.close()

        # 2. Heatmap of test accuracies
        plt.figure(figsize=(10, 8))
        pivot_table = df.pivot_table(values='best_test_acc', index='model', columns='graphon_method')
        sns.heatmap(pivot_table, annot=True, cmap='viridis', fmt='.4f')
        plt.title(f'Test Accuracy Heatmap on {dataset}')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'{dataset}_accuracy_heatmap.png'), dpi=300)
        plt.close()

    if len(dataset_results) > 1:
        all_df = pd.DataFrame(results)

        # 3. Compare model performance across datasets
        plt.figure(figsize=(14, 8))
        ax = sns.barplot(x='dataset', y='best_test_acc', hue='model', data=all_df)
        plt.title('Model Performance Comparison Across Datasets')
        plt.ylabel('Test Accuracy')
        plt.xlabel('Dataset')
        for i, bars in enumerate(ax.containers):
            ax.bar_label(bars, fmt='%.4f', padding=3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'cross_dataset_model_comparison.png'), dpi=300)
        plt.close()

        # 4. Compare graphon methods across datasets
        plt.figure(figsize=(14, 8))
        ax = sns.barplot(x='dataset', y='best_test_acc', hue='graphon_method', data=all_df)
        plt.title('Graphon Method Comparison Across Datasets')
        plt.ylabel('Test Accuracy')
        plt.xlabel('Dataset')
        for i, bars in enumerate(ax.containers):
            ax.bar_label(bars, fmt='%.4f', padding=3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'cross_dataset_graphon_comparison.png'), dpi=300)
        plt.close()

# Create a results table as CSV and return a formatted string
def create_results_table(results, save_path):
    df = pd.DataFrame(results)
    df.to_csv(save_path, index=False)
    accuracy_table = df.pivot_table(
        values='best_test_acc',
        index=['dataset', 'model'],
        columns=['graphon_method'],
        aggfunc='mean'
    )
    formatted_table = accuracy_table.applymap(lambda x: f"{x*100:.2f}%")

    return formatted_table

# Create a visualization of key insights from the experiments
def create_insights_visualization(results, save_path):
    df = pd.DataFrame(results)
    fig, axes = plt.subplots(2, 2, figsize=(20, 16))

    # 1. Overall Method and Model Performance (top left)
    model_method_perf = df.pivot_table(
        values='best_test_acc',
        index='model',
        columns='graphon_method',
        aggfunc='mean'
    )
    ax = axes[0, 0]
    sns.heatmap(model_method_perf, annot=True, cmap='viridis', fmt='.4f', ax=ax, cbar=True)
    ax.set_title('Overall Performance by Model and Graphon Method', fontsize=16)

    # 2. Dataset performance comparison (top right)
    dataset_perf = df.pivot_table(
        values='best_test_acc',
        index='dataset',
        aggfunc=['mean', 'std', 'min', 'max']
    )
    ax = axes[0, 1]
    dataset_perf['mean'].plot(kind='bar', yerr=dataset_perf['std'], ax=ax, color='skyblue',
                             error_kw={'capsize': 5, 'ecolor': 'red'})
    ax.set_title('Dataset Performance (with std. deviation)', fontsize=16)
    ax.set_ylabel('Accuracy')
    for i, dataset in enumerate(dataset_perf.index):
        min_val = dataset_perf.loc[dataset, 'min'][0]
        max_val = dataset_perf.loc[dataset, 'max'][0]
        ax.plot([i, i], [min_val, max_val], 'k-', alpha=0.5)
        ax.plot([i-0.1, i+0.1], [min_val, min_val], 'k-', alpha=0.5)
        ax.plot([i-0.1, i+0.1], [max_val, max_val], 'k-', alpha=0.5)

    # 3. Performance difference between graphon methods (bottom left)
    method_diff = df.pivot_table(
        values='best_test_acc',
        index=['dataset', 'model'],
        columns='graphon_method'
    )
    method_diff['difference'] = method_diff['USVT'] - method_diff['SAS']
    ax = axes[1, 0]
    method_diff['difference'].reset_index().pivot(index='dataset', columns='model', values='difference').plot(
        kind='bar', ax=ax, color=['forestgreen', 'darkred'])
    ax.set_title('Performance Difference: USVT vs SAS', fontsize=16)
    ax.set_ylabel('Accuracy Difference (USVT - SAS)')
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax.legend(title='Model')
    for container in ax.containers:
        ax.bar_label(container, fmt='%.4f')

    # 4. Best configuration for each dataset (bottom right)
    best_configs = df.loc[df.groupby('dataset')['best_test_acc'].idxmax()]
    ax = axes[1, 1]
    x_pos = np.arange(len(best_configs))
    width = 0.35
    bars = ax.bar(x_pos, best_configs['best_test_acc'], width=width,
             color=['lightblue', 'lightgreen'])
    ax.set_xticks(x_pos)
    ax.set_xticklabels(best_configs['dataset'])
    for i, (_, row) in enumerate(best_configs.iterrows()):
        config_text = f"{row['model']}\n{row['graphon_method']}"
        ax.text(i, row['best_test_acc']/2, config_text, ha='center', va='center',
                color='black', fontweight='bold')
        ax.text(i, row['best_test_acc'] + 0.01, f"{row['best_test_acc']:.4f}",
                ha='center', va='bottom')
    ax.set_title('Best Configuration for Each Dataset', fontsize=16)
    ax.set_ylabel('Accuracy')
    ax.set_ylim(0, best_configs['best_test_acc'].max() + 0.05)
    plt.suptitle('G-Mixup Experiment: Key Insights', fontsize=20, y=0.98)
    overall_best = df.loc[df['best_test_acc'].idxmax()]
    overall_avg = df['best_test_acc'].mean()
    recommendation_text = (
        f"Overall Best: {overall_best['model']} + {overall_best['graphon_method']} on {overall_best['dataset']} ({overall_best['best_test_acc']:.4f})\n"
        f"Average Accuracy: {overall_avg:.4f}"
    )
    fig.text(0.5, 0.02, recommendation_text, fontsize=14, ha='center',
             bbox=dict(facecolor='white', alpha=0.8, boxstyle='round,pad=0.5'))
    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

# Generate automatic insights from experimental results
def generate_insights(results, save_path):
    if not results:
        return "No results available for analysis."

    df = pd.DataFrame(results)
    insights = []
    insights.append("# Automatic G-Mixup Experiment Insights\n")

    # Overall insights
    best_overall = df.loc[df['best_test_acc'].idxmax()]
    worst_overall = df.loc[df['best_test_acc'].idxmin()]
    avg_accuracy = df['best_test_acc'].mean() * 100

    insights.append("## Overall Performance\n")
    insights.append(f"- **Average accuracy across all experiments**: {avg_accuracy:.2f}%")
    insights.append(f"- **Best performing configuration**: {best_overall['model']} with {best_overall['graphon_method']} on {best_overall['dataset']} ({best_overall['best_test_acc']*100:.2f}%)")
    insights.append(f"- **Worst performing configuration**: {worst_overall['model']} with {worst_overall['graphon_method']} on {worst_overall['dataset']} ({worst_overall['best_test_acc']*100:.2f}%)")

    # Dataset-specific insights
    insights.append("\n## Dataset Comparisons\n")
    dataset_groups = df.groupby('dataset')
    for dataset, group in dataset_groups:
        avg_dataset_acc = group['best_test_acc'].mean() * 100
        best_config = group.loc[group['best_test_acc'].idxmax()]

        insights.append(f"### {dataset}\n")
        insights.append(f"- **Average accuracy**: {avg_dataset_acc:.2f}%")
        insights.append(f"- **Best configuration**: {best_config['model']} with {best_config['graphon_method']} ({best_config['best_test_acc']*100:.2f}%)")

        # Difference between graphon methods for this dataset
        usvt_avg = group[group['graphon_method'] == 'USVT']['best_test_acc'].mean() * 100
        sas_avg = group[group['graphon_method'] == 'SAS']['best_test_acc'].mean() * 100
        method_diff = abs(usvt_avg - sas_avg)
        better_method = "USVT" if usvt_avg > sas_avg else "SAS"

        insights.append(f"- **Graphon method comparison**: {better_method} performs better by {method_diff:.2f}% on average")

        # Model comparison for this dataset
        model_comparison = group.pivot_table(values='best_test_acc', index='model', aggfunc='mean')
        best_model = model_comparison.idxmax()[0]
        model_diff = abs(model_comparison.max()[0] - model_comparison.min()[0]) * 100

        insights.append(f"- **Model comparison**: {best_model} performs better by {model_diff:.2f}% on average")

    # Model-specific insights
    insights.append("\n## Model Comparisons\n")
    model_groups = df.groupby('model')
    for model, group in model_groups:
        avg_model_acc = group['best_test_acc'].mean() * 100
        best_dataset = group.loc[group['best_test_acc'].idxmax()]

        insights.append(f"### {model}\n")
        insights.append(f"- **Average accuracy**: {avg_model_acc:.2f}%")
        insights.append(f"- **Best performance**: on {best_dataset['dataset']} with {best_dataset['graphon_method']} ({best_dataset['best_test_acc']*100:.2f}%)")

        # Does this model prefer a particular graphon method?
        method_comparison = group.pivot_table(values='best_test_acc', index='graphon_method', aggfunc='mean')
        preferred_method = method_comparison.idxmax()[0]
        method_diff = abs(method_comparison.max()[0] - method_comparison.min()[0]) * 100

        if method_diff > 1.0:  # Only mention if difference is notable
            insights.append(f"- **Preferred graphon method**: {preferred_method} (better by {method_diff:.2f}%)")
        else:
            insights.append(f"- **Graphon method impact**: Minimal difference between methods ({method_diff:.2f}%)")

    # Graphon method insights
    insights.append("\n## Graphon Method Comparisons\n")
    method_groups = df.groupby('graphon_method')
    for method, group in method_groups:
        avg_method_acc = group['best_test_acc'].mean() * 100
        best_config = group.loc[group['best_test_acc'].idxmax()]

        insights.append(f"### {method}\n")
        insights.append(f"- **Average accuracy**: {avg_method_acc:.2f}%")
        insights.append(f"- **Best configuration**: with {best_config['model']} on {best_config['dataset']} ({best_config['best_test_acc']*100:.2f}%)")

        # Dataset performance variation
        dataset_variation = group.pivot_table(values='best_test_acc', index='dataset', aggfunc=['mean', 'std'])
        dataset_with_highest_var = dataset_variation['std'].idxmax()[0]
        highest_var = dataset_variation['std'].max()[0] * 100

        insights.append(f"- **Performance stability**: Most variable on {dataset_with_highest_var} (±{highest_var:.2f}%)")

    # Convergence and training dynamics
    avg_epochs = df['epochs_trained'].mean()
    min_epochs = df['epochs_trained'].min()
    max_epochs = df['epochs_trained'].max()

    insights.append("\n## Training Dynamics\n")
    insights.append(f"- **Average training epochs**: {avg_epochs:.1f}")
    insights.append(f"- **Convergence range**: {min_epochs} to {max_epochs} epochs")

    # Configuration requiring most epochs
    slowest_conv = df.loc[df['epochs_trained'].idxmax()]
    insights.append(f"- **Slowest convergence**: {slowest_conv['model']} with {slowest_conv['graphon_method']} on {slowest_conv['dataset']} ({int(slowest_conv['epochs_trained'])} epochs)")

    # Configuration requiring fewest epochs
    fastest_conv = df.loc[df['epochs_trained'].idxmin()]
    insights.append(f"- **Fastest convergence**: {fastest_conv['model']} with {fastest_conv['graphon_method']} on {fastest_conv['dataset']} ({int(fastest_conv['epochs_trained'])} epochs)")

    # Summary and recommendations
    insights.append("\n## Summary and Recommendations\n")

    # Best overall model
    model_perf = df.pivot_table(values='best_test_acc', index='model', aggfunc='mean')
    best_model_overall = model_perf.idxmax()[0]
    model_diff = abs(model_perf.max()[0] - model_perf.min()[0]) * 100

    if model_diff > 2.0:
        insights.append(f"- **Recommended model**: {best_model_overall} (better by {model_diff:.2f}% on average)")
    else:
        insights.append(f"- **Model selection**: Both models perform similarly (difference of {model_diff:.2f}%)")

    # Best overall graphon method
    method_perf = df.pivot_table(values='best_test_acc', index='graphon_method', aggfunc='mean')
    best_method_overall = method_perf.idxmax()[0]
    method_diff = abs(method_perf.max()[0] - method_perf.min()[0]) * 100

    if method_diff > 2.0:
        insights.append(f"- **Recommended graphon method**: {best_method_overall} (better by {method_diff:.2f}% on average)")
    else:
        insights.append(f"- **Graphon method selection**: Both methods perform similarly (difference of {method_diff:.2f}%)")

    # Dataset-specific recommendations
    insights.append("- **Dataset-specific recommendations**:")
    for dataset, group in dataset_groups:
        best_config = group.loc[group['best_test_acc'].idxmax()]
        insights.append(f"  - For {dataset}: Use {best_config['model']} with {best_config['graphon_method']} ({best_config['best_test_acc']*100:.2f}%)")

    with open(save_path, 'w') as f:
        f.write('\n'.join(insights))
    return '\n'.join(insights)

def plot_csv_files(csv_file):
    df = pd.read_csv(csv_file)
    plt.figure(figsize=(16, 8))
    sns.set_style("whitegrid")
    plt.subplot(1, 2, 1)
    plt.plot(df['epoch'], df['train_loss'], 'b-', label='Train Loss')
    plt.plot(df['epoch'], df['val_loss'], 'r-', label='Validation Loss')
    plt.plot(df['epoch'], df['test_loss'], 'g-', label='Test Loss')
    plt.title(f'Loss Curves - {csv_file.split("/")[-1].split(".")[0]}')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.subplot(1, 2, 2)
    plt.plot(df['epoch'], df['val_accuracy'], 'r-', label='Validation Accuracy')
    plt.plot(df['epoch'], df['test_accuracy'], 'g-', label='Test Accuracy')
    plt.title(f'Accuracy Curves - {csv_file.split("/")[-1].split(".")[0]}')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend(loc='upper right')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f'{csv_file.split("/")[-1].split(".")[0]}_plots.png', dpi=300)
    plt.close() 