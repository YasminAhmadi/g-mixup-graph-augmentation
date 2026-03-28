# G-Mixup for Graph Classification

This project implements G-Mixup for graph data augmentation and classification using Graph Neural Networks.

## Project Structure

```
student_name/
|
|— src/                      # Source code for the project
|   |— data_processing/      # Scripts for data loading and preprocessing
|   |— models/               # Scripts for model definition and training
|   |— evaluation/           # Scripts for evaluation and metrics
|   |— utils/                # Helper functions or utilities
|
|— notebooks/                # Jupyter notebooks for exploration and prototyping
|
|— data/                     # Folder for datasets
|   |— raw/                  # Raw data files
|   |— processed/            # Processed/cleaned data files
|
|— results/                  # Results of experiments
|
|— tests/                    # Test scripts for validating code
|
|— requirements.txt          # List of dependencies
|— README.md                 # Instructions about the project
|— .gitignore                # To exclude unnecessary files
```

## How to Run

1. Install the dependencies:
```
pip install -r requirements.txt
```

2. Run the main experiment:
```
python src/models/train.py
```

3. Evaluate model performance:
```
python src/evaluation/evaluate.py
``` 