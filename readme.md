# Hybrid Optimizer for Intrusion Detection

This project implements a hybrid optimization algorithm, combining the Flower Pollination Algorithm (FPA) and the Cheetah Optimization Algorithm (COA), to train a neural network for network intrusion detection.

## Project Structure

- `main.py`: The main script to run the experiment. It handles the overall workflow.
- `model_architecture.py`: Defines the PyTorch neural network model structure.
- `preprocessing_and_model_training.py`: Contains functions for loading, cleaning, and preprocessing the dataset.
- `smo_optimizer.py`: Implements the hybrid FPA-COA optimization algorithm.
- `UNR-IDD.csv`: The dataset file (you must provide this).

## Requirements

You need to have Python installed, along with the following libraries:
- `torch`
- `pandas`
- `scikit-learn`
- `imblearn` (for SMOTETomek)
- `numpy`
- `scipy`

Install them using pip:
```bash
pip install torch pandas scikit-learn imbalanced-learn numpy scipy