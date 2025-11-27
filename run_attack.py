#!/usr/bin/env python3
"""
Main script to run membership inference attacks and generate predictions.

This script:
1. Loads the victim model and evaluation data
2. Optionally trains shadow models (can be skipped if using loss-threshold only)
3. Calibrates attack thresholds using validation data
4. Generates predictions for the evaluation set
5. Saves results to mia_lm_results.txt
"""

import argparse
import pandas as pd
import numpy as np
from pathlib import Path
import sys

from loss_threshold_attack import LossThresholdAttack
from ensemble_attack import EnsembleAttack
from shadow_model_attack import ShadowModelAttack


def load_validation_data(validation_csv: str, validation_results: str):
    """
    Load validation data and ground truth membership labels.

    Args:
        validation_csv: Path to validation samples CSV
        validation_results: Path to validation results txt

    Returns:
        (texts, labels, membership) tuple
    """
    print(f"Loading validation data from {validation_csv}")
    val_df = pd.read_csv(validation_csv)

    print(f"Loading ground truth from {validation_results}")
    membership_dict = {}
    with open(validation_results, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                idx, member = int(parts[0]), int(parts[1])
                membership_dict[idx] = member

    ground_truth = [membership_dict.get(i, 0) for i in range(len(val_df))]

    return val_df['text'].tolist(), val_df['label'].tolist(), ground_truth


def save_predictions(predictions: np.ndarray, output_file: str):
    """
    Save predictions in the required format.

    Args:
        predictions: Array of binary predictions
        output_file: Path to output file
    """
    print(f"\nSaving predictions to {output_file}")
    with open(output_file, 'w') as f:
        for idx, pred in enumerate(predictions):
            f.write(f"{idx} {pred}\n")
    print(f"Predictions saved successfully ({len(predictions)} samples)")


def run_loss_threshold_attack(args):
    """
    Run loss-threshold based attack.

    Args:
        args: Command line arguments
    """
    print("\n" + "="*70)
    print("Running Loss-Threshold Attack")
    print("="*70)

    # Load validation data
    val_texts, val_labels, val_membership = load_validation_data(
        args.validation_csv, args.validation_results
    )

    # Initialize attack
    attack = LossThresholdAttack(args.victim_model)

    # Calibrate threshold
    attack.calibrate_threshold(
        val_texts, val_labels, val_membership,
        method='optimal_f1'
    )

    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    metrics = attack.evaluate(val_texts, val_labels, val_membership)
    print(f"\nValidation Performance:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1 Score: {metrics['f1']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")

    # Load evaluation data
    print(f"\nLoading evaluation data from {args.eval_csv}")
    eval_df = pd.read_csv(args.eval_csv)
    eval_texts = eval_df['text'].tolist()
    eval_labels = eval_df['label'].tolist()

    # Make predictions
    predictions = attack.predict(eval_texts, eval_labels, batch_size=args.batch_size)

    # Save results
    save_predictions(predictions, args.output)

    return predictions, metrics


def run_ensemble_attack(args):
    """
    Run ensemble attack combining multiple strategies.

    Args:
        args: Command line arguments
    """
    print("\n" + "="*70)
    print("Running Ensemble Attack")
    print("="*70)

    # Load validation data
    val_texts, val_labels, val_membership = load_validation_data(
        args.validation_csv, args.validation_results
    )

    # Initialize attack
    attack = EnsembleAttack(args.victim_model)

    # Calibrate thresholds
    attack.calibrate_thresholds(val_texts, val_labels, val_membership)

    # Evaluate on validation set with different methods
    print("\nEvaluating different ensemble methods on validation set...")
    best_method = 'weighted'
    best_f1 = 0

    for method in ['loss_only', 'voting', 'weighted']:
        metrics = attack.evaluate(val_texts, val_labels, val_membership, method=method)
        print(f"\n{method.upper()} method:")
        print(f"  Precision: {metrics['precision']:.4f}")
        print(f"  Recall: {metrics['recall']:.4f}")
        print(f"  F1 Score: {metrics['f1']:.4f}")
        print(f"  Accuracy: {metrics['accuracy']:.4f}")

        if metrics['f1'] > best_f1:
            best_f1 = metrics['f1']
            best_method = method

    print(f"\nBest method: {best_method} (F1={best_f1:.4f})")

    # Load evaluation data
    print(f"\nLoading evaluation data from {args.eval_csv}")
    eval_df = pd.read_csv(args.eval_csv)
    eval_texts = eval_df['text'].tolist()
    eval_labels = eval_df['label'].tolist()

    # Make predictions using best method
    predictions = attack.predict(
        eval_texts, eval_labels,
        batch_size=args.batch_size,
        method=best_method
    )

    # Save results
    save_predictions(predictions, args.output)

    return predictions, {'best_method': best_method, 'f1': best_f1}


def run_shadow_model_attack(args):
    """
    Run shadow model based attack.

    Args:
        args: Command line arguments
    """
    print("\n" + "="*70)
    print("Running Shadow Model Attack")
    print("="*70)

    # Initialize attack
    attack = ShadowModelAttack(
        args.victim_model,
        num_shadow_models=args.num_shadow_models
    )

    # Train or load shadow models
    if args.train_shadow_models:
        print("\nTraining shadow models (this may take a while)...")
        attack.train_shadow_models(
            args.shadow_pool,
            shadow_model_dir=args.shadow_model_dir,
            train_size=args.shadow_train_size,
            epochs=args.shadow_epochs,
            learning_rate=args.shadow_lr
        )
    else:
        print("\nLoading pre-trained shadow models...")
        attack.load_shadow_models(args.shadow_model_dir)

    # Prepare attack training data
    X, y = attack.prepare_attack_training_data(args.shadow_pool)

    # Train attack classifier
    attack.train_attack_classifier(X, y, classifier_type=args.attack_classifier)

    # Load validation data
    val_texts, val_labels, val_membership = load_validation_data(
        args.validation_csv, args.validation_results
    )

    # Evaluate on validation set
    print("\nEvaluating on validation set...")
    metrics = attack.evaluate(val_texts, val_labels, val_membership)
    print(f"\nValidation Performance:")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall: {metrics['recall']:.4f}")
    print(f"  F1 Score: {metrics['f1']:.4f}")
    print(f"  Accuracy: {metrics['accuracy']:.4f}")

    # Load evaluation data
    print(f"\nLoading evaluation data from {args.eval_csv}")
    eval_df = pd.read_csv(args.eval_csv)
    eval_texts = eval_df['text'].tolist()
    eval_labels = eval_df['label'].tolist()

    # Make predictions
    predictions = attack.predict(eval_texts, eval_labels, batch_size=args.batch_size)

    # Save results
    save_predictions(predictions, args.output)

    return predictions, metrics


def main():
    parser = argparse.ArgumentParser(
        description='Run membership inference attacks on text classification model'
    )

    # Attack method selection
    parser.add_argument(
        '--method',
        type=str,
        default='ensemble',
        choices=['loss', 'ensemble', 'shadow'],
        help='Attack method to use (default: ensemble)'
    )

    # Model and data paths
    parser.add_argument(
        '--victim-model',
        type=str,
        default='victim_model_distilbert_agnews',
        help='Path to victim model directory'
    )
    parser.add_argument(
        '--validation-csv',
        type=str,
        default='validation_samples.csv',
        help='Path to validation samples CSV'
    )
    parser.add_argument(
        '--validation-results',
        type=str,
        default='validation_results.txt',
        help='Path to validation results (ground truth)'
    )
    parser.add_argument(
        '--eval-csv',
        type=str,
        default='sampled.csv',
        help='Path to evaluation data CSV'
    )
    parser.add_argument(
        '--shadow-pool',
        type=str,
        default='sampled.csv',
        help='Path to shadow pool CSV (for shadow model attack)'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='mia_lm_results.txt',
        help='Output file for predictions'
    )

    # General parameters
    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size for inference (default: 32)'
    )

    # Shadow model attack parameters
    parser.add_argument(
        '--num-shadow-models',
        type=int,
        default=3,
        help='Number of shadow models to train (default: 3)'
    )
    parser.add_argument(
        '--train-shadow-models',
        action='store_true',
        help='Train shadow models from scratch (default: load pre-trained)'
    )
    parser.add_argument(
        '--shadow-model-dir',
        type=str,
        default='shadow_models',
        help='Directory for shadow models'
    )
    parser.add_argument(
        '--shadow-train-size',
        type=int,
        default=2000,
        help='Training size for each shadow model (default: 2000)'
    )
    parser.add_argument(
        '--shadow-epochs',
        type=int,
        default=3,
        help='Training epochs for shadow models (default: 3)'
    )
    parser.add_argument(
        '--shadow-lr',
        type=float,
        default=2e-5,
        help='Learning rate for shadow models (default: 2e-5)'
    )
    parser.add_argument(
        '--attack-classifier',
        type=str,
        default='random_forest',
        choices=['random_forest', 'logistic_regression'],
        help='Attack classifier type (default: random_forest)'
    )

    args = parser.parse_args()

    # Verify input files exist
    for file_path in [args.victim_model, args.validation_csv,
                     args.validation_results, args.eval_csv]:
        if not Path(file_path).exists():
            print(f"Error: File not found: {file_path}")
            sys.exit(1)

    # Run selected attack method
    if args.method == 'loss':
        predictions, metrics = run_loss_threshold_attack(args)
    elif args.method == 'ensemble':
        predictions, metrics = run_ensemble_attack(args)
    elif args.method == 'shadow':
        predictions, metrics = run_shadow_model_attack(args)

    print("\n" + "="*70)
    print("Attack completed successfully!")
    print("="*70)
    print(f"\nPredictions saved to: {args.output}")
    print(f"Total samples: {len(predictions)}")
    print(f"Predicted members: {np.sum(predictions)}")
    print(f"Predicted non-members: {len(predictions) - np.sum(predictions)}")


if __name__ == "__main__":
    main()