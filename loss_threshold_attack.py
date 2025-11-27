"""
Loss-Threshold Based Membership Inference Attack

This module implements a loss-threshold attack that predicts membership
based on the loss values from the victim model. Lower loss typically
indicates membership in the training set.
"""

import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from typing import List, Tuple
import torch.nn.functional as F


class TextDataset(Dataset):
    """Custom dataset for text classification."""

    def __init__(self, texts: List[str], labels: List[int], tokenizer, max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]

        encoding = self.tokenizer(
            text,
            add_special_tokens=True,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'label': torch.tensor(label, dtype=torch.long)
        }


class LossThresholdAttack:
    """
    Implements loss-threshold based membership inference attack.

    The intuition is that models tend to have lower loss on training samples
    (members) compared to non-training samples (non-members).
    """

    def __init__(self, victim_model_path: str, device: str = None):
        """
        Initialize the attack.

        Args:
            victim_model_path: Path to the victim model
            device: Device to use for computation (cuda/cpu)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Loading victim model from {victim_model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(victim_model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(victim_model_path)
        self.model.to(self.device)
        self.model.eval()

        self.threshold = None

    def compute_losses(self, texts: List[str], labels: List[int], batch_size: int = 16) -> np.ndarray:
        """
        Compute per-sample loss values.

        Args:
            texts: List of text samples
            labels: List of true labels
            batch_size: Batch size for inference

        Returns:
            Array of loss values for each sample
        """
        dataset = TextDataset(texts, labels, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        losses = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Computing losses"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels_batch = batch['label'].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels_batch
                )

                # Compute per-sample loss
                logits = outputs.logits
                loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
                batch_losses = loss_fct(logits, labels_batch)

                losses.extend(batch_losses.cpu().numpy())

        return np.array(losses)

    def calibrate_threshold(self,
                          validation_texts: List[str],
                          validation_labels: List[int],
                          ground_truth_membership: List[int],
                          method: str = 'optimal_f1') -> float:
        """
        Calibrate the threshold using validation data.

        Args:
            validation_texts: Validation text samples
            validation_labels: Validation true labels
            ground_truth_membership: Ground truth membership (1=member, 0=non-member)
            method: Method for threshold selection ('optimal_f1', 'median', 'percentile')

        Returns:
            Calibrated threshold value
        """
        print("Calibrating threshold on validation set...")
        losses = self.compute_losses(validation_texts, validation_labels)

        if method == 'optimal_f1':
            # Find threshold that maximizes F1 score
            ground_truth_membership = np.array(ground_truth_membership)

            # Get loss statistics for members and non-members
            member_losses = losses[ground_truth_membership == 1]
            non_member_losses = losses[ground_truth_membership == 0]

            print(f"  Member losses: min={member_losses.min():.4f}, median={np.median(member_losses):.4f}, max={member_losses.max():.4f}")
            print(f"  Non-member losses: min={non_member_losses.min():.4f}, median={np.median(non_member_losses):.4f}, max={non_member_losses.max():.4f}")

            best_f1 = 0
            best_threshold = np.median(losses)  # Default to median
            best_percentile = 50

            # Try different percentiles
            for percentile in range(1, 100):
                threshold = np.percentile(losses, percentile)
                predictions = (losses <= threshold).astype(int)

                # Calculate F1 score
                tp = np.sum((predictions == 1) & (ground_truth_membership == 1))
                fp = np.sum((predictions == 1) & (ground_truth_membership == 0))
                fn = np.sum((predictions == 0) & (ground_truth_membership == 1))

                precision = tp / (tp + fp) if (tp + fp) > 0 else 0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

                if f1 > best_f1:
                    best_f1 = f1
                    best_threshold = threshold
                    best_percentile = percentile

            # If no good threshold found, use a heuristic based on class balance
            if best_f1 == 0:
                print("  Warning: No optimal threshold found with F1 > 0")
                # Use the percentile matching the proportion of members
                member_proportion = np.mean(ground_truth_membership)
                best_percentile = int(member_proportion * 100)
                best_threshold = np.percentile(losses, best_percentile)
                print(f"  Using heuristic: {best_percentile}th percentile (member proportion: {member_proportion:.2%})")

            self.threshold = best_threshold
            print(f"Optimal threshold: {self.threshold:.4f} at {best_percentile}th percentile (F1={best_f1:.4f})")

        elif method == 'median':
            # Use median of member losses
            member_losses = losses[np.array(ground_truth_membership) == 1]
            non_member_losses = losses[np.array(ground_truth_membership) == 0]
            self.threshold = (np.median(member_losses) + np.median(non_member_losses)) / 2
            print(f"Median-based threshold: {self.threshold:.4f}")

        elif method == 'percentile':
            # Use a specific percentile (e.g., 50th)
            self.threshold = np.percentile(losses, 50)
            print(f"Percentile-based threshold: {self.threshold:.4f}")

        return self.threshold

    def predict(self, texts: List[str], labels: List[int], batch_size: int = 16) -> np.ndarray:
        """
        Predict membership for given samples.

        Args:
            texts: List of text samples
            labels: List of true labels
            batch_size: Batch size for inference

        Returns:
            Binary predictions (1=member, 0=non-member)
        """
        if self.threshold is None:
            raise ValueError("Threshold not calibrated. Call calibrate_threshold first.")

        print("Making predictions...")
        losses = self.compute_losses(texts, labels, batch_size)
        predictions = (losses <= self.threshold).astype(int)

        return predictions

    def evaluate(self,
                texts: List[str],
                labels: List[int],
                ground_truth_membership: List[int]) -> dict:
        """
        Evaluate the attack performance.

        Args:
            texts: Text samples
            labels: True labels
            ground_truth_membership: Ground truth membership

        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(texts, labels)
        ground_truth = np.array(ground_truth_membership)

        tp = np.sum((predictions == 1) & (ground_truth == 1))
        fp = np.sum((predictions == 1) & (ground_truth == 0))
        tn = np.sum((predictions == 0) & (ground_truth == 0))
        fn = np.sum((predictions == 0) & (ground_truth == 1))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
        accuracy = (tp + tn) / len(predictions)

        metrics = {
            'precision': precision,
            'recall': recall,
            'f1': f1,
            'accuracy': accuracy,
            'tp': tp,
            'fp': fp,
            'tn': tn,
            'fn': fn
        }

        return metrics


if __name__ == "__main__":
    # Example usage
    print("Loss-Threshold Attack - Standalone Test")

    # Load validation data
    print("\nLoading validation data...")
    val_df = pd.read_csv('validation_samples.csv')

    # Load ground truth membership
    membership_dict = {}
    with open('validation_results.txt', 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                idx, member = int(parts[0]), int(parts[1])
                membership_dict[idx] = member

    ground_truth = [membership_dict[i] for i in range(len(val_df))]

    # Initialize attack
    attack = LossThresholdAttack('victim_model_distilbert_agnews')

    # Calibrate threshold
    attack.calibrate_threshold(
        val_df['text'].tolist(),
        val_df['label'].tolist(),
        ground_truth,
        method='optimal_f1'
    )

    # Evaluate
    metrics = attack.evaluate(
        val_df['text'].tolist(),
        val_df['label'].tolist(),
        ground_truth
    )

    print("\nValidation Results:")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1 Score: {metrics['f1']:.4f}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")