"""
Ensemble Membership Inference Attack

Combines multiple attack strategies to improve overall performance.
Uses voting or weighted combination of:
1. Loss-threshold attack
2. Confidence-based attack
3. Entropy-based attack
"""

import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm
from typing import List, Tuple
from sklearn.metrics import f1_score, precision_score, recall_score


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


class EnsembleAttack:
    """
    Ensemble attack combining multiple membership inference strategies.
    """

    def __init__(self, victim_model_path: str, device: str = None):
        """
        Initialize the ensemble attack.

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

        # Thresholds for different attack strategies
        self.loss_threshold = None
        self.confidence_threshold = None
        self.entropy_threshold = None

        # Weights for ensemble
        self.weights = {'loss': 0.4, 'confidence': 0.3, 'entropy': 0.3}

    def compute_attack_scores(self, texts: List[str], labels: List[int],
                            batch_size: int = 16) -> dict:
        """
        Compute scores for all attack strategies.

        Args:
            texts: List of text samples
            labels: List of true labels
            batch_size: Batch size for inference

        Returns:
            Dictionary with scores for each attack strategy
        """
        dataset = TextDataset(texts, labels, self.tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        losses = []
        confidences = []
        entropies = []
        correctness = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Computing attack scores"):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels_batch = batch['label'].to(self.device)

                outputs = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels_batch
                )

                # Loss
                logits = outputs.logits
                loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
                batch_losses = loss_fct(logits, labels_batch)
                losses.extend(batch_losses.cpu().numpy())

                # Probabilities
                probs = torch.nn.functional.softmax(logits, dim=-1)

                # Confidence (max probability)
                max_conf, predictions = torch.max(probs, dim=-1)
                confidences.extend(max_conf.cpu().numpy())

                # Entropy
                entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)
                entropies.extend(entropy.cpu().numpy())

                # Correctness
                correct = (predictions == labels_batch).float()
                correctness.extend(correct.cpu().numpy())

        return {
            'loss': np.array(losses),
            'confidence': np.array(confidences),
            'entropy': np.array(entropies),
            'correctness': np.array(correctness)
        }

    def calibrate_thresholds(self,
                           validation_texts: List[str],
                           validation_labels: List[int],
                           ground_truth_membership: List[int]) -> dict:
        """
        Calibrate thresholds for each attack strategy using validation data.

        Args:
            validation_texts: Validation text samples
            validation_labels: Validation true labels
            ground_truth_membership: Ground truth membership (1=member, 0=non-member)

        Returns:
            Dictionary of calibrated thresholds
        """
        print("Calibrating thresholds on validation set...")
        scores = self.compute_attack_scores(validation_texts, validation_labels)
        ground_truth = np.array(ground_truth_membership)

        # Print diagnostics
        member_proportion = np.mean(ground_truth)
        print(f"  Validation set: {len(ground_truth)} samples ({member_proportion:.2%} members)")

        # Calibrate loss threshold (lower loss = member)
        best_f1_loss = 0
        best_perc_loss = 20  # Default to 20th percentile
        for percentile in range(1, 100):
            threshold = np.percentile(scores['loss'], percentile)
            predictions = (scores['loss'] <= threshold).astype(int)
            f1 = f1_score(ground_truth, predictions, zero_division=0)
            if f1 > best_f1_loss:
                best_f1_loss = f1
                self.loss_threshold = threshold
                best_perc_loss = percentile

        # Fallback if no good threshold found
        if best_f1_loss == 0 or self.loss_threshold is None:
            best_perc_loss = int(member_proportion * 100)
            self.loss_threshold = np.percentile(scores['loss'], best_perc_loss)
            print(f"  Warning: Using fallback loss threshold at {best_perc_loss}th percentile")

        # Calibrate confidence threshold (higher confidence = member)
        best_f1_conf = 0
        best_perc_conf = 80  # Default to 80th percentile
        for percentile in range(1, 100):
            threshold = np.percentile(scores['confidence'], percentile)
            predictions = (scores['confidence'] >= threshold).astype(int)
            f1 = f1_score(ground_truth, predictions, zero_division=0)
            if f1 > best_f1_conf:
                best_f1_conf = f1
                self.confidence_threshold = threshold
                best_perc_conf = percentile

        # Fallback
        if best_f1_conf == 0 or self.confidence_threshold is None:
            best_perc_conf = 100 - int(member_proportion * 100)
            self.confidence_threshold = np.percentile(scores['confidence'], best_perc_conf)
            print(f"  Warning: Using fallback confidence threshold at {best_perc_conf}th percentile")

        # Calibrate entropy threshold (lower entropy = member)
        best_f1_entropy = 0
        best_perc_ent = 20  # Default to 20th percentile
        for percentile in range(1, 100):
            threshold = np.percentile(scores['entropy'], percentile)
            predictions = (scores['entropy'] <= threshold).astype(int)
            f1 = f1_score(ground_truth, predictions, zero_division=0)
            if f1 > best_f1_entropy:
                best_f1_entropy = f1
                self.entropy_threshold = threshold
                best_perc_ent = percentile

        # Fallback
        if best_f1_entropy == 0 or self.entropy_threshold is None:
            best_perc_ent = int(member_proportion * 100)
            self.entropy_threshold = np.percentile(scores['entropy'], best_perc_ent)
            print(f"  Warning: Using fallback entropy threshold at {best_perc_ent}th percentile")

        print(f"\nCalibrated thresholds:")
        print(f"  Loss: {self.loss_threshold:.4f} @ {best_perc_loss}th percentile (F1={best_f1_loss:.4f})")
        print(f"  Confidence: {self.confidence_threshold:.4f} @ {best_perc_conf}th percentile (F1={best_f1_conf:.4f})")
        print(f"  Entropy: {self.entropy_threshold:.4f} @ {best_perc_ent}th percentile (F1={best_f1_entropy:.4f})")

        # Optimize weights based on validation performance
        self._optimize_weights(scores, ground_truth)

        return {
            'loss': self.loss_threshold,
            'confidence': self.confidence_threshold,
            'entropy': self.entropy_threshold
        }

    def _optimize_weights(self, scores: dict, ground_truth: np.ndarray):
        """
        Optimize ensemble weights based on validation performance.

        Args:
            scores: Dictionary of attack scores
            ground_truth: Ground truth membership labels
        """
        print("\nOptimizing ensemble weights...")

        best_f1 = 0
        best_weights = self.weights.copy()

        # Grid search over weight combinations
        for w_loss in np.arange(0.2, 0.6, 0.1):
            for w_conf in np.arange(0.1, 0.5, 0.1):
                w_entropy = 1.0 - w_loss - w_conf
                if w_entropy < 0.1 or w_entropy > 0.5:
                    continue

                weights = {'loss': w_loss, 'confidence': w_conf, 'entropy': w_entropy}

                # Get predictions with these weights
                loss_pred = (scores['loss'] <= self.loss_threshold).astype(float)
                conf_pred = (scores['confidence'] >= self.confidence_threshold).astype(float)
                entropy_pred = (scores['entropy'] <= self.entropy_threshold).astype(float)

                ensemble_score = (
                    weights['loss'] * loss_pred +
                    weights['confidence'] * conf_pred +
                    weights['entropy'] * entropy_pred
                )
                predictions = (ensemble_score >= 0.5).astype(int)

                f1 = f1_score(ground_truth, predictions)

                if f1 > best_f1:
                    best_f1 = f1
                    best_weights = weights.copy()

        self.weights = best_weights
        print(f"Optimal weights: loss={self.weights['loss']:.2f}, "
              f"confidence={self.weights['confidence']:.2f}, "
              f"entropy={self.weights['entropy']:.2f} (F1={best_f1:.4f})")

    def predict(self, texts: List[str], labels: List[int],
               batch_size: int = 16, method: str = 'weighted') -> np.ndarray:
        """
        Predict membership using ensemble of attack strategies.

        Args:
            texts: List of text samples
            labels: List of true labels
            batch_size: Batch size for inference
            method: Ensemble method ('weighted', 'voting', 'loss_only')

        Returns:
            Binary predictions (1=member, 0=non-member)
        """
        if self.loss_threshold is None:
            raise ValueError("Thresholds not calibrated. Call calibrate_thresholds first.")

        print(f"Making predictions using {method} ensemble...")
        scores = self.compute_attack_scores(texts, labels, batch_size)

        if method == 'loss_only':
            # Use only loss-based attack (most reliable)
            predictions = (scores['loss'] <= self.loss_threshold).astype(int)

        elif method == 'voting':
            # Majority voting
            loss_pred = (scores['loss'] <= self.loss_threshold).astype(int)
            conf_pred = (scores['confidence'] >= self.confidence_threshold).astype(int)
            entropy_pred = (scores['entropy'] <= self.entropy_threshold).astype(int)

            votes = loss_pred + conf_pred + entropy_pred
            predictions = (votes >= 2).astype(int)

        elif method == 'weighted':
            # Weighted combination
            loss_pred = (scores['loss'] <= self.loss_threshold).astype(float)
            conf_pred = (scores['confidence'] >= self.confidence_threshold).astype(float)
            entropy_pred = (scores['entropy'] <= self.entropy_threshold).astype(float)

            ensemble_score = (
                self.weights['loss'] * loss_pred +
                self.weights['confidence'] * conf_pred +
                self.weights['entropy'] * entropy_pred
            )
            predictions = (ensemble_score >= 0.5).astype(int)

        else:
            raise ValueError(f"Unknown ensemble method: {method}")

        return predictions

    def evaluate(self, texts: List[str], labels: List[int],
                ground_truth_membership: List[int], method: str = 'weighted') -> dict:
        """
        Evaluate the ensemble attack performance.

        Args:
            texts: Text samples
            labels: True labels
            ground_truth_membership: Ground truth membership
            method: Ensemble method to use

        Returns:
            Dictionary with evaluation metrics
        """
        predictions = self.predict(texts, labels, method=method)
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
    print("Ensemble Attack - Standalone Test")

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

    # Initialize ensemble attack
    attack = EnsembleAttack('victim_model_distilbert_agnews')

    # Calibrate thresholds
    attack.calibrate_thresholds(
        val_df['text'].tolist(),
        val_df['label'].tolist(),
        ground_truth
    )

    # Evaluate different ensemble methods
    for method in ['loss_only', 'voting', 'weighted']:
        print(f"\n{'='*50}")
        print(f"Evaluating {method} ensemble")
        print('='*50)

        metrics = attack.evaluate(
            val_df['text'].tolist(),
            val_df['label'].tolist(),
            ground_truth,
            method=method
        )

        print(f"\nResults:")
        print(f"Precision: {metrics['precision']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1']:.4f}")
        print(f"Accuracy: {metrics['accuracy']:.4f}")