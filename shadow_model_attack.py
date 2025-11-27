"""
Shadow Model Based Membership Inference Attack

This module implements a shadow model attack where we train multiple shadow models
on subsets of the shadow pool, then use their predictions to train a binary classifier
that distinguishes members from non-members.
"""

import torch
import numpy as np
import pandas as pd
from transformers import AutoTokenizer, AutoModelForSequenceClassification, TrainingArguments, Trainer
from torch.utils.data import Dataset, DataLoader
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from tqdm import tqdm
from typing import List, Tuple, Dict
import os
import random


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
            'labels': torch.tensor(label, dtype=torch.long)
        }


class ShadowModelAttack:
    """
    Implements shadow model based membership inference attack.

    The approach:
    1. Train N shadow models on different subsets of shadow pool
    2. For each shadow model, extract features (loss, confidence, entropy) for member/non-member samples
    3. Train a binary attack classifier to distinguish members from non-members
    4. Use the attack classifier on victim model outputs
    """

    def __init__(self, victim_model_path: str, num_shadow_models: int = 3, device: str = None):
        """
        Initialize the attack.

        Args:
            victim_model_path: Path to the victim model
            num_shadow_models: Number of shadow models to train
            device: Device to use for computation (cuda/cpu)
        """
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"Loading victim model from {victim_model_path}")
        self.victim_tokenizer = AutoTokenizer.from_pretrained(victim_model_path)
        self.victim_model = AutoModelForSequenceClassification.from_pretrained(victim_model_path)
        self.victim_model.to(self.device)
        self.victim_model.eval()

        self.num_shadow_models = num_shadow_models
        self.shadow_models = []
        self.attack_classifier = None

    def extract_features(self, model, tokenizer, texts: List[str], labels: List[int],
                        batch_size: int = 16) -> np.ndarray:
        """
        Extract features from model predictions.

        Features include:
        - Loss
        - Max confidence (probability of predicted class)
        - Prediction entropy
        - Correct prediction indicator

        Args:
            model: The model to extract features from
            tokenizer: Tokenizer for the model
            texts: List of text samples
            labels: List of true labels
            batch_size: Batch size for inference

        Returns:
            Feature matrix (n_samples, n_features)
        """
        dataset = TextDataset(texts, labels, tokenizer)
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        all_features = []

        model.eval()
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Extracting features", leave=False):
                input_ids = batch['input_ids'].to(self.device)
                attention_mask = batch['attention_mask'].to(self.device)
                labels_batch = batch['labels'].to(self.device)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels_batch
                )

                logits = outputs.logits
                loss_fct = torch.nn.CrossEntropyLoss(reduction='none')
                losses = loss_fct(logits, labels_batch)

                # Compute probabilities
                probs = torch.nn.functional.softmax(logits, dim=-1)

                # Max confidence
                max_conf, predictions = torch.max(probs, dim=-1)

                # Entropy
                entropy = -torch.sum(probs * torch.log(probs + 1e-10), dim=-1)

                # Correctness
                correct = (predictions == labels_batch).float()

                # Combine features
                features = torch.stack([
                    losses,
                    max_conf,
                    entropy,
                    correct,
                    probs[:, 0],  # Class probabilities
                    probs[:, 1],
                    probs[:, 2],
                    probs[:, 3]
                ], dim=-1)

                all_features.append(features.cpu().numpy())

        return np.vstack(all_features)

    def train_shadow_models(self, shadow_pool_path: str, shadow_model_dir: str = 'shadow_models',
                          train_size: int = 2000, epochs: int = 3, learning_rate: float = 2e-5):
        """
        Train shadow models on subsets of the shadow pool.

        Args:
            shadow_pool_path: Path to shadow pool CSV
            shadow_model_dir: Directory to save shadow models
            train_size: Number of samples per shadow model
            epochs: Number of training epochs
            learning_rate: Learning rate for training
        """
        print(f"\nTraining {self.num_shadow_models} shadow models...")

        # Load shadow pool
        shadow_df = pd.read_csv(shadow_pool_path)
        print(f"Shadow pool size: {len(shadow_df)}")

        os.makedirs(shadow_model_dir, exist_ok=True)

        for i in range(self.num_shadow_models):
            print(f"\n=== Training Shadow Model {i+1}/{self.num_shadow_models} ===")

            # Sample training data with replacement (allows overlap)
            train_indices = np.random.choice(len(shadow_df), size=train_size, replace=True)
            train_df = shadow_df.iloc[train_indices].reset_index(drop=True)

            # Create training dataset
            tokenizer = AutoTokenizer.from_pretrained('distilbert-base-uncased')
            train_dataset = TextDataset(
                train_df['text'].tolist(),
                train_df['label'].tolist(),
                tokenizer
            )

            # Initialize model
            model = AutoModelForSequenceClassification.from_pretrained(
                'distilbert-base-uncased',
                num_labels=4
            )

            # Training arguments
            output_dir = f"{shadow_model_dir}/shadow_model_{i}"
            training_args = TrainingArguments(
                output_dir=output_dir,
                num_train_epochs=epochs,
                per_device_train_batch_size=16,
                learning_rate=learning_rate,
                warmup_steps=100,
                weight_decay=0.01,
                logging_steps=50,
                save_strategy='epoch',
                save_total_limit=1,
                fp16=torch.cuda.is_available(),
                report_to='none'
            )

            # Trainer
            trainer = Trainer(
                model=model,
                args=training_args,
                train_dataset=train_dataset,
            )

            # Train
            trainer.train()

            # Save model
            model.save_pretrained(output_dir)
            tokenizer.save_pretrained(output_dir)

            # Load to device and store
            model.to(self.device)
            model.eval()
            self.shadow_models.append((model, tokenizer, train_indices))

            print(f"Shadow model {i+1} trained and saved to {output_dir}")

    def load_shadow_models(self, shadow_model_dir: str = 'shadow_models'):
        """
        Load pre-trained shadow models.

        Args:
            shadow_model_dir: Directory containing shadow models
        """
        print(f"\nLoading shadow models from {shadow_model_dir}...")

        self.shadow_models = []
        for i in range(self.num_shadow_models):
            model_path = f"{shadow_model_dir}/shadow_model_{i}"
            if os.path.exists(model_path):
                tokenizer = AutoTokenizer.from_pretrained(model_path)
                model = AutoModelForSequenceClassification.from_pretrained(model_path)
                model.to(self.device)
                model.eval()

                # Load training indices if available
                train_indices_path = f"{model_path}/train_indices.npy"
                if os.path.exists(train_indices_path):
                    train_indices = np.load(train_indices_path)
                else:
                    train_indices = None

                self.shadow_models.append((model, tokenizer, train_indices))
                print(f"Loaded shadow model {i+1}")
            else:
                print(f"Warning: Shadow model {i+1} not found at {model_path}")

    def prepare_attack_training_data(self, shadow_pool_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prepare training data for the attack classifier using shadow models.

        Args:
            shadow_pool_path: Path to shadow pool CSV

        Returns:
            (X, y) where X is features and y is membership labels
        """
        print("\nPreparing attack training data from shadow models...")

        shadow_df = pd.read_csv(shadow_pool_path)

        X_list = []
        y_list = []

        for i, (model, tokenizer, train_indices) in enumerate(self.shadow_models):
            print(f"\nProcessing shadow model {i+1}/{len(self.shadow_models)}")

            if train_indices is None:
                print("Warning: No training indices available, skipping this model")
                continue

            # Create member and non-member sets
            all_indices = set(range(len(shadow_df)))
            member_indices = set(train_indices)
            non_member_indices = list(all_indices - member_indices)

            # Sample equal number of members and non-members
            sample_size = min(len(member_indices), len(non_member_indices), 500)
            member_sample = random.sample(list(member_indices), sample_size)
            non_member_sample = random.sample(non_member_indices, sample_size)

            # Extract features for members
            member_df = shadow_df.iloc[member_sample]
            member_features = self.extract_features(
                model, tokenizer,
                member_df['text'].tolist(),
                member_df['label'].tolist()
            )
            member_labels = np.ones(len(member_features))

            # Extract features for non-members
            non_member_df = shadow_df.iloc[non_member_sample]
            non_member_features = self.extract_features(
                model, tokenizer,
                non_member_df['text'].tolist(),
                non_member_df['label'].tolist()
            )
            non_member_labels = np.zeros(len(non_member_features))

            # Combine
            X_list.append(np.vstack([member_features, non_member_features]))
            y_list.append(np.concatenate([member_labels, non_member_labels]))

        X = np.vstack(X_list)
        y = np.concatenate(y_list)

        print(f"\nAttack training data prepared: {len(X)} samples")
        print(f"Members: {np.sum(y)}, Non-members: {len(y) - np.sum(y)}")

        return X, y

    def train_attack_classifier(self, X: np.ndarray, y: np.ndarray, classifier_type: str = 'random_forest'):
        """
        Train the attack classifier.

        Args:
            X: Feature matrix
            y: Membership labels
            classifier_type: Type of classifier ('random_forest' or 'logistic_regression')
        """
        print(f"\nTraining attack classifier ({classifier_type})...")

        if classifier_type == 'random_forest':
            self.attack_classifier = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                random_state=42,
                n_jobs=-1
            )
        elif classifier_type == 'logistic_regression':
            self.attack_classifier = LogisticRegression(
                max_iter=1000,
                random_state=42
            )
        else:
            raise ValueError(f"Unknown classifier type: {classifier_type}")

        self.attack_classifier.fit(X, y)
        print("Attack classifier trained successfully")

    def predict(self, texts: List[str], labels: List[int], batch_size: int = 16) -> np.ndarray:
        """
        Predict membership using the victim model and attack classifier.

        Args:
            texts: List of text samples
            labels: List of true labels
            batch_size: Batch size for inference

        Returns:
            Binary predictions (1=member, 0=non-member)
        """
        if self.attack_classifier is None:
            raise ValueError("Attack classifier not trained")

        print("Extracting features from victim model...")
        features = self.extract_features(
            self.victim_model,
            self.victim_tokenizer,
            texts,
            labels,
            batch_size
        )

        print("Making membership predictions...")
        predictions = self.attack_classifier.predict(features)

        return predictions.astype(int)

    def evaluate(self, texts: List[str], labels: List[int],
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

        precision = precision_score(ground_truth, predictions)
        recall = recall_score(ground_truth, predictions)
        f1 = f1_score(ground_truth, predictions)

        tp = np.sum((predictions == 1) & (ground_truth == 1))
        fp = np.sum((predictions == 1) & (ground_truth == 0))
        tn = np.sum((predictions == 0) & (ground_truth == 0))
        fn = np.sum((predictions == 0) & (ground_truth == 1))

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
    print("Shadow Model Attack - Standalone Test")

    # Initialize attack
    attack = ShadowModelAttack('victim_model_distilbert_agnews', num_shadow_models=2)

    # Option 1: Train shadow models (time-consuming)
    # attack.train_shadow_models('sampled.csv', train_size=1000, epochs=2)

    # Option 2: Load pre-trained shadow models
    # attack.load_shadow_models()

    # Prepare attack training data
    # X, y = attack.prepare_attack_training_data('sampled.csv')

    # Train attack classifier
    # attack.train_attack_classifier(X, y)

    # Load validation data
    # val_df = pd.read_csv('validation_samples.csv')
    # membership_dict = {}
    # with open('validation_results.txt', 'r') as f:
    #     for line in f:
    #         parts = line.strip().split()
    #         if len(parts) == 2:
    #             idx, member = int(parts[0]), int(parts[1])
    #             membership_dict[idx] = member
    # ground_truth = [membership_dict[i] for i in range(len(val_df))]

    # Evaluate
    # metrics = attack.evaluate(
    #     val_df['text'].tolist(),
    #     val_df['label'].tolist(),
    #     ground_truth
    # )

    # print("\nValidation Results:")
    # print(f"Precision: {metrics['precision']:.4f}")
    # print(f"Recall: {metrics['recall']:.4f}")
    # print(f"F1 Score: {metrics['f1']:.4f}")
    # print(f"Accuracy: {metrics['accuracy']:.4f}")

    print("\nNote: Uncomment code sections to run full shadow model training and evaluation")