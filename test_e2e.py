#!/usr/bin/env python3
"""
End-to-end training test with synthetic data.
"""

import os
import sys
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import tempfile
import shutil
import torchaudio

# Force fresh import
if 'train' in sys.modules:
    del sys.modules['train']

from transformers import BertTokenizer
from torch.utils.data import DataLoader
from train import (
    GrammarScoringModel,
    GrammarScoringDataset,
    collate_fn,
    get_parameter_groups,
    count_parameters,
    apply_augmentation,
    compute_metrics,
    CosineWarmupScheduler
)
from torch.optim import AdamW
import torch.nn.functional as F

print("=" * 80)
print("END-TO-END TRAINING TEST")
print("=" * 80)

# Create synthetic data
temp_dir = tempfile.mkdtemp()
audio_dir = os.path.join(temp_dir, "audio")
os.makedirs(audio_dir)

sample_rate = 16000
duration = 2  # seconds (shorter for faster testing)
num_train = 8
num_val = 4

def create_dataset(num_samples, prefix):
    data = []
    for i in range(num_samples):
        sample_id = f"{prefix}_{i:04d}"
        audio_path = f"{sample_id}.wav"

        # Create synthetic audio
        waveform = torch.randn(1, sample_rate * duration) * 0.1
        audio_file = os.path.join(audio_dir, audio_path)
        torchaudio.save(audio_file, waveform, sample_rate)

        # Create transcript
        transcripts = [
            "This is a test sentence for grammar scoring.",
            "The quick brown fox jumps over the lazy dog.",
            "Grammar is important for communication.",
        ]
        transcript = transcripts[i % len(transcripts)]

        # Grammar score (1-5)
        score = random.randint(1, 5)

        data.append({
            'sample_id': sample_id,
            'audio_path': audio_path,
            'transcript': transcript,
            'score': score
        })

    df = pd.DataFrame(data)
    return df

# Create train and validation data
train_df = create_dataset(num_train, "train")
val_df = create_dataset(num_val, "val")

train_csv = os.path.join(temp_dir, "train.csv")
val_csv = os.path.join(temp_dir, "val.csv")
train_df.to_csv(train_csv, index=False)
val_df.to_csv(val_csv, index=False)

print(f"Created synthetic data:")
print(f"  Train: {num_train} samples")
print(f"  Val: {num_val} samples")
print(f"  Audio duration: {duration}s")

# Load tokenizer
print("\nLoading tokenizer...")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Create datasets
print("Creating datasets...")
train_dataset = GrammarScoringDataset(
    csv_path=train_csv,
    audio_dir=audio_dir,
    tokenizer=tokenizer,
    max_audio_sec=duration,
    is_train=True
)

val_dataset = GrammarScoringDataset(
    csv_path=val_csv,
    audio_dir=audio_dir,
    tokenizer=tokenizer,
    max_audio_sec=duration,
    is_train=False
)

# Create data loaders
train_loader = DataLoader(
    train_dataset,
    batch_size=2,
    shuffle=True,
    num_workers=0,  # Use 0 for testing
    collate_fn=lambda batch: collate_fn(batch, None)
)

val_loader = DataLoader(
    val_dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0,
    collate_fn=lambda batch: collate_fn(batch, None)
)

# Create model
print("\nInitializing model...")
model = GrammarScoringModel(d_model=128)  # Smaller for testing

trainable, frozen = count_parameters(model)
print(f"  Frozen: {frozen:,}")
print(f"  Trainable: {trainable:,}")

# Setup optimizer
param_groups = get_parameter_groups(model)
print("\nParameter groups:")
for i, group in enumerate(param_groups):
    name = group.get('name', 'unknown')
    lr = group['lr']
    wd = group['weight_decay']
    num_params = len(group['params'])
    print(f"  Group {i+1} ({name}): lr={lr}, weight_decay={wd}, num_params={num_params}")

optimizer = AdamW(param_groups)

# Setup scheduler
total_steps = len(train_loader) * 2  # 2 epochs
warmup_steps = max(1, int(total_steps * 0.1))
scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)

# Train for 2 epochs
print("\n" + "=" * 80)
print("TRAINING")
print("=" * 80)

l1_loss_fn = nn.L1Loss()
mse_loss_fn = nn.MSELoss()

device = torch.device('cpu')
model = model.to(device)

l1_weight = 0.5
mse_weight = 0.5

for epoch in range(2):
    model.train()
    epoch_loss = 0.0
    epoch_l1 = 0.0
    epoch_mse = 0.0
    num_batches = 0

    for batch in train_loader:
        if batch is None:
            continue

        waveforms = batch['waveforms'].to(device)
        audio_mask = batch['audio_mask'].to(device)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        scores = batch['scores'].to(device)

        # Forward
        predictions = model(waveforms, audio_mask, input_ids, attention_mask)

        # Losses
        l1_loss = l1_loss_fn(predictions, scores)
        mse_loss = mse_loss_fn(predictions, scores)
        total_loss = l1_weight * l1_loss + mse_weight * mse_loss

        # Backward
        optimizer.zero_grad()
        total_loss.backward()

        # Gradient norm
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()
        scheduler.step()

        epoch_loss += total_loss.item()
        epoch_l1 += l1_loss.item()
        epoch_mse += mse_loss.item()
        num_batches += 1

    avg_loss = epoch_loss / num_batches
    avg_l1 = epoch_l1 / num_batches
    avg_mse = epoch_mse / num_batches

    # Validation
    model.eval()
    val_preds = []
    val_targets = []

    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue

            waveforms = batch['waveforms'].to(device)
            audio_mask = batch['audio_mask'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            scores = batch['scores']

            predictions = model(waveforms, audio_mask, input_ids, attention_mask)

            val_preds.append(predictions.cpu())
            val_targets.append(scores)

    val_preds = torch.cat(val_preds)
    val_targets = torch.cat(val_targets)

    pearson, rmse = compute_metrics(val_preds, val_targets)

    print(f"\nEpoch {epoch+1}/2")
    print(f"  Train Loss: {avg_loss:.4f} (L1: {avg_l1:.4f}, MSE: {avg_mse:.4f})")
    print(f"  Gradient Norm: {grad_norm.item():.4f}")
    print(f"  Val Pearson: {pearson:.4f}, Val RMSE: {rmse:.4f}")

# Save checkpoint
checkpoint_path = os.path.join(temp_dir, "checkpoint.pt")
checkpoint = {
    'epoch': 2,
    'model_state_dict': model.state_dict(),
    'optimizer_state_dict': optimizer.state_dict(),
    'best_val_rmse': rmse,
    'args': {'d_model': 128}
}
torch.save(checkpoint, checkpoint_path)
print(f"\n✓ Checkpoint saved to {checkpoint_path}")

# Test loading checkpoint
print("\nTesting checkpoint load...")
model2 = GrammarScoringModel(d_model=128)
checkpoint_loaded = torch.load(checkpoint_path)
model2.load_state_dict(checkpoint_loaded['model_state_dict'])
print(f"✓ Checkpoint loaded successfully")

# Clean up
shutil.rmtree(temp_dir)
print("\n✓ Cleanup complete")

print("\n" + "=" * 80)
print("END-TO-END TRAINING TEST PASSED!")
print("=" * 80)
