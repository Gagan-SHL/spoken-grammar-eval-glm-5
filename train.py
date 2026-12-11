#!/usr/bin/env python3
"""
Spoken Grammar Scoring - Training Script
Multi-modal model combining wav2vec2 (audio) and BERT (text) for grammar scoring.
"""

import argparse
import os
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
import torchaudio
from transformers import Wav2Vec2Model, BertModel, Wav2Vec2Processor, BertTokenizer
from scipy.stats import pearsonr
import math


# =============================================================================
# DATA AUGMENTATION
# =============================================================================

def apply_augmentation(waveform, sample_rate=16000, snr_range=(15, 30), gain_range=(-6, 6)):
    """
    Apply training-only augmentation:
    1. Random gain (±6 dB)
    2. Additive Gaussian noise (SNR 15-30 dB)
    """
    # Random gain
    gain_db = random.uniform(gain_range[0], gain_range[1])
    gain_linear = 10 ** (gain_db / 20)
    waveform = waveform * gain_linear

    # Add Gaussian noise
    signal_power = waveform.pow(2).mean()
    snr_db = random.uniform(snr_range[0], snr_range[1])
    snr_linear = 10 ** (snr_db / 10)
    noise_power = signal_power / snr_linear
    noise = torch.randn_like(waveform) * torch.sqrt(noise_power)
    waveform = waveform + noise

    return waveform


# =============================================================================
# DATASET
# =============================================================================

class GrammarScoringDataset(Dataset):
    def __init__(self, csv_path, audio_dir, tokenizer, max_audio_sec=60,
                 sample_rate=16000, is_train=True, max_samples=None):
        """
        Custom dataset for grammar scoring.

        Args:
            csv_path: Path to CSV with columns [sample_id, audio_path, transcript, score]
            audio_dir: Directory containing audio files
            tokenizer: BERT tokenizer
            max_audio_sec: Maximum audio duration (truncate)
            sample_rate: Audio sample rate (16000)
            is_train: Whether this is training set (enables augmentation)
            max_samples: Optional limit on number of samples
        """
        self.df = pd.read_csv(csv_path)
        if max_samples is not None:
            self.df = self.df.head(max_samples)
        self.audio_dir = audio_dir
        self.tokenizer = tokenizer
        self.max_audio_sec = max_audio_sec
        self.sample_rate = sample_rate
        self.is_train = is_train

        # Validate columns
        required_cols = ['sample_id', 'audio_path', 'transcript', 'score']
        for col in required_cols:
            if col not in self.df.columns:
                raise ValueError(f"Missing required column: {col}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = row['sample_id']
        audio_path = os.path.join(self.audio_dir, row['audio_path'])
        transcript = row['transcript']
        score = float(row['score'])

        # Load audio
        try:
            waveform, sr = torchaudio.load(audio_path)
        except Exception as e:
            # Return None for invalid files - will be filtered by collate_fn
            return None

        # Resample if needed
        if sr != self.sample_rate:
            resampler = torchaudio.transforms.Resample(sr, self.sample_rate)
            waveform = resampler(waveform)

        # Convert to mono
        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)

        # Truncate to max_audio_sec
        max_samples = int(self.max_audio_sec * self.sample_rate)
        if waveform.shape[0] > max_samples:
            waveform = waveform[:max_samples]

        # Apply augmentation for training
        if self.is_train:
            waveform = apply_augmentation(waveform, self.sample_rate)

        # Tokenize text
        encoding = self.tokenizer(
            transcript,
            return_tensors='pt',
            padding=False,
            truncation=True,
            max_length=512
        )

        return {
            'sample_id': sample_id,
            'waveform': waveform,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'score': torch.tensor(score, dtype=torch.float32),
            'audio_len': waveform.shape[0]
        }


def collate_fn(batch, processor, max_audio_len=None):
    """
    Custom collate function to handle variable length sequences.
    Filters out None samples (invalid files).
    """
    # Filter None samples
    batch = [item for item in batch if item is not None]

    if len(batch) == 0:
        return None

    # Pad audio
    audio_lengths = [item['waveform'].shape[0] for item in batch]
    if max_audio_len is None:
        max_audio_len = max(audio_lengths)

    padded_audio = torch.zeros(len(batch), max_audio_len)
    audio_mask = torch.zeros(len(batch), max_audio_len, dtype=torch.bool)

    for i, item in enumerate(batch):
        audio_len = item['waveform'].shape[0]
        padded_audio[i, :audio_len] = item['waveform']
        audio_mask[i, :audio_len] = True

    # Pad text
    input_ids = [item['input_ids'] for item in batch]
    attention_masks = [item['attention_mask'] for item in batch]

    input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=0)
    attention_masks = torch.nn.utils.rnn.pad_sequence(attention_masks, batch_first=True, padding_value=0)

    scores = torch.stack([item['score'] for item in batch])
    sample_ids = [item['sample_id'] for item in batch]
    audio_lengths = torch.tensor(audio_lengths)

    return {
        'sample_ids': sample_ids,
        'waveforms': padded_audio,
        'audio_mask': audio_mask,
        'input_ids': input_ids,
        'attention_mask': attention_masks,
        'scores': scores,
        'audio_lengths': audio_lengths
    }


# =============================================================================
# MODEL COMPONENTS
# =============================================================================

class WeightedLayerCombination(nn.Module):
    """
    Learnable softmax-weighted sum over encoder hidden layers.
    One scalar weight per layer.
    """
    def __init__(self, num_layers):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, all_hidden_states):
        """
        all_hidden_states: tuple of (batch, seq_len, hidden_dim) for each layer
        """
        weights = F.softmax(self.layer_weights, dim=0)
        # Stack layers: (num_layers, batch, seq_len, hidden_dim)
        stacked = torch.stack(all_hidden_states, dim=0)
        # Weighted sum
        weighted = (weights.view(-1, 1, 1, 1) * stacked).sum(dim=0)
        return weighted


class MaskedAttentionPooling(nn.Module):
    """
    Masked attention pooling: learnable query attends to sequence.
    """
    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.scale = d_model ** -0.5

    def forward(self, x, mask=None):
        """
        x: (batch, seq_len, d_model)
        mask: (batch, seq_len) - True for valid positions
        """
        batch_size = x.shape[0]
        query = self.query.expand(batch_size, -1, -1)  # (batch, 1, d_model)

        # Attention scores
        attn = torch.bmm(query, x.transpose(1, 2)) * self.scale  # (batch, 1, seq_len)

        if mask is not None:
            attn = attn.masked_fill(~mask.unsqueeze(1), float('-inf'))

        attn = F.softmax(attn, dim=-1)

        # Weighted sum
        out = torch.bmm(attn, x).squeeze(1)  # (batch, d_model)
        return out


class CrossModalAttention(nn.Module):
    """
    Cross-modal attention: text tokens (queries) attend to audio frames (keys, values).
    """
    def __init__(self, d_model, num_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, text_seq, audio_seq, audio_mask=None):
        """
        text_seq: (batch, text_len, d_model) - queries
        audio_seq: (batch, audio_len, d_model) - keys and values
        audio_mask: (batch, audio_len) - True for valid positions
        """
        # Multihead attention
        # For key_padding_mask: True means IGNORE this position
        key_padding_mask = ~audio_mask if audio_mask is not None else None

        attn_out, _ = self.cross_attn(
            query=text_seq,
            key=audio_seq,
            value=audio_seq,
            key_padding_mask=key_padding_mask
        )

        # Residual connection + LayerNorm
        out = self.norm(text_seq + attn_out)
        return out


class GatedFusion(nn.Module):
    """
    Three-way gated fusion of audio, text, and cross-modal vectors.
    Per-dimension gates with softmax across sources.
    """
    def __init__(self, d_model):
        super().__init__()
        self.gate_proj = nn.Linear(3 * d_model, 3 * d_model)

    def forward(self, a, t, c):
        """
        a, t, c: (batch, d_model)
        Returns: fused (batch, d_model)
        """
        # Concatenate
        concat = torch.cat([a, t, c], dim=-1)  # (batch, 3*d_model)

        # Compute gate logits
        gate_logits = self.gate_proj(concat)  # (batch, 3*d_model)

        # Reshape to (batch, 3, d_model)
        gate_logits = gate_logits.view(-1, 3, a.shape[-1])

        # Softmax across sources (dim=1)
        gates = F.softmax(gate_logits, dim=1)  # (batch, 3, d_model)

        # Stack vectors and weighted sum
        stacked = torch.stack([a, t, c], dim=1)  # (batch, 3, d_model)
        fused = (gates * stacked).sum(dim=1)  # (batch, d_model)

        return fused


class GrammarScoringModel(nn.Module):
    """
    Two-stream model: wav2vec2 (audio) + BERT (text) with cross-modal attention.
    """
    def __init__(self, d_model=256, wav2vec2_model='facebook/wav2vec2-base-960h',
                 bert_model='bert-base-uncased', freeze_encoders=True):
        super().__init__()

        # ===== AUDIO ENCODER =====
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_model)
        self.wav2vec2_hidden = self.wav2vec2.config.hidden_size  # typically 768
        self.num_wav2vec2_layers = self.wav2vec2.config.num_hidden_layers + 1  # +1 for embeddings

        # Freeze wav2vec2
        if freeze_encoders:
            for param in self.wav2vec2.parameters():
                param.requires_grad = False

        # Weighted layer combination for audio
        self.audio_layer_combination = WeightedLayerCombination(self.num_wav2vec2_layers)

        # Project to d_model
        self.audio_proj = nn.Linear(self.wav2vec2_hidden, d_model)

        # Transformer encoder layer (4 heads)
        self.audio_transformer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, batch_first=True
        )

        # Masked attention pooling for audio
        self.audio_pooling = MaskedAttentionPooling(d_model)

        # ===== TEXT ENCODER =====
        self.bert = BertModel.from_pretrained(bert_model)
        self.bert_hidden = self.bert.config.hidden_size  # typically 768
        self.num_bert_layers = self.bert.config.num_hidden_layers + 1  # +1 for embeddings

        # Freeze BERT
        if freeze_encoders:
            for param in self.bert.parameters():
                param.requires_grad = False

        # Weighted layer combination for text
        self.text_layer_combination = WeightedLayerCombination(self.num_bert_layers)

        # Project to d_model
        self.text_proj = nn.Linear(self.bert_hidden, d_model)

        # Bidirectional GRU
        self.text_gru = nn.GRU(d_model, d_model // 2, bidirectional=True, batch_first=True)

        # Pooling projection (mean + max -> d_model)
        self.text_pool_proj = nn.Linear(d_model, d_model)

        # ===== CROSS-MODAL ATTENTION =====
        self.cross_modal = CrossModalAttention(d_model, num_heads=4)

        # Cross-modal pooling
        self.cross_pooling = MaskedAttentionPooling(d_model)

        # ===== GATED FUSION =====
        self.fusion = GatedFusion(d_model)

        # ===== SCORING HEAD =====
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, 1)
        )

        self.d_model = d_model

    def get_audio_features(self, waveforms, audio_mask):
        """
        Process audio through wav2vec2 + weighted layers + transformer + pooling.
        """
        batch_size = waveforms.shape[0]

        # Get all hidden states from wav2vec2
        with torch.no_grad():
            outputs = self.wav2vec2(
                waveforms,
                attention_mask=audio_mask,
                output_hidden_states=True,
                return_dict=True
            )

        # Weighted layer combination
        # hidden_states: tuple of (batch, seq_len, hidden)
        all_hidden = outputs.hidden_states
        combined = self.audio_layer_combination(all_hidden)

        # Project to d_model
        audio_seq = self.audio_proj(combined)  # (batch, seq_len, d_model)

        # Create attention mask for transformer (True = valid)
        # Need to make sure audio_mask matches sequence length
        if audio_seq.shape[1] != audio_mask.shape[1]:
            # wav2vec2 may have downsampled - adjust mask
            # For wav2vec2-base, the stride is typically 320 (20ms at 16kHz)
            # We'll create a new mask based on the actual sequence length
            seq_len = audio_seq.shape[1]
            # Recompute mask based on valid frames
            # This is approximate - wav2vec2 has internal downsampling
            valid_frames = audio_mask.sum(dim=1).float() / 320  # approximate
            new_mask = torch.arange(seq_len, device=audio_seq.device).unsqueeze(0) < valid_frames.unsqueeze(1)
            audio_mask_for_attn = new_mask
        else:
            audio_mask_for_attn = audio_mask

        # Key padding mask for transformer: True = IGNORE
        transformer_mask = ~audio_mask_for_attn

        # Transformer encoder
        audio_seq = self.audio_transformer(audio_seq, src_key_padding_mask=transformer_mask)

        # Masked attention pooling
        audio_vec = self.audio_pooling(audio_seq, mask=audio_mask_for_attn)

        return audio_seq, audio_vec, audio_mask_for_attn

    def get_text_features(self, input_ids, attention_mask):
        """
        Process text through BERT + weighted layers + GRU + pooling.
        """
        batch_size = input_ids.shape[0]

        # Get all hidden states from BERT
        with torch.no_grad():
            outputs = self.bert(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )

        # Weighted layer combination
        all_hidden = outputs.hidden_states
        combined = self.text_layer_combination(all_hidden)

        # Project to d_model
        text_seq = self.text_proj(combined)  # (batch, seq_len, d_model)

        # Pack sequences for GRU (so padding doesn't influence)
        lengths = attention_mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(
            text_seq, lengths, batch_first=True, enforce_sorted=False
        )

        # Bidirectional GRU
        packed_out, _ = self.text_gru(packed)
        gru_out, _ = pad_packed_sequence(packed_out, batch_first=True)  # (batch, seq_len, d_model)

        # Masked pooling: concatenate mean and max pooling
        # Mean pooling (masked)
        mask_expanded = attention_mask.unsqueeze(-1).float()
        mean_pool = (gru_out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)

        # Max pooling (masked)
        gru_out_masked = gru_out.masked_fill(~attention_mask.unsqueeze(-1).bool(), float('-inf'))
        max_pool = gru_out_masked.max(dim=1)[0]

        # Concatenate mean and max, then project
        # mean_pool: (batch, d_model), max_pool: (batch, d_model)
        # We combine them differently: element-wise combination, then project
        pooled = mean_pool + max_pool  # (batch, d_model)
        text_vec = self.text_pool_proj(pooled)

        return gru_out, text_vec

    def forward(self, waveforms, audio_mask, input_ids, attention_mask):
        """
        Full forward pass.
        """
        # Audio stream
        audio_seq, audio_vec, audio_mask_reduced = self.get_audio_features(waveforms, audio_mask)

        # Text stream
        text_seq, text_vec = self.get_text_features(input_ids, attention_mask)

        # Cross-modal attention (text attends to audio)
        cross_seq = self.cross_modal(text_seq, audio_seq, audio_mask_reduced)

        # Pool cross-modal - use text attention mask (convert to bool)
        cross_vec = self.cross_pooling(cross_seq, mask=attention_mask.bool())

        # Gated fusion
        fused = self.fusion(audio_vec, text_vec, cross_vec)

        # Score prediction
        score = self.mlp(fused).squeeze(-1)

        # Clamp to [1, 5] range
        score = torch.clamp(score, min=1.0, max=5.0)

        return score


# =============================================================================
# TRAINING UTILITIES
# =============================================================================

def count_parameters(model):
    """Count trainable and frozen parameters."""
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable, frozen


def get_parameter_groups(model, lr_sequence=1e-5, lr_head=1e-3, weight_decay=0.01):
    """
    Create four parameter groups:
    1. Sequence layers (projections, transformer, GRU, cross-attention): weight_decay, lr_sequence
    2. Layer-weight scalars: weight_decay, lr_head
    3. Gate parameters: weight_decay, lr_head
    4. MLP head: weight_decay, lr_head

    No weight decay for biases, LayerNorm, and layer-weight scalars.
    """
    # Identify parameter categories
    layer_weight_params = []
    sequence_params = []
    gate_params = []
    head_params = []

    # Layer weight scalars (from WeightedLayerCombination)
    layer_weight_params.extend(model.audio_layer_combination.parameters())
    layer_weight_params.extend(model.text_layer_combination.parameters())

    # Sequence layers (no weight decay for biases, LayerNorm)
    sequence_modules = [
        model.audio_proj,
        model.audio_transformer,
        model.text_proj,
        model.text_gru,
        model.cross_modal.cross_attn,
        model.cross_modal.norm,
    ]

    for module in sequence_modules:
        for name, param in module.named_parameters():
            if 'bias' in name or 'LayerNorm' in name or 'norm' in name.lower():
                # No weight decay
                sequence_params.append(param)
            else:
                # Weight decay
                pass

    # Gate parameters (from fusion)
    gate_params.extend(model.fusion.parameters())

    # MLP head
    head_params.extend(model.mlp.parameters())

    # Actually, let's be more precise with the grouping
    # We need to separate biases/LayerNorm from weights

    decay_params_sequence = []
    no_decay_params_sequence = []

    decay_params_head = []
    no_decay_params_head = []

    # Process each parameter by name
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Check if it's a layer-weight scalar
        if 'layer_combination' in name:
            # Layer weights: no weight decay, lr_head
            no_decay_params_head.append(param)
        elif 'fusion' in name:
            # Gate: weight_decay, lr_head
            if 'bias' in name:
                no_decay_params_head.append(param)
            else:
                decay_params_head.append(param)
        elif 'mlp' in name:
            # MLP head: weight_decay, lr_head (except bias)
            if 'bias' in name:
                no_decay_params_head.append(param)
            else:
                decay_params_head.append(param)
        else:
            # Sequence layers: weight_decay, lr_sequence (except bias/LayerNorm)
            if 'bias' in name or 'LayerNorm' in name or 'norm' in name.lower():
                no_decay_params_sequence.append(param)
            else:
                decay_params_sequence.append(param)

    param_groups = [
        {'params': decay_params_sequence, 'lr': lr_sequence, 'weight_decay': weight_decay, 'name': 'sequence_decay'},
        {'params': no_decay_params_sequence, 'lr': lr_sequence, 'weight_decay': 0.0, 'name': 'sequence_no_decay'},
        {'params': decay_params_head, 'lr': lr_head, 'weight_decay': weight_decay, 'name': 'head_decay'},
        {'params': no_decay_params_head, 'lr': lr_head, 'weight_decay': 0.0, 'name': 'head_no_decay'},
    ]

    return param_groups


class CosineWarmupScheduler:
    """Linear warmup + cosine decay."""
    def __init__(self, optimizer, warmup_steps, total_steps):
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps

    def step(self):
        """Update learning rates."""
        if self.optimizer._step_count < self.warmup_steps:
            # Linear warmup
            lr_scale = self.optimizer._step_count / self.warmup_steps
        else:
            # Cosine decay
            progress = (self.optimizer._step_count - self.warmup_steps) / (self.total_steps - self.warmup_steps)
            lr_scale = 0.5 * (1 + math.cos(math.pi * progress))

        for param_group in self.optimizer.param_groups:
            base_lr = param_group.get('base_lr', param_group['lr'])
            if 'base_lr' not in param_group:
                param_group['base_lr'] = base_lr
            param_group['lr'] = base_lr * lr_scale


def compute_metrics(predictions, targets):
    """Compute Pearson correlation and RMSE."""
    predictions = predictions.detach().cpu().numpy()
    targets = targets.detach().cpu().numpy()

    # Pearson correlation
    pearson, _ = pearsonr(predictions, targets)

    # RMSE
    rmse = np.sqrt(np.mean((predictions - targets) ** 2))

    return pearson, rmse


def seed_worker(worker_id):
    """Worker init function for reproducible data loading."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# =============================================================================
# MAIN TRAINING FUNCTION
# =============================================================================

def train(args):
    """Main training loop."""
    # Set seeds for reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device('cpu')

    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained(args.bert_model)

    # Create datasets
    train_dataset = GrammarScoringDataset(
        csv_path=args.train_csv,
        audio_dir=args.audio_dir,
        tokenizer=tokenizer,
        max_audio_sec=args.max_audio_sec,
        is_train=True
    )

    val_dataset = GrammarScoringDataset(
        csv_path=args.val_csv,
        audio_dir=args.audio_dir,
        tokenizer=tokenizer,
        max_audio_sec=args.max_audio_sec,
        is_train=False
    )

    # Create data loaders
    g = torch.Generator()
    g.manual_seed(args.seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
        collate_fn=lambda batch: collate_fn(batch, None)
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        worker_init_fn=seed_worker,
        generator=g,
        collate_fn=lambda batch: collate_fn(batch, None)
    )

    # Create model
    model = GrammarScoringModel(
        d_model=args.d_model,
        wav2vec2_model=args.wav2vec2_model,
        bert_model=args.bert_model,
        freeze_encoders=True
    )
    model = model.to(device)

    # Count parameters
    trainable, frozen = count_parameters(model)
    print(f"Frozen parameters: {frozen:,}")
    print(f"Trainable parameters: {trainable:,}")

    # Create optimizer
    param_groups = get_parameter_groups(
        model,
        lr_sequence=args.lr_sequence,
        lr_head=args.lr_head,
        weight_decay=args.weight_decay
    )

    # Print parameter groups
    print("\nParameter groups:")
    for i, group in enumerate(param_groups):
        print(f"  Group {i+1} ({group['name']}): lr={group['lr']}, weight_decay={group['weight_decay']}, params={len(group['params'])}")

    optimizer = AdamW(param_groups)

    # Create scheduler
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.1)  # 10% warmup
    scheduler = CosineWarmupScheduler(optimizer, warmup_steps, total_steps)

    # Loss functions
    l1_loss_fn = nn.L1Loss()
    mse_loss_fn = nn.MSELoss()

    # Training loop
    best_val_rmse = float('inf')

    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0.0
        epoch_l1 = 0.0
        epoch_mse = 0.0
        epoch_grad_norm = 0.0
        num_batches = 0

        for batch in train_loader:
            if batch is None:
                continue

            waveforms = batch['waveforms'].to(device)
            audio_mask = batch['audio_mask'].to(device)
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            scores = batch['scores'].to(device)

            # Forward pass
            predictions = model(waveforms, audio_mask, input_ids, attention_mask)

            # Compute losses
            l1_loss = l1_loss_fn(predictions, scores)
            mse_loss = mse_loss_fn(predictions, scores)

            # Weighted sum
            total_loss = args.l1_weight * l1_loss + args.mse_weight * mse_loss

            # Backward pass
            optimizer.zero_grad()
            total_loss.backward()

            # Gradient clipping (optional but good practice)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            # Accumulate
            epoch_loss += total_loss.item()
            epoch_l1 += l1_loss.item()
            epoch_mse += mse_loss.item()
            epoch_grad_norm += grad_norm.item()
            num_batches += 1

        # Print training stats
        avg_loss = epoch_loss / num_batches
        avg_l1 = epoch_l1 / num_batches
        avg_mse = epoch_mse / num_batches
        avg_grad_norm = epoch_grad_norm / num_batches

        print(f"\nEpoch {epoch+1}/{args.epochs}")
        print(f"  Train Loss: {avg_loss:.4f} (L1: {avg_l1:.4f}, MSE: {avg_mse:.4f})")
        print(f"  Gradient Norm: {avg_grad_norm:.4f}")

        # Validation
        model.eval()
        val_predictions = []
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

                val_predictions.append(predictions.cpu())
                val_targets.append(scores)

        val_predictions = torch.cat(val_predictions)
        val_targets = torch.cat(val_targets)

        pearson, rmse = compute_metrics(val_predictions, val_targets)

        print(f"  Val Pearson: {pearson:.4f}, Val RMSE: {rmse:.4f}")

        # Save checkpoint
        is_best = rmse < best_val_rmse
        if is_best:
            best_val_rmse = rmse

        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'best_val_rmse': best_val_rmse,
            'args': vars(args)
        }

        torch.save(checkpoint, args.checkpoint_path)
        if is_best:
            torch.save(checkpoint, args.checkpoint_path.replace('.pt', '_best.pt'))

        print(f"  Checkpoint saved to {args.checkpoint_path}")

    print("\nTraining completed!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Grammar Score Training')

    # Data
    parser.add_argument('--train_csv', type=str, required=True, help='Path to training CSV')
    parser.add_argument('--val_csv', type=str, required=True, help='Path to validation CSV')
    parser.add_argument('--audio_dir', type=str, required=True, help='Directory containing audio files')

    # Model
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--wav2vec2_model', type=str, default='facebook/wav2vec2-base-960h')
    parser.add_argument('--bert_model', type=str, default='bert-base-uncased')

    # Training
    parser.add_argument('--epochs', type=int, default=10, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=4, help='Batch size')
    parser.add_argument('--lr_sequence', type=float, default=1e-5, help='LR for sequence layers')
    parser.add_argument('--lr_head', type=float, default=1e-3, help='LR for head and gates')
    parser.add_argument('--weight_decay', type=float, default=0.01, help='Weight decay')
    parser.add_argument('--l1_weight', type=float, default=0.5, help='Weight for L1 loss')
    parser.add_argument('--mse_weight', type=float, default=0.5, help='Weight for MSE loss')
    parser.add_argument('--max_audio_sec', type=int, default=60, help='Max audio seconds')

    # System
    parser.add_argument('--num_workers', type=int, default=2, help='DataLoader workers')
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--checkpoint_path', type=str, default='checkpoint.pt', help='Checkpoint path')

    args = parser.parse_args()

    train(args)
