#!/usr/bin/env python3
"""
End-to-end training test with synthetic data.
Force fresh imports.
"""

import os
import sys

# Clear all cached modules
modules_to_remove = [k for k in sys.modules.keys() if k.startswith('train')]
for mod in modules_to_remove:
    del sys.modules[mod]

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import random
import tempfile
import shutil
import torchaudio

from transformers import BertTokenizer, Wav2Vec2Model, BertModel
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from scipy.stats import pearsonr

print("=" * 80)
print("END-TO-END TRAINING TEST (INLINE MODEL)")
print("=" * 80)

# Define the model inline to avoid caching issues
class WeightedLayerCombination(nn.Module):
    def __init__(self, num_layers):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.zeros(num_layers))

    def forward(self, all_hidden_states):
        weights = F.softmax(self.layer_weights, dim=0)
        stacked = torch.stack(all_hidden_states, dim=0)
        weighted = (weights.view(-1, 1, 1, 1) * stacked).sum(dim=0)
        return weighted


class MaskedAttentionPooling(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model))
        self.scale = d_model ** -0.5

    def forward(self, x, mask=None):
        batch_size = x.shape[0]
        query = self.query.expand(batch_size, -1, -1)
        attn = torch.bmm(query, x.transpose(1, 2)) * self.scale
        if mask is not None:
            attn = attn.masked_fill(~mask.unsqueeze(1), float('-inf'))
        attn = F.softmax(attn, dim=-1)
        out = torch.bmm(attn, x).squeeze(1)
        return out


class CrossModalAttention(nn.Module):
    def __init__(self, d_model, num_heads=4):
        super().__init__()
        self.cross_attn = nn.MultiheadAttention(d_model, num_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, text_seq, audio_seq, audio_mask=None):
        key_padding_mask = ~audio_mask if audio_mask is not None else None
        attn_out, _ = self.cross_attn(
            query=text_seq,
            key=audio_seq,
            value=audio_seq,
            key_padding_mask=key_padding_mask
        )
        out = self.norm(text_seq + attn_out)
        return out


class GatedFusion(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.gate_proj = nn.Linear(3 * d_model, 3 * d_model)

    def forward(self, a, t, c):
        concat = torch.cat([a, t, c], dim=-1)
        gate_logits = self.gate_proj(concat)
        gate_logits = gate_logits.view(-1, 3, a.shape[-1])
        gates = F.softmax(gate_logits, dim=1)
        stacked = torch.stack([a, t, c], dim=1)
        fused = (gates * stacked).sum(dim=1)
        return fused


class GrammarScoringModel(nn.Module):
    def __init__(self, d_model=256, wav2vec2_model='facebook/wav2vec2-base-960h',
                 bert_model='bert-base-uncased', freeze_encoders=True):
        super().__init__()

        # Audio encoder
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_model)
        self.wav2vec2_hidden = self.wav2vec2.config.hidden_size
        self.num_wav2vec2_layers = self.wav2vec2.config.num_hidden_layers + 1

        if freeze_encoders:
            for param in self.wav2vec2.parameters():
                param.requires_grad = False

        self.audio_layer_combination = WeightedLayerCombination(self.num_wav2vec2_layers)
        self.audio_proj = nn.Linear(self.wav2vec2_hidden, d_model)
        self.audio_transformer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, batch_first=True
        )
        self.audio_pooling = MaskedAttentionPooling(d_model)

        # Text encoder
        self.bert = BertModel.from_pretrained(bert_model)
        self.bert_hidden = self.bert.config.hidden_size
        self.num_bert_layers = self.bert.config.num_hidden_layers + 1

        if freeze_encoders:
            for param in self.bert.parameters():
                param.requires_grad = False

        self.text_layer_combination = WeightedLayerCombination(self.num_bert_layers)
        self.text_proj = nn.Linear(self.bert_hidden, d_model)
        self.text_gru = nn.GRU(d_model, d_model // 2, bidirectional=True, batch_first=True)
        self.text_pool_proj = nn.Linear(d_model, d_model)

        # Cross-modal
        self.cross_modal = CrossModalAttention(d_model, num_heads=4)
        self.cross_pooling = MaskedAttentionPooling(d_model)

        # Fusion
        self.fusion = GatedFusion(d_model)

        # Scoring head
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model // 2, 1)
        )

        self.d_model = d_model

    def get_audio_features(self, waveforms, audio_mask):
        with torch.no_grad():
            outputs = self.wav2vec2(
                waveforms,
                attention_mask=audio_mask,
                output_hidden_states=True,
                return_dict=True
            )

        all_hidden = outputs.hidden_states
        combined = self.audio_layer_combination(all_hidden)
        audio_seq = self.audio_proj(combined)

        if audio_seq.shape[1] != audio_mask.shape[1]:
            seq_len = audio_seq.shape[1]
            valid_frames = audio_mask.sum(dim=1).float() / 320
            new_mask = torch.arange(seq_len, device=audio_seq.device).unsqueeze(0) < valid_frames.unsqueeze(1)
            audio_mask_for_attn = new_mask
        else:
            audio_mask_for_attn = audio_mask

        transformer_mask = ~audio_mask_for_attn
        audio_seq = self.audio_transformer(audio_seq, src_key_padding_mask=transformer_mask)
        audio_vec = self.audio_pooling(audio_seq, mask=audio_mask_for_attn)

        return audio_seq, audio_vec, audio_mask_for_attn

    def get_text_features(self, input_ids, attention_mask):
        with torch.no_grad():
            outputs = self.bert(
                input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                return_dict=True
            )

        all_hidden = outputs.hidden_states
        combined = self.text_layer_combination(all_hidden)
        text_seq = self.text_proj(combined)

        lengths = attention_mask.sum(dim=1).cpu()
        packed = pack_padded_sequence(
            text_seq, lengths, batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.text_gru(packed)
        gru_out, _ = pad_packed_sequence(packed_out, batch_first=True)

        mask_expanded = attention_mask.unsqueeze(-1).float()
        mean_pool = (gru_out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1e-9)
        gru_out_masked = gru_out.masked_fill(~attention_mask.unsqueeze(-1).bool(), float('-inf'))
        max_pool = gru_out_masked.max(dim=1)[0]
        pooled = mean_pool + max_pool
        text_vec = self.text_pool_proj(pooled)

        return gru_out, text_vec

    def forward(self, waveforms, audio_mask, input_ids, attention_mask):
        audio_seq, audio_vec, audio_mask_reduced = self.get_audio_features(waveforms, audio_mask)
        text_seq, text_vec = self.get_text_features(input_ids, attention_mask)
        cross_seq = self.cross_modal(text_seq, audio_seq, audio_mask_reduced)
        cross_vec = self.cross_pooling(cross_seq, mask=attention_mask.bool())
        fused = self.fusion(audio_vec, text_vec, cross_vec)
        score = self.mlp(fused).squeeze(-1)
        score = torch.clamp(score, min=1.0, max=5.0)
        return score


# Simple dataset
class SimpleDataset(Dataset):
    def __init__(self, csv_path, audio_dir, tokenizer, max_audio_sec=60, sample_rate=16000, is_train=True):
        self.df = pd.read_csv(csv_path)
        self.audio_dir = audio_dir
        self.tokenizer = tokenizer
        self.max_audio_sec = max_audio_sec
        self.sample_rate = sample_rate
        self.is_train = is_train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        sample_id = row['sample_id']
        audio_path = os.path.join(self.audio_dir, row['audio_path'])
        transcript = row['transcript']
        score = float(row['score'])

        try:
            waveform, sr = torchaudio.load(audio_path)
        except:
            return None

        if sr != self.sample_rate:
            waveform = torchaudio.transforms.Resample(sr, self.sample_rate)(waveform)

        if waveform.dim() > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        waveform = waveform.squeeze(0)

        max_samples = int(self.max_audio_sec * self.sample_rate)
        if waveform.shape[0] > max_samples:
            waveform = waveform[:max_samples]

        encoding = self.tokenizer(transcript, return_tensors='pt', padding=False, truncation=True, max_length=512)

        return {
            'sample_id': sample_id,
            'waveform': waveform,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'score': torch.tensor(score, dtype=torch.float32),
            'audio_len': waveform.shape[0]
        }


def collate_fn(batch):
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None

    audio_lengths = [item['waveform'].shape[0] for item in batch]
    max_audio_len = max(audio_lengths)

    padded_audio = torch.zeros(len(batch), max_audio_len)
    audio_mask = torch.zeros(len(batch), max_audio_len, dtype=torch.bool)

    for i, item in enumerate(batch):
        audio_len = item['waveform'].shape[0]
        padded_audio[i, :audio_len] = item['waveform']
        audio_mask[i, :audio_len] = True

    input_ids = torch.nn.utils.rnn.pad_sequence([item['input_ids'] for item in batch], batch_first=True, padding_value=0)
    attention_masks = torch.nn.utils.rnn.pad_sequence([item['attention_mask'] for item in batch], batch_first=True, padding_value=0)
    scores = torch.stack([item['score'] for item in batch])

    return {
        'waveforms': padded_audio,
        'audio_mask': audio_mask,
        'input_ids': input_ids,
        'attention_mask': attention_masks,
        'scores': scores
    }


# Create synthetic data
temp_dir = tempfile.mkdtemp()
audio_dir = os.path.join(temp_dir, "audio")
os.makedirs(audio_dir)

sample_rate = 16000
duration = 2
num_train = 8
num_val = 4

def create_dataset(num_samples, prefix):
    data = []
    for i in range(num_samples):
        sample_id = f"{prefix}_{i:04d}"
        audio_path = f"{sample_id}.wav"

        waveform = torch.randn(1, sample_rate * duration) * 0.1
        torchaudio.save(os.path.join(audio_dir, audio_path), waveform, sample_rate)

        transcripts = ["This is a test.", "Another test sentence.", "Grammar is important."]
        score = random.randint(1, 5)

        data.append({'sample_id': sample_id, 'audio_path': audio_path, 'transcript': transcripts[i % 3], 'score': score})

    return pd.DataFrame(data)

train_df = create_dataset(num_train, "train")
val_df = create_dataset(num_val, "val")
train_csv = os.path.join(temp_dir, "train.csv")
val_csv = os.path.join(temp_dir, "val.csv")
train_df.to_csv(train_csv, index=False)
val_df.to_csv(val_csv, index=False)

print(f"Created synthetic data: {num_train} train, {num_val} val")

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

train_dataset = SimpleDataset(train_csv, audio_dir, tokenizer, max_audio_sec=duration, is_train=True)
val_dataset = SimpleDataset(val_csv, audio_dir, tokenizer, max_audio_sec=duration, is_train=False)

train_loader = DataLoader(train_dataset, batch_size=2, shuffle=True, num_workers=0, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate_fn)

print("\nInitializing model...")
model = GrammarScoringModel(d_model=128)

trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
frozen = sum(p.numel() for p in model.parameters() if not p.requires_grad)
print(f"  Frozen: {frozen:,}")
print(f"  Trainable: {trainable:,}")

# Simple parameter groups
param_groups = [
    {'params': [p for n, p in model.named_parameters() if p.requires_grad and 'layer_combination' not in n and 'fusion' not in n and 'mlp' not in n], 'lr': 1e-5, 'weight_decay': 0.01},
    {'params': [p for n, p in model.named_parameters() if p.requires_grad and ('layer_combination' in n or 'fusion' in n or 'mlp' in n)], 'lr': 1e-3, 'weight_decay': 0.01},
]

optimizer = AdamW(param_groups)

print("\nTraining for 2 epochs...")
l1_loss_fn = nn.L1Loss()
mse_loss_fn = nn.MSELoss()

for epoch in range(2):
    model.train()
    epoch_loss = 0.0
    num_batches = 0

    for batch in train_loader:
        if batch is None:
            continue

        waveforms = batch['waveforms']
        audio_mask = batch['audio_mask']
        input_ids = batch['input_ids']
        attention_mask = batch['attention_mask']
        scores = batch['scores']

        predictions = model(waveforms, audio_mask, input_ids, attention_mask)

        l1_loss = l1_loss_fn(predictions, scores)
        mse_loss = mse_loss_fn(predictions, scores)
        total_loss = 0.5 * l1_loss + 0.5 * mse_loss

        optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        epoch_loss += total_loss.item()
        num_batches += 1

    # Validation
    model.eval()
    val_preds = []
    val_targets = []

    with torch.no_grad():
        for batch in val_loader:
            if batch is None:
                continue
            predictions = model(batch['waveforms'], batch['audio_mask'], batch['input_ids'], batch['attention_mask'])
            val_preds.append(predictions)
            val_targets.append(batch['scores'])

    val_preds = torch.cat(val_preds).numpy()
    val_targets = torch.cat(val_targets).numpy()

    pearson, _ = pearsonr(val_preds, val_targets)
    rmse = np.sqrt(np.mean((val_preds - val_targets) ** 2))

    print(f"  Epoch {epoch+1}: loss={epoch_loss/num_batches:.4f}, Pearson={pearson:.4f}, RMSE={rmse:.4f}")

# Save and load checkpoint
checkpoint_path = os.path.join(temp_dir, "checkpoint.pt")
torch.save({'model_state_dict': model.state_dict()}, checkpoint_path)

model2 = GrammarScoringModel(d_model=128)
model2.load_state_dict(torch.load(checkpoint_path)['model_state_dict'])
print("\n✓ Checkpoint save/load works")

shutil.rmtree(temp_dir)
print("✓ Cleanup complete")

print("\n" + "=" * 80)
print("END-TO-END TEST PASSED!")
print("=" * 80)
