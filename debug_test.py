#!/usr/bin/env python3
"""Debug test to find the issue"""

import torch
import torch.nn as nn
from transformers import Wav2Vec2Model, BertModel

print("Loading wav2vec2...")
wav2vec2 = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h')
print(f"wav2vec2 config: {wav2vec2.config}")
print(f"num_hidden_layers attr exists: {hasattr(wav2vec2.config, 'num_hidden_layers')}")
print(f"num_hidden_layers value: {wav2vec2.config.num_hidden_layers}")
print(f"num_hidden_layers type: {type(wav2vec2.config.num_hidden_layers)}")

# The issue might be in accessing as a method
num_layers = wav2vec2.config.num_hidden_layers
print(f"num_layers: {num_layers}")
print(f"num_layers + 1 = {num_layers + 1}")

# Now try creating the model
print("\nLoading BERT...")
bert = BertModel.from_pretrained('bert-base-uncased')
print(f"BERT num_hidden_layers: {bert.config.num_hidden_layers}")

print("\nAll checks passed!")
