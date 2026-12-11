#!/usr/bin/env python3
"""Force reimport and test"""

import importlib
import sys

# Remove cached module
if 'train' in sys.modules:
    del sys.modules['train']

# Force fresh import
import train
importlib.reload(train)

from train import GrammarScoringModel, count_parameters

print("Creating model...")
model = GrammarScoringModel(d_model=256)
print("Model created!")

print("\nCounting parameters...")
trainable, frozen = count_parameters(model)
print(f"  Trainable: {trainable:,}")
print(f"  Frozen: {frozen:,}")
