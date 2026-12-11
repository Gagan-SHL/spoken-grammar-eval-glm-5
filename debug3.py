#!/usr/bin/env python3
"""Deep debug to find the issue"""

import torch
from train import GrammarScoringModel

model = GrammarScoringModel(d_model=256)

# Check all parameters
print("Checking parameters...")
for name, p in model.named_parameters():
    print(f"  {name}: type={type(p)}, numel={type(p.numel)}")

print("\nManual count:")
trainable = 0
frozen = 0
for p in model.parameters():
    if p.requires_grad:
        trainable += p.numel()
    else:
        frozen += p.numel()
print(f"  Trainable: {trainable:,}")
print(f"  Frozen: {frozen:,}")
