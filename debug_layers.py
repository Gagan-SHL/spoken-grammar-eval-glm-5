# Debug layer combinations
import torch
import sys

# Force fresh import
if 'train' in sys.modules:
    del sys.modules['train']

from transformers import Wav2Vec2Model, BertModel
from train import WeightedLayerCombination

wav2vec2 = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h')
bert = BertModel.from_pretrained('bert-base-uncased')

# Create layer combination modules as in model
num_wav2vec2_layers = wav2vec2.config.num_hidden_layers + 1
num_bert_layers = bert.config.num_hidden_layers + 1

print(f"Creating WeightedLayerCombination with {num_wav2vec2_layers} layers for wav2vec2")
print(f"Creating WeightedLayerCombination with {num_bert_layers} layers for BERT")

audio_layer_comb = WeightedLayerCombination(num_wav2vec2_layers)
text_layer_comb = WeightedLayerCombination(num_bert_layers)

# Test with actual data
test_audio = torch.randn(2, 16000)
test_ids = torch.randint(0, 30000, (2, 10))

with torch.no_grad():
    wav_out = wav2vec2(test_audio, output_hidden_states=True)
    bert_out = bert(test_ids, output_hidden_states=True)

print(f"\nActual wav2vec2 hidden_states length: {len(wav_out.hidden_states)}")
print(f"Actual BERT hidden_states length: {len(bert_out.hidden_states)}")

# Test layer combination
try:
    combined_audio = audio_layer_comb(wav_out.hidden_states)
    print(f"Audio combined shape: {combined_audio.shape}")
except Exception as e:
    print(f"Audio layer combination error: {e}")

try:
    combined_text = text_layer_comb(bert_out.hidden_states)
    print(f"Text combined shape: {combined_text.shape}")
except Exception as e:
    print(f"Text layer combination error: {e}")
