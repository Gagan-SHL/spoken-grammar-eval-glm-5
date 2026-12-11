# Quick check of BERT and wav2vec2 config attributes
from transformers import Wav2Vec2Model, BertModel

wav2vec2 = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h')
bert = BertModel.from_pretrained('bert-base-uncased')

print("Wav2Vec2 config:")
print(f"  num_hidden_layers: {wav2vec2.config.num_hidden_layers}")
print(f"  type: {type(wav2vec2.config.num_hidden_layers)}")
print(f"  hidden_size: {wav2vec2.config.hidden_size}")

print("\nBERT config:")
print(f"  num_hidden_layers: {bert.config.num_hidden_layers}")
print(f"  type: {type(bert.config.num_hidden_layers)}")
print(f"  hidden_size: {bert.config.hidden_size}")
