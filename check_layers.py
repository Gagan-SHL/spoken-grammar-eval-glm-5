# Check actual number of hidden layers
from transformers import Wav2Vec2Model, BertModel

wav2vec2 = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base-960h')
bert = BertModel.from_pretrained('bert-base-uncased')

# Get actual number of hidden states returned
class Dummy(torch.nn.Module):
    pass

dummy = Dummy()

# Check what output_hidden_states returns
import torch
test_audio = torch.randn(1, 16000)  # 1 second audio
test_text_ids = torch.randint(0, 30000, (1, 10))

# Get outputs
with torch.no_grad():
    wav_out = wav2vec2(test_audio, output_hidden_states=True)
    bert_out = bert(test_text_ids, output_hidden_states=True)

print(f"wav2vec2 config num_hidden_layers: {wav2vec2.config.num_hidden_layers}")
print(f"wav2vec2 hidden_states length: {len(wav_out.hidden_states)}")

print(f"bert config num_hidden_layers: {bert.config.num_hidden_layers}")
print(f"bert hidden_states length: {len(bert_out.hidden_states)}")
