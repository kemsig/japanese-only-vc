import torch
from transformers import pipeline
import numpy as np

pipe = pipeline(
    "automatic-speech-recognition",
    model="kotoba-tech/kotoba-whisper-v2.0",
    device="cuda",
    chunk_length_s=15,
    batch_size=16
)

import soundfile as sf
import torch

print("Pipe created.")
# Load the audio
audio, sr = sf.read("test_ja.wav")
print("Audio loaded", audio.shape, sr)
# convert to mono
if len(audio.shape) > 1:
    audio = audio.mean(axis=1)

audio_16k = audio.astype(np.float32)

print("Loading Kotoba...")
from transformers import pipeline

pipe = pipeline(
    "automatic-speech-recognition",
    model="kotoba-tech/kotoba-whisper-v2.0",
    device="cuda",
    chunk_length_s=15,
    batch_size=16
)

inputs = pipe.feature_extractor(audio_16k, sampling_rate=16000, return_tensors="pt")
input_features = inputs.input_features.to("cuda").to(pipe.model.dtype)

# Let's see the logits we get from Kotoba-Whisper!
# Whisper-large-v3 usually has 50258 as startoftranscript. 
decoder_input_ids = torch.tensor([[50258]]).to("cuda")
with torch.no_grad():
    logits = pipe.model(input_features, decoder_input_ids=decoder_input_ids).logits
    
lang_logits = logits[0, -1, :]
probs = torch.nn.functional.softmax(lang_logits, dim=-1)

ja_token_id = pipe.tokenizer.convert_tokens_to_ids("<|ja|>")
en_token_id = pipe.tokenizer.convert_tokens_to_ids("<|en|>")

print(f"ja_token_id: {ja_token_id}")

ja_prob = probs[ja_token_id].item()
en_prob = probs[en_token_id].item()

top5_probs, top5_ids = torch.topk(probs, 5)
print(f"Top 5 tokens:")
for p, tid in zip(top5_probs, top5_ids):
    print(f"Token {tid.item()}: {pipe.tokenizer.decode(tid.item())} (prob: {p.item():.4%})")

print(f"Kotoba Japanese probability: {ja_prob:.4%}")
print(f"Kotoba English probability: {en_prob:.4%}")

# Let's get the token string for predicted_ids
print("Decoded tokens:")
for id in predicted_ids[0][:5]:
    print(f"{id}: {pipe.tokenizer.decode(id)}")
