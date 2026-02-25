import discord
from discord.ext import commands
import discord.ext.voice_recv as voice_recv
import collections
import time
import asyncio
import numpy as np
import torch
import torchaudio
from transformers import pipeline
import re
import os
from dotenv import load_dotenv
import discord.ext.voice_recv.opus as voice_opus
from discord.opus import OpusError

# Monkey Patch: discord-ext-voice-recv crashes on corrupted streams from UDP.
# Catch the error and return 20ms of silence so the router thread survives.
original_decode_packet = voice_opus.PacketDecoder._decode_packet
def patched_decode_packet(self, packet):
    try:
        return original_decode_packet(self, packet)
    except OpusError as e:
        print(f"Ignored corrupted Opus packet: {e}")
        # 960 frames * 2 channels * 2 bytes = 3840
        return packet, b'\x00' * 3840
voice_opus.PacketDecoder._decode_packet = patched_decode_packet

load_dotenv()

TOKEN = os.getenv("DISCORD_TOKEN")

print("Loading Kotoba Whisper...")
# kotoba-whisper-v2.0 on CUDA
pipe = pipeline(
    "automatic-speech-recognition",
    model="kotoba-tech/kotoba-whisper-v2.0",
    device="cuda",
    chunk_length_s=15,
    batch_size=16
)
ja_token_id = pipe.tokenizer.convert_tokens_to_ids("<|ja|>")

print("Loading Silero VAD...")
model_vad, utils = torch.hub.load(
    repo_or_dir='snakers4/silero-vad',
    model='silero_vad',
    force_reload=False,
    trust_repo=True
)
(get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils

intents = discord.Intents.default()
intents.message_content = True
intents.voice_states = True
bot = commands.Bot(command_prefix='!', intents=intents)

audio_queue = asyncio.Queue()

def has_japanese(text: str) -> bool:
    """Check if the transcription contains Hiragana or Katakana."""
    return bool(re.search(r'[\u3040-\u309F\u30A0-\u30FF]', text))

class JapaneseEnforcerSink(voice_recv.AudioSink):
    def __init__(self, vc, channel):
        super().__init__()
        self.vc = vc
        self.channel = channel
        self.user_buffers = collections.defaultdict(bytearray)
        self.user_join_times = {}

    def wants_opus(self) -> bool:
        return False

    def write(self, user, data):
        if not user or user.bot:
            return

        if user.id not in self.user_join_times:
            self.user_join_times[user.id] = time.time()
        
        # 5-second grace period
        if time.time() - self.user_join_times[user.id] < 5.0:
            return

        # discord.py provides 48kHz stereo, 16-bit PCM (which is 4 bytes per sample frame: 2 channels * 2 bytes)
        self.user_buffers[user.id].extend(data.pcm)

        # 3 seconds = 48000 * 4 bytes = 576,000 bytes
        if len(self.user_buffers[user.id]) >= 576000:
            chunk = self.user_buffers[user.id][:576000]
            del self.user_buffers[user.id][:576000]
            
            # Put in queue for inference
            bot.loop.call_soon_threadsafe(
                audio_queue.put_nowait, 
                (user, chunk, self.channel)
            )

    def cleanup(self):
        self.user_buffers.clear()
        self.user_join_times.clear()

async def process_audio_worker():
    while True:
        user, pcm_bytes, channel = await audio_queue.get()
        try:
            await process_audio(user, pcm_bytes, channel)
        except Exception as e:
            print(f"Error processing audio for {user}: {e}")
        finally:
            audio_queue.task_done()

async def process_audio(user: discord.Member, pcm_bytes: bytearray, channel: discord.TextChannel):
    # Process inference in thread without blocking asyncio loop
    def _run_inference():
        # Convert PCM bytes to float tensor. Using torch.frombuffer per user's tip for massive speedup.
        pcm_tensor = torch.frombuffer(pcm_bytes, dtype=torch.int16).float() / 32768.0

        # It's stereo, convert to mono
        pcm_tensor = pcm_tensor.view(-1, 2).mean(dim=1)

        # Resample to 16kHz for model
        resampler = torchaudio.transforms.Resample(orig_freq=48000, new_freq=16000)
        audio_16k = resampler(pcm_tensor)

        # Apply Silero VAD to drop pure silence
        speech_timestamps = get_speech_timestamps(audio_16k, model_vad, sampling_rate=16000)
        if not speech_timestamps:
            return None # Just silence
        
        valid_audio = collect_chunks(speech_timestamps, audio_16k)
        
        # If the valid speech is too short (e.g. less than 0.5s), don't bother evaluating it yet
        if len(valid_audio) < 16000 * 0.5:
            return None
            
        valid_audio_np = valid_audio.numpy()

        # Run language detection using Kotoba-Whisper natively
        inputs = pipe.feature_extractor(valid_audio_np, sampling_rate=16000, return_tensors="pt")
        input_features = inputs.input_features.to("cuda").to(pipe.model.dtype)
        decoder_input_ids = torch.tensor([[50258]]).to("cuda") # <|startoftranscript|>
        with torch.no_grad():
            logits = pipe.model(input_features, decoder_input_ids=decoder_input_ids).logits
        
        lang_logits = logits[0, -1, :]
        probs = torch.nn.functional.softmax(lang_logits, dim=-1)
        ja_prob = probs[ja_token_id].item()

        # Run Kotoba Whisper inference for transcription
        result = pipe(valid_audio_np, generate_kwargs={"task": "transcribe"})
        return {"text": result.get("text", ""), "ja_prob": ja_prob}

    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(None, _run_inference)
    
    if result is None:
        return

    text = result["text"]
    ja_prob = result["ja_prob"]
    print(f"[{user.display_name}] Transcript: {text} | JA Confidence: {ja_prob:.2%}")

    # For MVP, checking if it contains japanese chars.
    has_jap = has_japanese(text)
    
    # Allow pure numbers/punctuation (like "1, 2, 3") ONLY if language confidence is >= 0.5.
    is_numbers_only = bool(re.fullmatch(r'[\d\s\,\.\?\!\-]*', text))
    
    # Kick condition:
    # If the bot is less than 50% confident that the audio is Japanese, kick them immediately.
    # Otherwise, if it IS confident (>= 0.5), but the text has no Japanese AND it's not simply numbers, kick them.
    # (Because if the text has no Japanese and it's not numbers, it means it's likely a weird transliteration failure or English).
    # With Kotoba-Whisper, English audio WILL result in Japanese characters (Katakana translation). 
    # But because ja_prob will be < 0.5, they will be kicked!
    # If they speak Japanese numbers ("ichi ni san"), ja_prob will be > 0.5. has_jap will be False. is_numbers_only is True. Allowed!
    
    should_kick = False
    if ja_prob < 0.5:
        should_kick = True
        reason = f"Japanese confidence ({ja_prob:.2%}) was below 50% threshold."
    elif not has_jap and not is_numbers_only:
        should_kick = True
        reason = "No Japanese characters were detected in the transcription."

    if should_kick:
        print(f"[{user.display_name}] Kicking - {reason} Text: {text}")
        try:
            # Move to None kicks them from the VC
            await user.move_to(None, reason="Failed to speak Japanese within a 3-second window.")
            await channel.send(f"User {user.display_name} was kicked for not speaking Japanese.")
            # Clear their buffer on kick
            for vc in bot.voice_clients:
                if isinstance(vc, voice_recv.VoiceRecvClient):
                    if hasattr(vc.sink, 'user_buffers') and user.id in vc.sink.user_buffers:
                        del vc.sink.user_buffers[user.id]
                    if hasattr(vc.sink, 'user_join_times') and user.id in vc.sink.user_join_times:
                        del vc.sink.user_join_times[user.id]
        except discord.Forbidden:
            await channel.send("I don't have permission to move members out of the voice channel!")
        except discord.HTTPException as e:
            print(f"Failed to kick user: {e}")

@bot.event
async def on_ready():
    print(f"Logged in as {bot.user} (ID: {bot.user.id})")
    print("Starting audio worker...")
    bot.loop.create_task(process_audio_worker())

@bot.command()
async def join(ctx):
    """Joins the user's current voice channel."""
    if not ctx.author.voice:
        await ctx.send("You are not connected to a voice channel.")
        return
        
    destination = ctx.author.voice.channel
    
    if ctx.voice_client:
        await ctx.voice_client.move_to(destination)
    else:
        # Use VoiceRecvClient from discord-ext-voice-recv to read audio
        vc = await destination.connect(cls=voice_recv.VoiceRecvClient)
        print(f"Connected to {destination.name}")
        
        # Start listening and writing to the sink
        sink = JapaneseEnforcerSink(vc, ctx.channel)
        vc.listen(sink)
        await ctx.send(f"Joined {destination.name} and started monitoring. 日本語を話してください！")

@bot.event
async def on_voice_state_update(member, before, after):
    # Cleanup buffer if a user leaves the VC
    if before.channel and (not after.channel or before.channel != after.channel):
        for vc in bot.voice_clients:
            if isinstance(vc, voice_recv.VoiceRecvClient):
                if hasattr(vc.sink, 'user_buffers') and member.id in vc.sink.user_buffers:
                    del vc.sink.user_buffers[member.id]
                if hasattr(vc.sink, 'user_join_times') and member.id in vc.sink.user_join_times:
                    del vc.sink.user_join_times[member.id]

if __name__ == "__main__":
    bot.run(TOKEN)
