# Japanese-Only Discord Voice Bot

A Discord bot that monitors a voice channel in real-time and disconnects any user who fails to speak Japanese. P.S. This was [Roy Lee's](https://www.linkedin.com/in/royhjlee/) idea.

## Features

- **Real-time Voice Monitoring**: Captures audio streams from multiple users simultaneously.
- **Speech-to-Text**: Utilizes `kotoba-tech/kotoba-whisper-v2.0` (based on Whisper-large-v3) for high-accuracy Japanese transcription.
- **Language Detection**: Uses native Whisper language probabilities to ensure the user is actually speaking Japanese (not just English being translated into Katakana).
- **Silence Removal**: Integrates Silero VAD to ignore background noise and silence.
- **Automatic Enforcement**: Kicks users from the voice channel if they speak for more than 3 seconds without detectable Japanese or if the language confidence is below 50%.
- **Resilient Audio Loop**: Includes a monkey-patch to handle corrupted Opus streams gracefully without crashing.

## Requirements

- Python 3.10+
- NVIDIA GPU with CUDA (Optimized for RTX 3090 Ti)
- FFmpeg installed on the system

## Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kemsig/japanese-only-vc.git
   cd japanese-only-vc
   ```

2. **Set up a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Configuration

1. **Copy the example environment file**:
   ```bash
   cp .env.example .env
   ```
2. **Edit `.env`** and replace `your_token_here` with your actual Discord Bot Token.

Alternatively, you can set it as an environment variable directly:
```bash
export DISCORD_TOKEN='your_token_here'
```

## Usage

1. Start the bot:
   ```bash
   python bot.py
   ```
2. In Discord, join a voice channel.
3. Type `!join` in a text channel where the bot has access.
4. The bot will join and start monitoring. Speak Japanese to stay in the channel!

## Project Structure

- `bot.py`: The main bot script.
- `requirements.txt`: List of Python dependencies.
- `tests/`: Contains diagnostic scripts and sample audio files.

## License

MIT
