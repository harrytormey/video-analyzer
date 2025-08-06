# 🎬 Video Scene Analyzer

A powerful Python CLI tool for **real** video scene analysis using actual vision models (BLIP/BLIP-2) and optional language models. No hallucination - only analyzes what the models can actually see!

## ✨ Features

- 🖼️ **Real Vision Analysis**: Uses BLIP-2/BLIP for actual keyframe image analysis (no fake descriptions!)
- 🎭 **Scene Detection**: Automatic scene boundary detection using FFmpeg
- 🔍 **Configurable Keyframes**: Extract 4-12 keyframes per scene at strategic intervals
- 🎙️ **Audio Transcription**: Optional Whisper integration for speech-to-text
- 🧠 **Multiple LLM Support**: Ollama (local), OpenAI, Anthropic for text summarization
- 📊 **Rich Output**: JSON + Markdown reports with detailed visual analysis
- 🎨 **Visual Style Analysis**: Lighting, composition, colors, mood detection

## 🚀 Quick Start

### Prerequisites

- Python 3.8+
- FFmpeg (for video processing)
- Optional: Ollama (for local LLMs)

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/yourusername/video-analyzer.git
cd video-analyzer
```

2. **Create virtual environment:**
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Install FFmpeg:**
```bash
# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt update && sudo apt install ffmpeg

# Windows
# Download from https://ffmpeg.org/download.html
```

5. **Optional: Install Whisper for audio transcription:**
```bash
pip install openai-whisper
```

### Basic Usage

```bash
# Analyze video with vision model only
python3 cli.py analyze input.mp4

# With Ollama text LLM for enhanced summaries
python3 cli.py analyze input.mp4 --llm ollama:mistral

# More keyframes for action scenes
python3 cli.py analyze input.mp4 --keyframes-per-scene 8

# Custom output directory
python3 cli.py analyze input.mp4 --output-dir ./my-analysis/

# Generate timeline summary
python3 cli.py summarize ./output/scene_analysis.json
```

## 🔧 Configuration Options

### Vision Models
- `blip2` - BLIP-2 for image captioning (default)
- `blip` - Original BLIP model (fallback)

### Language Models (Optional)
- `ollama:model-name` - Local Ollama models (e.g., `ollama:mistral`, `ollama:gpt-oss:120b`)
- `openai:gpt-4` - OpenAI GPT-4 (requires `OPENAI_API_KEY`)
- `anthropic:claude-3-opus` - Anthropic Claude (requires `ANTHROPIC_API_KEY`)

### Advanced Options

```bash
# Scene detection sensitivity (0.1-1.0)
--scene-threshold 0.3

# Keyframes per scene (4-12)
--keyframes-per-scene 6

# Disable audio transcription
--no-transcribe

# Disable keyframe saving
--no-frames
```

## 📁 Output Structure

```
output/
├── scene_analysis.json          # Complete analysis results
├── timeline.md                  # Timeline summary (if generated)
├── scenes/
│   ├── scene_001.json          # Individual scene data
│   ├── scene_001.md            # Scene markdown report
│   └── ...
└── frames/
    ├── scene_001_01.jpg        # Extracted keyframes
    ├── scene_001_02.jpg
    └── ...
```

## 🛠️ Setup for Different Environments

### Local LLMs with Ollama

1. **Install Ollama:**
```bash
# macOS/Linux
curl -fsSL https://ollama.ai/install.sh | sh

# Or download from https://ollama.ai/
```

2. **Download a model:**
```bash
ollama pull mistral
ollama pull gpt-oss:120b  # Large model, requires ~70GB RAM
```

3. **Start Ollama server:**
```bash
ollama serve
```

### OpenAI API

1. **Set API key:**
```bash
export OPENAI_API_KEY="your-api-key-here"
```

2. **Use with CLI:**
```bash
python3 cli.py analyze input.mp4 --llm openai:gpt-4
```

### Anthropic API

1. **Set API key:**
```bash
export ANTHROPIC_API_KEY="your-api-key-here"
```

2. **Use with CLI:**
```bash
python3 cli.py analyze input.mp4 --llm anthropic:claude-3-opus
```

## 📋 Example Output

### Scene Analysis
```json
{
  "id": "scene_001",
  "start_time": "00:00:00.000",
  "end_time": "00:00:03.128",
  "duration": 3.128,
  "keyframe_captions": [
    "a dog is standing next to a snowman",
    "a dog is looking at a snowman in the snow",
    "a dog is sitting next to a snowman"
  ],
  "visual_style": {
    "dominant_colors": ["white", "brown", "blue"],
    "lighting": "bright natural daylight with soft shadows",
    "composition": "medium wide shot with centered subjects"
  },
  "narrative": {
    "scene_type": "establishing",
    "mood": "playful",
    "location": "outdoor"
  },
  "audio_transcript": "Dogs don't know what's good for them."
}
```

### Markdown Report
```markdown
# Scene 001: 00:00:00.000 → 00:00:03.128

## 🖼️ Keyframe Analysis (Real Vision Model Output):
- **Frame 1**: a dog is standing next to a snowman
- **Frame 2**: a dog is looking at a snowman in the snow
- **Frame 3**: a dog is sitting next to a snowman

## 🎨 Visual Analysis:
- **Colors**: white, brown, blue
- **Lighting**: bright natural daylight with soft shadows
- **Composition**: medium wide shot with centered subjects

## 🎙️ Audio Transcript:
"Dogs don't know what's good for them."
```

## 🧠 Model Information

The tool displays which models are being used:
- **Vision Model**: BLIP-2 (Salesforce/blip-image-captioning-base)
- **Text Model**: ollama:gpt-oss:120b (if specified)
- **Audio Model**: whisper (if enabled)

## ❗ Important Notes

- **First run downloads models** (~1-3GB for vision models)
- **CPU vs GPU**: Automatically detects CUDA for faster processing
- **Memory requirements**: 8GB+ RAM recommended for larger models
- **No hallucination**: Only analyzes what vision models can actually see

## 🐛 Troubleshooting

### Common Issues

**1. "ModuleNotFoundError: No module named 'torch'"**
```bash
pip install torch torchvision transformers
```

**2. "FFmpeg not found"**
```bash
# Install FFmpeg for your system
brew install ffmpeg  # macOS
sudo apt install ffmpeg  # Ubuntu
```

**3. "Ollama connection failed"**
```bash
# Start Ollama server
ollama serve
# Or install Ollama from https://ollama.ai/
```

**4. "Vision model loading failed"**
```bash
# Install protobuf
pip install protobuf
# Clear model cache if corrupted
rm -rf ~/.cache/huggingface/
```

### Performance Tips

- Use `--keyframes-per-scene 4` for faster processing
- Use CPU-optimized models for systems without GPU
- Set `TOKENIZERS_PARALLELISM=false` to avoid warnings

## 📜 License

MIT License - see LICENSE file for details.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 🙏 Acknowledgments

- [BLIP-2](https://github.com/salesforce/LAVIS) by Salesforce for vision-language understanding
- [Whisper](https://github.com/openai/whisper) by OpenAI for audio transcription
- [Ollama](https://ollama.ai/) for local LLM serving
- [FFmpeg](https://ffmpeg.org/) for video processing