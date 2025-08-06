#!/usr/bin/env python3
"""
🧠 Scene-by-Scene Video Analyzer CLI
Uses actual vision models (BLIP-2/LLaVA) for keyframe analysis
"""

import os
import json
import typer
import requests
from typing import Optional
from pathlib import Path
from rich.console import Console
from rich.panel import Panel

from language_model import LanguageModel, detect_best_model
from vision_model import VisionModel
from analyze import SceneAnalyzer
from whisper_utils import WhisperTranscriber

app = typer.Typer(help="🎬 Scene-by-Scene Video Analyzer CLI with Vision Models")
console = Console()

def show_banner():
    """Display welcome banner and environment check"""
    banner_text = """
🎬 Scene Analyzer CLI
🧠 Powered by Vision Models + Local LLMs
📹 Ready to process your video...
    """
    console.print(Panel(banner_text.strip(), title="Video Analyzer", border_style="blue"))
    
    console.print("\n[cyan]Checking environment...[/cyan]")
    
    # Check Ollama for text LLMs
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            models = response.json().get("models", [])
            model_names = [model["name"] for model in models]
            console.print("✅ Ollama is running")
            console.print(f"📦 Available text models: {', '.join(model_names)}")
        else:
            console.print("⚠️ Ollama is not responding")
    except requests.exceptions.RequestException:
        console.print("⚠️ Ollama is not running")
        console.print("💡 Start Ollama with: `ollama serve` for text LLM features")
    
    # Check API keys
    if os.getenv("OPENAI_API_KEY"):
        console.print("✅ OpenAI API key detected")
    if os.getenv("ANTHROPIC_API_KEY"):
        console.print("✅ Anthropic API key detected")
    
    # Check vision model availability
    try:
        from transformers import BlipProcessor, BlipForConditionalGeneration
        console.print("✅ Transformers available for vision models")
    except ImportError:
        console.print("❌ Transformers not installed - vision analysis will fail")
        console.print("💡 Install with: pip install transformers torch torchvision")
    
    console.print()

@app.command()
def analyze(
    input: Path = typer.Argument(..., help="Input video file (.mp4 or .mov)"),
    output_dir: Path = typer.Option("./output/", help="Output directory"),
    vision_model: str = typer.Option("blip2", help="Vision model to use (blip2, lava)"),
    llm: Optional[str] = typer.Option(None, help="Text LLM for summarization (e.g., 'ollama:mistral')"),
    scene_threshold: float = typer.Option(0.4, help="Scene detection threshold"),
    transcribe_audio: bool = typer.Option(True, "--transcribe/--no-transcribe", help="Transcribe audio with Whisper"),
    save_frames: bool = typer.Option(True, "--save-frames/--no-frames", help="Save extracted keyframes"),
    keyframes_per_scene: int = typer.Option(6, help="Number of keyframes to extract per scene (4-12)")
):
    """Analyze video using actual vision models for keyframe analysis"""
    show_banner()
    
    # Validate input
    if not input.exists():
        console.print(f"❌ Input file not found: {input}")
        raise typer.Exit(1)
    
    if input.suffix.lower() not in ['.mp4', '.mov']:
        console.print(f"❌ Unsupported video format: {input.suffix}")
        raise typer.Exit(1)
    
    # Create output directories
    output_dir.mkdir(parents=True, exist_ok=True)
    scenes_dir = output_dir / "scenes"
    scenes_dir.mkdir(exist_ok=True)
    
    console.print(f"🎥 Processing video: {input}")
    console.print(f"🔍 Using vision model: {vision_model}")
    if llm:
        console.print(f"🧠 Using text LLM: {llm}")
    else:
        console.print("🧠 No text LLM specified - using vision analysis only")
    
    try:
        # Initialize components
        vision_model_instance = VisionModel(model_type=vision_model)
        language_model = LanguageModel(model_name=llm) if llm else None
        whisper_transcriber = WhisperTranscriber() if transcribe_audio else None
        
        scene_analyzer = SceneAnalyzer(
            vision_model=vision_model_instance,
            language_model=language_model,
            whisper_transcriber=whisper_transcriber
        )
        
        # Analyze video
        results = scene_analyzer.analyze_video(
            video_path=input,
            output_dir=output_dir,
            scene_threshold=scene_threshold,
            save_frames=save_frames,
            keyframes_per_scene=keyframes_per_scene
        )
        
        # Save main results
        main_output = output_dir / "scene_analysis.json"
        with open(main_output, 'w') as f:
            json.dump(results, f, indent=2)
        
        console.print(f"✅ Analysis complete! Results saved to: {main_output}")
        
        # Show summary
        num_scenes = len(results.get("scenes", []))
        total_duration = results.get("metadata", {}).get("duration", 0)
        console.print(f"📊 Analyzed {num_scenes} scenes in {total_duration:.1f} seconds")
        
    except Exception as e:
        console.print(f"❌ Error during analysis: {e}")
        import traceback
        console.print(f"🐛 Debug info: {traceback.format_exc()}")
        raise typer.Exit(1)

@app.command()
def summarize(
    input: Path = typer.Argument(..., help="Input scene analysis JSON file"),
    output: Path = typer.Option("./output/timeline.md", help="Output timeline summary file"),
    llm: Optional[str] = typer.Option(None, help="Text LLM for summarization")
):
    """Generate timeline summary from scene analysis"""
    if not input.exists():
        console.print(f"❌ Input file not found: {input}")
        raise typer.Exit(1)
    
    # Create output directory
    output.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Load analysis results
        with open(input) as f:
            analysis_data = json.load(f)
        
        # Initialize language model
        if llm:
            language_model = LanguageModel(model_name=llm)
        else:
            try:
                language_model = LanguageModel()  # Auto-detect
            except RuntimeError as e:
                console.print(f"❌ No language model available: {e}")
                console.print("💡 Start Ollama or set API keys for timeline generation")
                raise typer.Exit(1)
        
        # Generate summary
        scenes = analysis_data.get("scenes", [])
        if not scenes:
            console.print("❌ No scenes found in analysis data")
            raise typer.Exit(1)
        
        console.print(f"📝 Generating timeline summary for {len(scenes)} scenes...")
        
        # Create summary prompt with actual vision analysis results
        scene_summaries = []
        for scene in scenes:
            scene_summary = f"Scene {scene['id']}: {scene['description']}"
            if 'keyframe_captions' in scene:
                scene_summary += f" (Visual: {', '.join(scene['keyframe_captions'][:2])})"
            if 'audio_transcript' in scene and scene['audio_transcript']:
                scene_summary += f" (Audio: {scene['audio_transcript'][:100]}...)"
            scene_summaries.append(scene_summary)
        
        prompt = f"""Create a coherent narrative timeline from these {len(scenes)} video scenes analyzed with vision models:

SCENES:
{chr(10).join(scene_summaries)}

TASK:
Create a markdown timeline that:
1. Describes the overall narrative arc
2. Highlights visual themes from the actual keyframe analysis
3. Notes important transitions between scenes
4. Provides a coherent story overview based on REAL visual content

Format as well-structured markdown with sections."""

        summary = language_model.generate(prompt)
        
        # Save summary
        with open(output, 'w') as f:
            f.write(summary)
        
        console.print(f"✅ Timeline summary saved to: {output}")
        
    except Exception as e:
        console.print(f"❌ Error generating summary: {e}")
        raise typer.Exit(1)

@app.command()
def models():
    """List available vision and language models"""
    show_banner()
    
    console.print("🔍 [bold]Available Vision Models:[/bold]")
    console.print("- blip2: BLIP-2 (Salesforce/blip2-opt-2.7b)")
    console.print("- lava: LLaVA (coming soon)")
    
    console.print("\n🔍 [bold]Available Text LLMs:[/bold]")
    try:
        best_model = detect_best_model()
        console.print(f"🎯 Best available: [green]{best_model}[/green]")
    except Exception as e:
        console.print(f"❌ No text models available: {e}")

if __name__ == "__main__":
    app()