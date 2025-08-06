"""
Scene analysis orchestration using ACTUAL vision models and optional text LLMs
This combines real image analysis with text summarization (no hallucination!)
"""

import json
import subprocess
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import cv2
import numpy as np
import tempfile
import os

from vision_model import VisionModel
from language_model import LanguageModel


class VideoProcessor:
    """Handles video processing, scene detection, and keyframe extraction"""
    
    def __init__(self, scene_threshold: float = 0.4):
        self.scene_threshold = scene_threshold
    
    def get_video_metadata(self, video_path: Path) -> Dict[str, Any]:
        """Extract video metadata using OpenCV"""
        cap = cv2.VideoCapture(str(video_path))
        
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        
        cap.release()
        
        return {
            "duration": duration,
            "fps": fps,
            "width": width,
            "height": height,
            "total_frames": frame_count
        }
    
    def detect_scenes_ffmpeg(self, video_path: Path) -> List[Tuple[float, float]]:
        """Detect scene boundaries using FFmpeg's scene detection filter"""
        try:
            # Use FFmpeg to detect scenes
            cmd = [
                'ffmpeg',
                '-i', str(video_path),
                '-filter_complex', f'select=gt(scene\\,{self.scene_threshold}),showinfo',
                '-f', 'null',
                '-'
            ]
            
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            
            # Parse scene changes from stderr output
            scene_times = []
            for line in result.stderr.split('\n'):
                if 'pts_time:' in line:
                    # Extract timestamp from showinfo output
                    parts = line.split('pts_time:')
                    if len(parts) > 1:
                        time_str = parts[1].split()[0]
                        try:
                            timestamp = float(time_str)
                            scene_times.append(timestamp)
                        except ValueError:
                            continue
            
            # If no scenes detected, fall back to time-based splitting
            if not scene_times:
                return self._fallback_scene_detection(video_path)
            
            # Convert timestamps to scene ranges
            scenes = []
            scene_times = sorted(set([0.0] + scene_times))  # Always start with 0
            
            # Get video duration
            metadata = self.get_video_metadata(video_path)
            if scene_times[-1] < metadata["duration"] - 1.0:
                scene_times.append(metadata["duration"])
            
            for i in range(len(scene_times) - 1):
                start_time = scene_times[i]
                end_time = scene_times[i + 1]
                scenes.append((start_time, end_time))
            
            return scenes
            
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
            print("FFmpeg scene detection failed, using fallback method")
            return self._fallback_scene_detection(video_path)
    
    def _fallback_scene_detection(self, video_path: Path) -> List[Tuple[float, float]]:
        """Fallback: split video into 30-second scenes"""
        metadata = self.get_video_metadata(video_path)
        duration = metadata["duration"]
        
        scenes = []
        current_time = 0
        scene_length = 30  # 30 seconds per scene
        
        while current_time < duration:
            end_time = min(current_time + scene_length, duration)
            scenes.append((current_time, end_time))
            current_time = end_time
        
        return scenes
    
    def extract_keyframes(self, video_path: Path, start_time: float, end_time: float, output_dir: Path, scene_id: str, num_frames: int = 6) -> List[str]:
        """Extract configurable number of keyframes from a scene"""
        if not output_dir.exists():
            output_dir.mkdir(parents=True, exist_ok=True)
        
        duration = end_time - start_time
        
        # Calculate frame extraction percentages based on num_frames
        if duration < 0.5:  # Very short scene
            percentages = [0.5]
        elif num_frames <= 4:
            percentages = [0.2, 0.5, 0.7, 0.9][:num_frames]
        else:
            # Distribute frames evenly across the scene duration
            step = 1.0 / (num_frames + 1)
            percentages = [step * (i + 1) for i in range(num_frames)]
        
        keyframe_paths = []
        
        for i, percentage in enumerate(percentages):
            timestamp = start_time + (duration * percentage)
            
            # Generate output filename
            frame_filename = f"{scene_id}_{i+1:02d}.jpg"
            frame_path = output_dir / frame_filename
            
            try:
                # Use FFmpeg to extract frame at specific timestamp
                cmd = [
                    'ffmpeg',
                    '-ss', str(timestamp),
                    '-i', str(video_path),
                    '-frames:v', '1',
                    '-q:v', '2',  # High quality
                    '-y',  # Overwrite output
                    str(frame_path)
                ]
                
                result = subprocess.run(cmd, capture_output=True, timeout=30)
                
                if result.returncode == 0 and frame_path.exists():
                    keyframe_paths.append(str(frame_path))
                        
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                continue
        
        return keyframe_paths


class SceneAnalyzer:
    """
    Orchestrates video scene analysis using REAL vision models and optional text LLMs
    NO HALLUCINATION - only uses vision models for image content
    """
    
    def __init__(self, vision_model: VisionModel, language_model: Optional[LanguageModel] = None, whisper_transcriber=None):
        self.vision_model = vision_model
        self.language_model = language_model
        self.whisper_transcriber = whisper_transcriber
        self.video_processor = VideoProcessor()
    
    def analyze_video(self, video_path: Path, output_dir: Path, scene_threshold: float = 0.4, save_frames: bool = True, keyframes_per_scene: int = 6) -> Dict[str, Any]:
        """Analyze entire video using vision models for actual content analysis"""
        
        print(f"🔍 Analyzing video with vision model: {self.vision_model.model_type}")
        
        # Get video metadata
        metadata = self.video_processor.get_video_metadata(video_path)
        print(f"📊 Video: {metadata['duration']:.1f}s, {metadata['fps']:.1f}fps, {metadata['width']}x{metadata['height']}")
        
        # Detect scene boundaries
        self.video_processor.scene_threshold = scene_threshold
        scene_ranges = self.video_processor.detect_scenes_ffmpeg(video_path)
        print(f"🎬 Detected {len(scene_ranges)} scenes")
        
        # Create frame output directory
        if save_frames:
            frames_dir = output_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
        else:
            frames_dir = None
        
        # Analyze each scene
        analyzed_scenes = []
        for i, (start_time, end_time) in enumerate(scene_ranges, 1):
            scene_id = f"scene_{i:03d}"
            print(f"🧠 Analyzing scene {i}/{len(scene_ranges)}: {scene_id}")
            
            try:
                analysis = self.analyze_scene(
                    video_path=video_path,
                    scene_id=scene_id,
                    start_time=start_time,
                    end_time=end_time,
                    frames_dir=frames_dir,
                    keyframes_per_scene=keyframes_per_scene
                )
                analyzed_scenes.append(analysis)
                
                # Save individual scene files
                self._save_individual_scene(analysis, output_dir / "scenes")
                
            except Exception as e:
                print(f"❌ Error analyzing {scene_id}: {e}")
                # Create minimal fallback
                fallback_analysis = {
                    "id": scene_id,
                    "start_time": self._format_timestamp(start_time),
                    "end_time": self._format_timestamp(end_time),
                    "duration": round(end_time - start_time, 3),
                    "description": f"Analysis failed for {scene_id}: {str(e)}",
                    "keyframe_captions": [],
                    "visual_style": {"error": str(e)},
                    "narrative": {"error": str(e)}
                }
                analyzed_scenes.append(fallback_analysis)
        
        # Compile final results
        results = {
            "metadata": {
                "video_file": str(video_path),
                "analysis_timestamp": datetime.now().isoformat(),
                "models_used": {
                    "vision_model": {
                        "type": self.vision_model.model_type,
                        "info": self.vision_model.get_model_info()
                    },
                    "text_model": str(self.language_model) if self.language_model else "none",
                    "audio_model": "whisper" if self.whisper_transcriber else "none"
                },
                "keyframes_per_scene": keyframes_per_scene,
                "scene_threshold": scene_threshold,
                **metadata
            },
            "scenes": analyzed_scenes
        }
        
        return results
    
    def analyze_scene(self, video_path: Path, scene_id: str, start_time: float, end_time: float, frames_dir: Optional[Path], keyframes_per_scene: int = 6) -> Dict[str, Any]:
        """Analyze a single scene using ACTUAL vision model analysis"""
        
        duration = end_time - start_time
        
        # Extract keyframes if frames directory provided
        keyframe_paths = []
        if frames_dir:
            keyframe_paths = self.video_processor.extract_keyframes(
                video_path, start_time, end_time, frames_dir, scene_id, keyframes_per_scene
            )
        
        # ACTUAL VISION ANALYSIS (not hallucination!)
        if keyframe_paths:
            print(f"  🖼️  Analyzing {len(keyframe_paths)} keyframes with {self.vision_model.model_type}")
            vision_analysis = self.vision_model.analyze_keyframes(keyframe_paths, scene_id)
        else:
            print(f"  ⚠️  No keyframes extracted for {scene_id}")
            vision_analysis = {
                "captions": [],
                "dominant_colors": ["unknown"],
                "lighting": "unknown",
                "composition": "unknown"
            }
        
        # Audio transcription (if available)
        audio_transcript = ""
        if self.whisper_transcriber:
            try:
                audio_transcript = self.whisper_transcriber.transcribe_segment(
                    video_path, start_time, end_time
                )
            except Exception as e:
                print(f"  ⚠️  Audio transcription failed: {e}")
        
        # Create base analysis with REAL vision data
        scene_analysis = {
            "id": scene_id,
            "start_time": self._format_timestamp(start_time),
            "end_time": self._format_timestamp(end_time),
            "duration": round(duration, 3),
            "keyframe_captions": vision_analysis.get("captions", []),
            "keyframe_paths": keyframe_paths,
            "audio_transcript": audio_transcript,
            "visual_style": {
                "dominant_colors": vision_analysis.get("dominant_colors", ["unknown"]),
                "lighting": vision_analysis.get("lighting", "unknown"),
                "composition": vision_analysis.get("composition", "unknown"),
                "visual_summary": vision_analysis.get("visual_summary", "unknown")
            },
            "raw_vision_analysis": vision_analysis  # Include full vision model output
        }
        
        # Optional: Use text LLM to summarize/structure the vision analysis
        if self.language_model and vision_analysis.get("captions"):
            try:
                llm_summary = self._generate_llm_summary(scene_analysis, vision_analysis, audio_transcript)
                scene_analysis.update(llm_summary)
            except Exception as e:
                print(f"  ⚠️  LLM summarization failed: {e}")
                # Continue with just vision analysis
        
        # Create description from available data
        if not scene_analysis.get("description"):
            scene_analysis["description"] = self._create_description_from_vision(vision_analysis, audio_transcript)
        
        return scene_analysis
    
    def _generate_llm_summary(self, scene_analysis: Dict, vision_analysis: Dict, audio_transcript: str) -> Dict[str, Any]:
        """Use text LLM to summarize REAL vision analysis (no hallucination)"""
        
        captions = vision_analysis.get("captions", [])
        visual_summary = vision_analysis.get("visual_summary", "")
        
        # Build prompt using ONLY real vision data
        prompt = f"""You are summarizing a video scene analysis. Use ONLY the provided information - do not add fictional details.

REAL VISION ANALYSIS:
Keyframe Captions: {', '.join(captions) if captions else 'No captions available'}
Visual Summary: {visual_summary}
Dominant Colors: {', '.join(vision_analysis.get('dominant_colors', ['unknown']))}
Lighting: {vision_analysis.get('lighting', 'unknown')}

AUDIO TRANSCRIPT:
"{audio_transcript}" (if empty, no audio was detected)

TASK: Create a concise scene description and categorization based ONLY on the above real data.

Respond with JSON:
{{
  "description": "Concise description based on vision captions and audio",
  "scene_type": "dialogue/action/establishing/transition/other",
  "mood": "peaceful/tense/dramatic/comedic/neutral",
  "location": "indoor/outdoor/vehicle/unknown",
  "subjects": "people/objects/landscape/unknown"
}}

Use ONLY information from the vision analysis and audio transcript. Do not invent details."""
        
        try:
            response = self.language_model.generate(prompt, max_tokens=500)
            
            # Try to parse JSON response
            import json
            try:
                if '{' in response and '}' in response:
                    start = response.find('{')
                    end = response.rfind('}') + 1
                    json_str = response[start:end]
                    parsed = json.loads(json_str)
                    
                    return {
                        "description": parsed.get("description", "LLM summary unavailable"),
                        "narrative": {
                            "scene_type": parsed.get("scene_type", "unknown"),
                            "mood": parsed.get("mood", "neutral"),
                            "location": parsed.get("location", "unknown"),
                            "subjects": parsed.get("subjects", "unknown")
                        }
                    }
            except json.JSONDecodeError:
                pass
                
            # Fallback: use raw response as description
            return {"description": response[:200] + "..." if len(response) > 200 else response}
            
        except Exception as e:
            raise RuntimeError(f"LLM summarization failed: {e}")
    
    def _create_description_from_vision(self, vision_analysis: Dict, audio_transcript: str) -> str:
        """Create description from vision analysis when no LLM is available"""
        captions = vision_analysis.get("captions", [])
        
        if captions:
            # Use the first few captions as description
            desc_parts = captions[:2]  # First 2 keyframe descriptions
            description = ". ".join(desc_parts)
        else:
            description = "Scene analysis unavailable - no keyframes analyzed"
        
        if audio_transcript:
            description += f" (Audio: {audio_transcript[:100]}{'...' if len(audio_transcript) > 100 else ''})"
        
        return description
    
    def _save_individual_scene(self, analysis: Dict[str, Any], scenes_dir: Path):
        """Save individual scene files (JSON and Markdown)"""
        scenes_dir.mkdir(parents=True, exist_ok=True)
        
        scene_id = analysis["id"]
        
        # Save JSON
        json_path = scenes_dir / f"{scene_id}.json"
        with open(json_path, 'w') as f:
            json.dump(analysis, f, indent=2)
        
        # Save Markdown
        md_path = scenes_dir / f"{scene_id}.md"
        markdown_content = self._generate_scene_markdown(analysis)
        with open(md_path, 'w') as f:
            f.write(markdown_content)
    
    def _generate_scene_markdown(self, analysis: Dict[str, Any]) -> str:
        """Generate markdown summary for a scene"""
        scene_id = analysis["id"]
        start_time = analysis["start_time"]
        end_time = analysis["end_time"]
        duration = analysis["duration"]
        
        visual_style = analysis.get("visual_style", {})
        narrative = analysis.get("narrative", {})
        captions = analysis.get("keyframe_captions", [])
        
        markdown = f"""# {scene_id.replace('_', ' ').title()}: {start_time} → {end_time}

## 📷 Description:
{analysis.get("description", "No description available")}

## 🖼️ Keyframe Analysis (Real Vision Model Output):
"""
        
        if captions:
            for i, caption in enumerate(captions, 1):
                markdown += f"- **Frame {i}**: {caption}\n"
        else:
            markdown += "- No keyframe captions available\n"
        
        markdown += f"""
## 🎨 Visual Analysis:
- **Colors**: {', '.join(visual_style.get("dominant_colors", ["unknown"]))}
- **Lighting**: {visual_style.get("lighting", "unknown")}
- **Composition**: {visual_style.get("composition", "unknown")}
- **Summary**: {visual_style.get("visual_summary", "unknown")}

## 📊 Technical Details:
- **Duration**: {duration} seconds
- **Vision Model**: {analysis.get("vision_model", "unknown")}
"""
        
        if narrative:
            markdown += f"""
## 🎭 Scene Classification:
- **Type**: {narrative.get("scene_type", "unknown")}
- **Mood**: {narrative.get("mood", "unknown")}
- **Location**: {narrative.get("location", "unknown")}
- **Subjects**: {narrative.get("subjects", "unknown")}
"""
        
        # Audio transcript
        if analysis.get("audio_transcript"):
            markdown += f"""
## 🎙️ Audio Transcript:
"{analysis['audio_transcript']}"
"""
        
        return markdown
    
    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        """Convert seconds to HH:MM:SS.mmm format"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = seconds % 60
        return f"{hours:02d}:{minutes:02d}:{secs:06.3f}"