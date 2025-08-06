"""
Audio transcription using OpenAI Whisper for scene-level audio analysis
"""

import subprocess
import tempfile
from pathlib import Path
from typing import Optional
import logging

logger = logging.getLogger(__name__)


class WhisperTranscriber:
    """Handles audio transcription using OpenAI Whisper"""
    
    def __init__(self, model_size: str = "base", device: Optional[str] = None):
        self.model_size = model_size  # tiny, base, small, medium, large
        self.device = device or "cpu"
        self._check_whisper_installation()
    
    def _check_whisper_installation(self):
        """Check if Whisper is installed and available"""
        try:
            result = subprocess.run(['whisper', '--help'], capture_output=True)
            if result.returncode == 0:
                logger.info("✅ Whisper CLI available")
                return True
        except FileNotFoundError:
            pass
        
        # Try Python whisper import
        try:
            import whisper
            logger.info("✅ Whisper Python package available")
            self.use_python_api = True
            return True
        except ImportError:
            logger.warning("⚠️ Whisper not available - audio transcription disabled")
            logger.info("💡 Install with: pip install openai-whisper")
            self.use_python_api = False
            return False
    
    def transcribe_segment(self, video_path: Path, start_time: float, end_time: float) -> str:
        """
        Transcribe audio from a specific video segment
        
        Args:
            video_path: Path to video file
            start_time: Start time in seconds
            end_time: End time in seconds
            
        Returns:
            Transcribed text or empty string if failed
        """
        duration = end_time - start_time
        
        # Skip very short segments
        if duration < 1.0:
            return ""
        
        try:
            # Extract audio segment to temporary file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
                temp_audio_path = Path(temp_audio.name)
            
            # Use FFmpeg to extract audio segment
            extract_success = self._extract_audio_segment(
                video_path, start_time, end_time, temp_audio_path
            )
            
            if not extract_success:
                logger.warning(f"Failed to extract audio segment {start_time:.1f}-{end_time:.1f}")
                return ""
            
            # Transcribe the audio segment
            transcript = self._transcribe_audio_file(temp_audio_path)
            
            # Clean up temporary file
            try:
                temp_audio_path.unlink()
            except:
                pass
            
            return transcript.strip() if transcript else ""
            
        except Exception as e:
            logger.error(f"Audio transcription failed for segment {start_time:.1f}-{end_time:.1f}: {e}")
            return ""
    
    def _extract_audio_segment(self, video_path: Path, start_time: float, end_time: float, output_path: Path) -> bool:
        """Extract audio segment using FFmpeg"""
        try:
            duration = end_time - start_time
            
            cmd = [
                'ffmpeg',
                '-ss', str(start_time),
                '-i', str(video_path),
                '-t', str(duration),
                '-vn',  # No video
                '-acodec', 'pcm_s16le',  # PCM audio
                '-ar', '16000',  # 16kHz sample rate (good for Whisper)
                '-ac', '1',  # Mono
                '-y',  # Overwrite output
                str(output_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, timeout=60)
            
            return result.returncode == 0 and output_path.exists()
            
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError):
            return False
    
    def _transcribe_audio_file(self, audio_path: Path) -> str:
        """Transcribe audio file using Whisper"""
        if hasattr(self, 'use_python_api') and self.use_python_api:
            return self._transcribe_with_python_api(audio_path)
        else:
            return self._transcribe_with_cli(audio_path)
    
    def _transcribe_with_python_api(self, audio_path: Path) -> str:
        """Transcribe using Whisper Python API"""
        try:
            import whisper
            
            # Load model (cache it for efficiency)
            if not hasattr(self, '_whisper_model'):
                logger.info(f"Loading Whisper model: {self.model_size}")
                self._whisper_model = whisper.load_model(self.model_size, device=self.device)
            
            # Transcribe
            result = self._whisper_model.transcribe(str(audio_path))
            return result.get("text", "")
            
        except Exception as e:
            logger.error(f"Whisper Python API failed: {e}")
            return ""
    
    def _transcribe_with_cli(self, audio_path: Path) -> str:
        """Transcribe using Whisper CLI"""
        try:
            # Create temporary output directory
            with tempfile.TemporaryDirectory() as temp_dir:
                cmd = [
                    'whisper',
                    str(audio_path),
                    '--model', self.model_size,
                    '--output_dir', temp_dir,
                    '--output_format', 'txt',
                    '--language', 'en',  # Can be made configurable
                    '--no_speech_threshold', '0.6'  # Skip silence
                ]
                
                if self.device == "cuda":
                    cmd.extend(['--device', 'cuda'])
                
                result = subprocess.run(cmd, capture_output=True, timeout=120)
                
                if result.returncode == 0:
                    # Find the generated text file
                    txt_files = list(Path(temp_dir).glob('*.txt'))
                    if txt_files:
                        with open(txt_files[0], 'r', encoding='utf-8') as f:
                            return f.read().strip()
                
                return ""
                
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, FileNotFoundError) as e:
            logger.error(f"Whisper CLI failed: {e}")
            return ""
    
    def transcribe_full_video(self, video_path: Path, output_path: Optional[Path] = None) -> str:
        """
        Transcribe entire video audio (useful for debugging or full transcripts)
        
        Args:
            video_path: Path to video file
            output_path: Optional path to save transcript
            
        Returns:
            Full transcript text
        """
        try:
            # Extract full audio to temporary file
            with tempfile.NamedTemporaryFile(suffix='.wav', delete=False) as temp_audio:
                temp_audio_path = Path(temp_audio.name)
            
            # Extract full audio
            cmd = [
                'ffmpeg',
                '-i', str(video_path),
                '-vn',  # No video
                '-acodec', 'pcm_s16le',
                '-ar', '16000',
                '-ac', '1',
                '-y',
                str(temp_audio_path)
            ]
            
            result = subprocess.run(cmd, capture_output=True, timeout=300)
            
            if result.returncode != 0:
                logger.error("Failed to extract full audio")
                return ""
            
            # Transcribe full audio
            transcript = self._transcribe_audio_file(temp_audio_path)
            
            # Save to file if requested
            if output_path and transcript:
                with open(output_path, 'w', encoding='utf-8') as f:
                    f.write(transcript)
                logger.info(f"Full transcript saved to: {output_path}")
            
            # Clean up
            try:
                temp_audio_path.unlink()
            except:
                pass
            
            return transcript
            
        except Exception as e:
            logger.error(f"Full video transcription failed: {e}")
            return ""
    
    def get_model_info(self) -> dict:
        """Get information about the Whisper model"""
        return {
            "model_size": self.model_size,
            "device": self.device,
            "python_api": getattr(self, 'use_python_api', False),
            "available": self._check_whisper_installation()
        }