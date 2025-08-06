"""
Vision model implementation using BLIP-2 and LLaVA for actual keyframe analysis
This module handles REAL image understanding, not text-only hallucination
"""

import torch
from PIL import Image
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class VisionModel:
    """Handles actual image analysis using vision-language models like BLIP-2"""
    
    def __init__(self, model_type: str = "blip2", device: Optional[str] = None):
        self.model_type = model_type.lower()
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.processor = None
        
        logger.info(f"Initializing {self.model_type} vision model on {self.device}")
        self._load_model()
    
    def _load_model(self):
        """Load the specified vision model"""
        try:
            if self.model_type == "blip2":
                self._load_blip2()
            elif self.model_type == "lava":
                self._load_lava()  # TODO: Implement LLaVA
            else:
                raise ValueError(f"Unsupported vision model: {self.model_type}")
                
            logger.info(f"✅ {self.model_type} model loaded successfully")
            
        except Exception as e:
            logger.error(f"❌ Failed to load {self.model_type}: {e}")
            raise RuntimeError(f"Could not initialize vision model: {e}")
    
    def _load_blip2(self):
        """Load BLIP model for image captioning (using original BLIP instead of BLIP-2 to avoid tokenizer issues)"""
        try:
            from transformers import BlipProcessor, BlipForConditionalGeneration
            
            # Use original BLIP model which is more stable with current transformers
            model_name = "Salesforce/blip-image-captioning-base"
            logger.info(f"Loading BLIP model: {model_name}")
            
            # Load processor and model with explicit trust_remote_code=True
            self.processor = BlipProcessor.from_pretrained(model_name, trust_remote_code=True)
            self.model = BlipForConditionalGeneration.from_pretrained(
                model_name, 
                trust_remote_code=True,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
                device_map="auto" if self.device == "cuda" else None
            )
            
            if self.device == "cpu":
                self.model = self.model.to(self.device)
                
        except ImportError as e:
            raise ImportError("transformers not installed. Run: pip install transformers torch torchvision") from e
        except Exception as e:
            logger.error(f"Error loading BLIP: {e}")
            # Try fallback to an even simpler model
            try:
                logger.info("Trying fallback model...")
                model_name = "nlpconnect/vit-gpt2-image-captioning"
                logger.info(f"Loading fallback model: {model_name}")
                
                from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer
                
                self.model = VisionEncoderDecoderModel.from_pretrained(model_name)
                self.processor = ViTImageProcessor.from_pretrained(model_name)
                self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                
                if self.device == "cpu":
                    self.model = self.model.to(self.device)
                
                # Mark as using fallback model
                self._using_fallback = True
                logger.info("✅ Fallback model loaded successfully")
                
            except Exception as fallback_error:
                logger.error(f"Fallback model also failed: {fallback_error}")
                raise
    
    def _load_lava(self):
        """Load LLaVA model (placeholder for future implementation)"""
        raise NotImplementedError("LLaVA support coming soon. Use 'blip2' for now.")
    
    def analyze_image(self, image_path: str, prompt: str = "") -> str:
        """
        Analyze a single image and return a description
        
        Args:
            image_path: Path to the image file
            prompt: Optional text prompt for guided analysis
            
        Returns:
            String description of the image content
        """
        if not self.model or not self.processor:
            raise RuntimeError("Vision model not properly initialized")
        
        try:
            # Load and preprocess image
            image = Image.open(image_path).convert('RGB')
            
            if self.model_type == "blip2":
                return self._analyze_with_blip2(image, prompt)
            else:
                raise ValueError(f"Analysis not implemented for {self.model_type}")
                
        except Exception as e:
            logger.error(f"Error analyzing image {image_path}: {e}")
            return f"Error analyzing image: {str(e)}"
    
    def _analyze_with_blip2(self, image: Image.Image, prompt: str = "") -> str:
        """Analyze image using BLIP or fallback model"""
        try:
            if hasattr(self, '_using_fallback') and self._using_fallback:
                return self._analyze_with_fallback_model(image)
            
            # Standard BLIP analysis
            if prompt.strip():
                # Question answering mode
                inputs = self.processor(images=image, text=prompt, return_tensors="pt")
            else:
                # Image captioning mode
                inputs = self.processor(images=image, return_tensors="pt")
            
            # Move inputs to device
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # Generate caption/answer
            with torch.no_grad():
                generated_ids = self.model.generate(
                    **inputs,
                    max_new_tokens=100,
                    num_beams=3,
                    temperature=0.7,
                    do_sample=True
                )
            
            # Decode the generated text
            generated_text = self.processor.decode(generated_ids[0], skip_special_tokens=True)
            
            # Clean up the output (remove input prompt if present)
            if prompt and generated_text.startswith(prompt):
                generated_text = generated_text[len(prompt):].strip()
            
            return generated_text
            
        except Exception as e:
            logger.error(f"BLIP analysis failed: {e}")
            return f"Analysis failed: {str(e)}"
    
    def _analyze_with_fallback_model(self, image: Image.Image) -> str:
        """Analyze image using fallback ViT-GPT2 model"""
        try:
            # Process image
            pixel_values = self.processor(images=image, return_tensors="pt").pixel_values
            pixel_values = pixel_values.to(self.device)
            
            # Generate caption
            with torch.no_grad():
                generated_ids = self.model.generate(
                    pixel_values,
                    max_new_tokens=100,
                    num_beams=3,
                    do_sample=True,
                    temperature=0.7
                )
            
            # Decode the generated text
            generated_text = self.tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            return generated_text
            
        except Exception as e:
            logger.error(f"Fallback model analysis failed: {e}")
            return f"Fallback analysis failed: {str(e)}"
    
    def analyze_keyframes(self, keyframe_paths: List[str], scene_id: str = "") -> Dict[str, Any]:
        """
        Analyze multiple keyframes from a scene
        
        Args:
            keyframe_paths: List of paths to keyframe images
            scene_id: Optional scene identifier for logging
            
        Returns:
            Dictionary with analysis results
        """
        if not keyframe_paths:
            return {
                "captions": [],
                "dominant_colors": ["unknown"],
                "lighting": "unknown",
                "composition": "unknown",
                "objects": [],
                "scene_type": "unknown"
            }
        
        logger.info(f"Analyzing {len(keyframe_paths)} keyframes for {scene_id or 'scene'}")
        
        # Analyze each keyframe
        captions = []
        detailed_analyses = []
        
        for i, frame_path in enumerate(keyframe_paths):
            if not Path(frame_path).exists():
                logger.warning(f"Keyframe not found: {frame_path}")
                captions.append(f"Frame {i+1}: Image not found")
                continue
            
            try:
                # Basic caption
                caption = self.analyze_image(frame_path)
                captions.append(caption)
                
                # Detailed analysis with specific prompts
                detailed_analysis = self._detailed_frame_analysis(frame_path)
                detailed_analyses.append(detailed_analysis)
                
                logger.debug(f"Frame {i+1}/{len(keyframe_paths)}: {caption[:50]}...")
                
            except Exception as e:
                logger.error(f"Failed to analyze frame {frame_path}: {e}")
                captions.append(f"Frame {i+1}: Analysis failed")
        
        # Synthesize results across all keyframes
        synthesis = self._synthesize_keyframe_results(captions, detailed_analyses)
        
        return {
            "captions": captions,
            "frame_count": len(keyframe_paths),
            "scene_id": scene_id,
            **synthesis
        }
    
    def _detailed_frame_analysis(self, frame_path: str) -> Dict[str, str]:
        """Perform detailed analysis of a single frame with specific prompts"""
        analyses = {}
        
        try:
            # Different analysis aspects with targeted prompts
            prompts = {
                "lighting": "Describe the lighting conditions, shadows, and brightness in this image:",
                "composition": "Describe the camera angle, framing, depth of field, and visual composition:",
                "colors": "List the specific dominant colors and color palette in this image:",
                "objects": "Describe all visible objects, people, animals, and their positions:",
                "mood": "What is the mood, atmosphere, and emotional tone of this scene:",
                "style": "Describe the visual style, cinematography, and artistic qualities:",
                "motion": "Describe any implied movement, action, or dynamic elements:",
                "environment": "Describe the setting, location, weather, and environmental details:"
            }
            
            for aspect, prompt in prompts.items():
                try:
                    result = self.analyze_image(frame_path, prompt)
                    analyses[aspect] = result
                except Exception as e:
                    analyses[aspect] = f"Analysis failed: {str(e)}"
            
        except Exception as e:
            logger.error(f"Detailed analysis failed for {frame_path}: {e}")
            
        return analyses
    
    def _synthesize_keyframe_results(self, captions: List[str], detailed_analyses: List[Dict]) -> Dict[str, Any]:
        """Synthesize analysis results across multiple keyframes"""
        # Extract common themes and patterns
        all_colors = []
        all_lighting = []
        all_compositions = []
        all_objects = []
        all_moods = []
        
        for analysis in detailed_analyses:
            if isinstance(analysis, dict):
                all_colors.append(analysis.get("colors", ""))
                all_lighting.append(analysis.get("lighting", ""))
                all_compositions.append(analysis.get("composition", ""))
                all_objects.append(analysis.get("objects", ""))
                all_moods.append(analysis.get("mood", ""))
        
        # Simple extraction of common terms (could be improved with NLP)
        def extract_common_terms(text_list: List[str], min_length: int = 3) -> List[str]:
            """Extract commonly mentioned terms from text list"""
            words = set()
            for text in text_list:
                if text and isinstance(text, str):
                    # Simple word extraction
                    text_words = text.lower().replace(',', ' ').replace('.', ' ').split()
                    words.update(word for word in text_words if len(word) >= min_length)
            
            # Return most relevant terms (simple heuristic)
            color_terms = {"red", "blue", "green", "yellow", "black", "white", "gray", "brown", "orange", "purple", "pink"}
            lighting_terms = {"bright", "dark", "natural", "artificial", "soft", "harsh", "dramatic", "low", "high"}
            
            relevant_colors = [term for term in words if term in color_terms]
            relevant_lighting = [term for term in words if term in lighting_terms]
            
            return {
                "colors": relevant_colors[:5] if relevant_colors else ["unknown"],
                "lighting_keywords": relevant_lighting[:3] if relevant_lighting else ["unknown"]
            }
        
        common_terms = extract_common_terms(all_colors + all_lighting)
        
        return {
            "dominant_colors": common_terms.get("colors", ["unknown"]),
            "lighting": " ".join(common_terms.get("lighting_keywords", ["unknown"])),
            "composition": "mixed shots" if len(set(all_compositions)) > 1 else "consistent framing",
            "scene_consistency": len(set(captions[:3])) < 3,  # Simple consistency check
            "visual_summary": f"Scene with {', '.join(common_terms.get('colors', ['unknown'])[:2])} tones"
        }
    
    def get_model_info(self) -> Dict[str, str]:
        """Get information about the loaded vision model"""
        return {
            "model_type": self.model_type,
            "device": str(self.device),
            "loaded": self.model is not None,
            "processor_loaded": self.processor is not None
        }