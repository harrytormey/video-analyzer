"""
Language Model abstraction supporting Ollama, OpenAI, and Anthropic
"""

import os
import json
import requests
from typing import Optional, Dict, Any, List
from dataclasses import dataclass

@dataclass
class ModelInfo:
    provider: str
    model_name: str
    full_name: str

class LanguageModel:
    """Unified interface for different LLM providers"""
    
    def __init__(self, model_name: Optional[str] = None):
        if model_name:
            self.model_info = self._parse_model_name(model_name)
        else:
            self.model_info = self._detect_best_model()
        
        self._setup_client()
    
    def _parse_model_name(self, model_name: str) -> ModelInfo:
        """Parse model name like 'ollama:mistral' or 'openai:gpt-4'"""
        if ":" in model_name:
            provider, model = model_name.split(":", 1)
            return ModelInfo(provider=provider, model_name=model, full_name=model_name)
        else:
            # Assume it's just a model name, detect provider
            if model_name.startswith("gpt-"):
                return ModelInfo(provider="openai", model_name=model_name, full_name=f"openai:{model_name}")
            elif model_name.startswith("claude-"):
                return ModelInfo(provider="anthropic", model_name=model_name, full_name=f"anthropic:{model_name}")
            else:
                return ModelInfo(provider="ollama", model_name=model_name, full_name=f"ollama:{model_name}")
    
    def _detect_best_model(self) -> ModelInfo:
        """Detect the best available model in priority order"""
        # Check Ollama models
        try:
            response = requests.get("http://localhost:11434/api/tags", timeout=2)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [model["name"] for model in models]
                
                # Priority order for Ollama models
                for preferred in ["gpt-oss:120b", "mistral", "phi3"]:
                    if preferred in model_names:
                        return ModelInfo(provider="ollama", model_name=preferred, full_name=f"ollama:{preferred}")
        except requests.exceptions.RequestException:
            pass
        
        # Check OpenAI
        if os.getenv("OPENAI_API_KEY"):
            return ModelInfo(provider="openai", model_name="gpt-4", full_name="openai:gpt-4")
        
        # Check Anthropic
        if os.getenv("ANTHROPIC_API_KEY"):
            return ModelInfo(provider="anthropic", model_name="claude-3-opus-20240229", full_name="anthropic:claude-3-opus")
        
        raise RuntimeError("No available language model found. Please start Ollama or set API keys.")
    
    def _setup_client(self):
        """Initialize the appropriate client based on provider"""
        if self.model_info.provider == "openai":
            try:
                import openai
                openai.api_key = os.getenv("OPENAI_API_KEY")
                if not openai.api_key:
                    raise ValueError("OPENAI_API_KEY environment variable not set")
                self._openai_client = openai
            except ImportError:
                raise ImportError("openai package not installed. Run: pip install openai")
        
        elif self.model_info.provider == "anthropic":
            try:
                import anthropic
                api_key = os.getenv("ANTHROPIC_API_KEY")
                if not api_key:
                    raise ValueError("ANTHROPIC_API_KEY environment variable not set")
                self._anthropic_client = anthropic.Anthropic(api_key=api_key)
            except ImportError:
                raise ImportError("anthropic package not installed. Run: pip install anthropic")
    
    def generate(self, prompt: str, max_tokens: int = 4000) -> str:
        """Generate text using the configured model"""
        if self.model_info.provider == "ollama":
            return self._generate_ollama(prompt, max_tokens)
        elif self.model_info.provider == "openai":
            return self._generate_openai(prompt, max_tokens)
        elif self.model_info.provider == "anthropic":
            return self._generate_anthropic(prompt, max_tokens)
        else:
            raise ValueError(f"Unsupported provider: {self.model_info.provider}")
    
    def _generate_ollama(self, prompt: str, max_tokens: int) -> str:
        """Generate using Ollama API"""
        data = {
            "model": self.model_info.model_name,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_predict": max_tokens,
                "temperature": 0.1
            }
        }
        
        try:
            response = requests.post("http://localhost:11434/api/generate", json=data, timeout=120)
            response.raise_for_status()
            result = response.json()
            return result.get("response", "")
        except requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama request failed: {e}")
    
    def _generate_openai(self, prompt: str, max_tokens: int) -> str:
        """Generate using OpenAI API"""
        try:
            response = self._openai_client.ChatCompletion.create(
                model=self.model_info.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=0.1
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"OpenAI request failed: {e}")
    
    def _generate_anthropic(self, prompt: str, max_tokens: int) -> str:
        """Generate using Anthropic API"""
        try:
            response = self._anthropic_client.messages.create(
                model=self.model_info.model_name,
                max_tokens=max_tokens,
                temperature=0.1,
                messages=[{"role": "user", "content": prompt}]
            )
            return response.content[0].text
        except Exception as e:
            raise RuntimeError(f"Anthropic request failed: {e}")
    
    def __str__(self):
        return self.model_info.full_name

def detect_best_model() -> str:
    """Utility function to detect best available model"""
    try:
        model = LanguageModel()
        return model.model_info.full_name
    except Exception as e:
        raise RuntimeError(f"Could not detect available models: {e}")

def list_available_models() -> List[Dict[str, Any]]:
    """List all available models from all providers"""
    models = []
    
    # Check Ollama
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        if response.status_code == 200:
            ollama_models = response.json().get("models", [])
            for model in ollama_models:
                models.append({
                    "provider": "ollama",
                    "name": model["name"],
                    "full_name": f"ollama:{model['name']}",
                    "available": True
                })
    except requests.exceptions.RequestException:
        pass
    
    # Check OpenAI
    if os.getenv("OPENAI_API_KEY"):
        openai_models = ["gpt-4", "gpt-4-turbo", "gpt-3.5-turbo"]
        for model in openai_models:
            models.append({
                "provider": "openai",
                "name": model,
                "full_name": f"openai:{model}",
                "available": True
            })
    
    # Check Anthropic
    if os.getenv("ANTHROPIC_API_KEY"):
        anthropic_models = ["claude-3-opus-20240229", "claude-3-sonnet-20240229", "claude-3-haiku-20240307"]
        for model in anthropic_models:
            models.append({
                "provider": "anthropic", 
                "name": model,
                "full_name": f"anthropic:{model}",
                "available": True
            })
    
    return models