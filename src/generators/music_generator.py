"""
Complete Music Generator Pool - Manages multiple music generation models
"""

import asyncio
import logging
import numpy as np
import torch
from typing import Optional, List, Dict, Any
from pathlib import Path
import tempfile
import librosa

try:
    from transformers import AutoProcessor, MusicgenForConditionalGeneration
    from diffusers import StableAudioPipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("Transformers/Diffusers not available. Music generation will be limited.")

from ..config.settings import GenerationConfig

class BaseMusicGenerator:
    """Base class for music generators"""
    
    def __init__(self, config: GenerationConfig):
        self.config = config
        self.logger = logging.getLogger(self.__class__.__name__)
        self.model = None
        self.processor = None
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
    
    async def initialize(self):
        """Initialize the generator"""
        raise NotImplementedError
    
    async def generate(self, prompt: str, duration: int = 15) -> Optional[np.ndarray]:
        """Generate audio from prompt"""
        raise NotImplementedError
    
    async def cleanup(self):
        """Cleanup resources"""
        if hasattr(self, 'model') and self.model is not None:
            del self.model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

class MusicGenGenerator(BaseMusicGenerator):
    """MusicGen-based generator"""
    
    async def initialize(self):
        """Initialize MusicGen model"""
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("Transformers not available for MusicGen")
        
        self.logger.info(f"Loading MusicGen model: {self.config.musicgen_model}")
        
        try:
            self.processor = AutoProcessor.from_pretrained(self.config.musicgen_model)
            self.model = MusicgenForConditionalGeneration.from_pretrained(
                self.config.musicgen_model,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            self.model.to(self.device)
            self.logger.info("MusicGen model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load MusicGen model: {e}")
            raise
    
    async def generate(self, prompt: str, duration: int = 15) -> Optional[np.ndarray]:
        """Generate audio using MusicGen"""
        try:
            # Wrap heavy computation in thread
            return await asyncio.to_thread(self._generate_sync, prompt, duration)
            
        except Exception as e:
            self.logger.error(f"MusicGen generation failed: {e}")
            return None
    
    def _generate_sync(self, prompt: str, duration: int) -> Optional[np.ndarray]:
        """Synchronous generation logic"""
        # Process prompt
        inputs = self.processor(
            text=[prompt],
            padding=True,
            return_tensors="pt"
        ).to(self.device)
        
        # Calculate number of tokens for desired duration
        # MusicGen generates at ~50Hz, so tokens = duration * 50
        max_new_tokens = duration * 50
        
        # Generate
        with torch.no_grad():
            audio_values = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                guidance_scale=3.0
            )
        
        # Convert to numpy
        audio_np = audio_values[0, 0].cpu().numpy()
        
        # Ensure correct duration
        target_samples = duration * self.config.sample_rate
        if len(audio_np) > target_samples:
            audio_np = audio_np[:target_samples]
        elif len(audio_np) < target_samples:
            # Pad with silence
            padding = target_samples - len(audio_np)
            audio_np = np.pad(audio_np, (0, padding), mode='constant')
        
        return audio_np

class StableAudioGenerator(BaseMusicGenerator):
    """Stable Audio generator"""
    
    async def initialize(self):
        """Initialize Stable Audio model"""
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("Diffusers not available for Stable Audio")
        
        self.logger.info(f"Loading Stable Audio model: {self.config.stable_audio_model}")
        
        try:
            self.model = StableAudioPipeline.from_pretrained(
                self.config.stable_audio_model,
                torch_dtype=torch.float16 if self.device == "cuda" else torch.float32
            )
            self.model.to(self.device)
            self.logger.info("Stable Audio model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load Stable Audio model: {e}")
            raise
    
    async def generate(self, prompt: str, duration: int = 15) -> Optional[np.ndarray]:
        """Generate audio using Stable Audio"""
        try:
            # Wrap heavy computation in thread
            return await asyncio.to_thread(self._generate_sync, prompt, duration)
            
        except Exception as e:
            self.logger.error(f"Stable Audio generation failed: {e}")
            return None
    
    def _generate_sync(self, prompt: str, duration: int) -> Optional[np.ndarray]:
        """Synchronous generation logic"""
        # Generate audio
        audio = self.model(
            prompt,
            negative_prompt="low quality, distorted, noise",
            num_inference_steps=20,
            audio_end_in_s=duration,  # Fixed parameter name
            num_waveforms_per_prompt=1
        ).audios[0]
        
        # Convert to numpy and resample if needed
        audio_np = audio.cpu().numpy()
        
        # Resample to target sample rate if needed
        if audio_np.shape[0] != duration * self.config.sample_rate:
            audio_np = librosa.resample(
                audio_np, 
                orig_sr=22050,  # Stable Audio default
                target_sr=self.config.sample_rate,
                res_type='kaiser_best'
            )
        
        return audio_np

class SyntheticGenerator(BaseMusicGenerator):
    """Fallback synthetic generator for testing"""
    
    async def initialize(self):
        """Initialize synthetic generator"""
        self.logger.info("Initializing synthetic generator (fallback)")
    
    async def generate(self, prompt: str, duration: int = 30) -> Optional[np.ndarray]:
        """Generate synthetic audio based on prompt"""
        try:
            # Create a simple synthetic beat pattern
            sample_rate = self.config.sample_rate
            samples = duration * sample_rate
            t = np.linspace(0, duration, samples)
            
            # Base frequency from prompt analysis
            base_freq = self._extract_frequency_from_prompt(prompt)
            
            # Create basic rhythm pattern
            audio = np.zeros(samples)
            
            # Add kick drum pattern (sine wave with exponential decay)
            kick_times = np.arange(0, duration, 0.5)  # Every half second
            for kick_time in kick_times:
                start_idx = int(kick_time * sample_rate)
                kick_duration = int(0.1 * sample_rate)  # 100ms kick
                end_idx = min(start_idx + kick_duration, samples)
                
                if start_idx < samples:
                    kick_t = np.linspace(0, 0.1, end_idx - start_idx)
                    kick = np.sin(2 * np.pi * base_freq * kick_t) * np.exp(-kick_t * 20)
                    audio[start_idx:end_idx] += kick * 0.5
            
            # Add hi-hat pattern
            hihat_times = np.arange(0.25, duration, 0.25)  # Offbeat
            for hihat_time in hihat_times:
                start_idx = int(hihat_time * sample_rate)
                hihat_duration = int(0.05 * sample_rate)  # 50ms hihat
                end_idx = min(start_idx + hihat_duration, samples)
                
                if start_idx < samples:
                    noise = np.random.normal(0, 0.1, end_idx - start_idx)
                    hihat_env = np.exp(-np.linspace(0, 5, end_idx - start_idx))
                    audio[start_idx:end_idx] += noise * hihat_env * 0.2
            
            # Add bass line
            bass_freq = base_freq / 2
            bass = np.sin(2 * np.pi * bass_freq * t) * 0.3
            
            # Apply very gentle envelope to bass (minimal decay)
            envelope = np.ones_like(t)
            # Only apply minimal fade at the very end to avoid clicks
            fade_length = int(0.1 * sample_rate)  # 100ms fade at end
            if len(envelope) > fade_length:
                envelope[-fade_length:] *= np.linspace(1.0, 0.0, fade_length)
            
            audio += bass * envelope
            
            # Normalize
            if np.max(np.abs(audio)) > 0:
                audio = audio / np.max(np.abs(audio)) * 0.8
            
            return audio
            
        except Exception as e:
            self.logger.error(f"Synthetic generation failed: {e}")
            return None
    
    def _extract_frequency_from_prompt(self, prompt: str) -> float:
        """Extract base frequency from prompt text"""
        prompt_lower = prompt.lower()
        
        # Simple keyword-based frequency mapping
        if any(word in prompt_lower for word in ['deep', 'bass', 'low']):
            return 60.0  # Lower frequency
        elif any(word in prompt_lower for word in ['high', 'bright', 'sharp']):
            return 120.0  # Higher frequency
        elif any(word in prompt_lower for word in ['hip hop', 'rap', 'boom bap']):
            return 80.0  # Hip-hop typical
        elif any(word in prompt_lower for word in ['house', 'techno', 'electronic']):
            return 100.0  # Electronic typical
        else:
            return 80.0  # Default

class MusicGeneratorPool:
    """Pool of music generators with load balancing"""
    
    def __init__(self, config: GenerationConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.generators: List[BaseMusicGenerator] = []
        self.current_generator_idx = 0
        self.generator_stats = {}  # Track success rates
    
    async def initialize(self, synthetic_only: bool = False):
        """Initialize all available generators"""
        self.logger.info("Initializing music generator pool...")
        
        if synthetic_only:
            self.logger.info("Synthetic-only mode enabled")
            # Only use synthetic generator
            synthetic = SyntheticGenerator(self.config)
            await synthetic.initialize()
            self.generators.append(synthetic)
            self.generator_stats['Synthetic'] = {'attempts': 0, 'successes': 0}
            self.logger.info("Synthetic generator added to pool (synthetic-only mode)")
        else:
            # Try to initialize MusicGen
            try:
                musicgen = MusicGenGenerator(self.config)
                await musicgen.initialize()
                self.generators.append(musicgen)
                self.generator_stats['MusicGen'] = {'attempts': 0, 'successes': 0}
                self.logger.info("MusicGen generator added to pool")
            except Exception as e:
                self.logger.warning(f"MusicGen initialization failed: {e}")
            
            # Try to initialize Stable Audio
            try:
                stable_audio = StableAudioGenerator(self.config)
                await stable_audio.initialize()
                self.generators.append(stable_audio)
                self.generator_stats['StableAudio'] = {'attempts': 0, 'successes': 0}
                self.logger.info("Stable Audio generator added to pool")
            except Exception as e:
                self.logger.warning(f"Stable Audio initialization failed: {e}")
            
            # Always add synthetic generator as fallback
            synthetic = SyntheticGenerator(self.config)
            await synthetic.initialize()
            self.generators.append(synthetic)
            self.generator_stats['Synthetic'] = {'attempts': 0, 'successes': 0}
            self.logger.info("Synthetic generator added to pool")
        
        if not self.generators:
            raise RuntimeError("No generators available")
        
        self.logger.info(f"Generator pool initialized with {len(self.generators)} generators")
    
    async def generate_clip(self, prompt: str, duration: int = 15) -> Optional[np.ndarray]:
        """Generate a clip using round-robin generator selection with fallback"""
        if not self.generators:
            self.logger.error("No generators available")
            return None
        
        # Try each generator in round-robin fashion
        for attempt in range(len(self.generators)):
            generator = self.generators[self.current_generator_idx]
            generator_name = generator.__class__.__name__
            
            self.current_generator_idx = (self.current_generator_idx + 1) % len(self.generators)
            
            self.logger.debug(f"Attempting generation with {generator_name}")
            
            try:
                # Update stats
                if generator_name in self.generator_stats:
                    self.generator_stats[generator_name]['attempts'] += 1
                
                result = await generator.generate(prompt, duration)
                
                if result is not None and len(result) > 0:
                    # Update success stats
                    if generator_name in self.generator_stats:
                        self.generator_stats[generator_name]['successes'] += 1
                    
                    self.logger.debug(f"Successfully generated with {generator_name}")
                    return result
                    
            except Exception as e:
                self.logger.warning(f"Generation failed with {generator_name}: {e}")
        
        # Last resort: try synthetic generator directly
        self.logger.warning("All generators failed, attempting synthetic fallback")
        try:
            for gen in self.generators:
                if isinstance(gen, SyntheticGenerator):
                    result = await gen.generate(prompt, duration)
                    if result is not None and len(result) > 0:
                        return result
            
            # If no synthetic generator found, create one
            synthetic = SyntheticGenerator(self.config)
            await synthetic.initialize()
            return await synthetic.generate(prompt, duration)
            
        except Exception as e:
            self.logger.error(f"Even synthetic fallback failed: {e}")
        
        self.logger.error("All generators failed including fallback")
        return None
    
    async def generate_batch(self, prompts: List[str], duration: int = 15) -> List[Optional[np.ndarray]]:
        """Generate multiple clips in parallel"""
        tasks = [self.generate_clip(prompt, duration) for prompt in prompts]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Convert exceptions to None
        final_results = []
        for result in results:
            if isinstance(result, Exception):
                self.logger.warning(f"Batch generation exception: {result}")
                final_results.append(None)
            else:
                final_results.append(result)
        
        return final_results
    
    def get_generator_stats(self) -> Dict[str, Dict[str, float]]:
        """Get generator performance statistics"""
        stats = {}
        for name, data in self.generator_stats.items():
            attempts = data['attempts']
            successes = data['successes']
            success_rate = (successes / attempts * 100) if attempts > 0 else 0
            
            stats[name] = {
                'attempts': attempts,
                'successes': successes,
                'success_rate': success_rate
            }
        
        return stats
    
    async def cleanup(self):
        """Cleanup all generators"""
        for generator in self.generators:
            await generator.cleanup()
        self.generators.clear()
        
        # Log final stats
        stats = self.get_generator_stats()
        self.logger.info("Generator performance stats:")
        for name, data in stats.items():
            self.logger.info(f"  {name}: {data['successes']}/{data['attempts']} ({data['success_rate']:.1f}%)")