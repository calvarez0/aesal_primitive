"""
Configuration settings for the music evolution system
"""

import json
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple

@dataclass
class GenerationConfig:
    """Configuration for music generation"""
    clip_duration: int = 30  # seconds
    sample_rate: int = 44100
    batch_size: int = 50
    max_generations: int = 1000
    
    # Model settings
    musicgen_model: str = "facebook/musicgen-small"
    stable_audio_model: str = "stabilityai/stable-audio-open-1.0"
    
    # Evolution parameters
    mutation_rate: float = 0.1
    crossover_rate: float = 0.3
    elite_ratio: float = 0.2
    
    # Diversity settings
    novelty_weight: float = 0.3
    taste_weight: float = 0.4
    quality_weight: float = 0.3

@dataclass
class AnalysisConfig:
    """Configuration for audio analysis"""
    clap_model: str = "laion/clap-htsat-unfused"
    essentia_profile: str = "music"
    
    # Feature extraction
    extract_tempo: bool = True
    extract_key: bool = True
    extract_spectral: bool = True
    extract_rhythm: bool = True
    
    # MAP-Elites grid
    grid_dimensions: Tuple[str, str] = ("energy", "brightness")
    grid_size: Tuple[int, int] = (10, 10)

@dataclass
class StorageConfig:
    """Configuration for data storage"""
    archive_db: str = "music_archive.db"
    vector_db: str = "embeddings.faiss"
    audio_dir: str = "generated_audio"
    backup_dir: str = "backups"
    
    # Cleanup settings
    max_archive_size: int = 10000
    cleanup_threshold: float = 0.8

@dataclass
class LLMConfig:
    """Configuration for LLM integration"""
    model_name: str = "llama3.2:latest"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.7
    max_tokens: int = 500

@dataclass
class SystemConfig:
    """Main system configuration"""
    # Sub-configurations
    generation: GenerationConfig = None
    analysis: AnalysisConfig = None
    storage: StorageConfig = None
    llm: LLMConfig = None
    
    # Global settings
    output_dir: Path = Path("output")
    log_level: str = "INFO"
    random_seed: Optional[int] = None
    
    # Scheduling
    nightly_hour: int = 2  # 2 AM
    review_hour: int = 9   # 9 AM
    
    def __post_init__(self):
        if self.generation is None:
            self.generation = GenerationConfig()
        if self.analysis is None:
            self.analysis = AnalysisConfig()
        if self.storage is None:
            self.storage = StorageConfig()
        if self.llm is None:
            self.llm = LLMConfig()
    
    def save_to_file(self, path: str):
        """Save configuration to JSON file"""
        config_dict = asdict(self)
        # Convert Path to string for JSON serialization
        config_dict['output_dir'] = str(self.output_dir)
        
        with open(path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def load_from_file(self, path: str):
        """Load configuration from JSON file"""
        with open(path, 'r') as f:
            config_dict = json.load(f)
        
        # Convert string back to Path
        if 'output_dir' in config_dict:
            config_dict['output_dir'] = Path(config_dict['output_dir'])
        
        # Update nested configs
        if 'generation' in config_dict:
            self.generation = GenerationConfig(**config_dict['generation'])
        if 'analysis' in config_dict:
            self.analysis = AnalysisConfig(**config_dict['analysis'])
        if 'storage' in config_dict:
            self.storage = StorageConfig(**config_dict['storage'])
        if 'llm' in config_dict:
            self.llm = LLMConfig(**config_dict['llm'])
        
        # Update other fields
        for key, value in config_dict.items():
            if key not in ['generation', 'analysis', 'storage', 'llm']:
                setattr(self, key, value)

# Default prompt templates for music generation
PROMPT_TEMPLATES = {
    "base_styles": [
        "dark atmospheric hip hop beat",
        "jazz fusion with electronic elements", 
        "ambient techno with organic textures",
        "lo-fi boom bap with vinyl crackle",
        "experimental breakbeat with glitch",
        "melodic house with emotional chord progressions",
        "downtempo trip hop with acoustic guitar",
        "dubstep with orchestral elements",
        "afrobeat with modern production",
        "synthwave with nostalgic melodies"
    ],
    
    "mutations": [
        "add more {element}",
        "make it more {adjective}",
        "incorporate {instrument}",
        "change the {aspect} to {value}",
        "blend with {genre} influences",
        "increase the {parameter}",
        "create a {mood} atmosphere"
    ],
    
    "elements": [
        "percussion", "bass", "melody", "harmony", "texture", 
        "rhythm", "dynamics", "reverb", "filtering", "distortion"
    ],
    
    "adjectives": [
        "aggressive", "gentle", "dreamy", "punchy", "warm", "cold",
        "bright", "dark", "spacious", "tight", "organic", "synthetic"
    ],
    
    "instruments": [
        "piano", "guitar", "strings", "brass", "woodwinds", "vocals",
        "synthesizer", "drums", "bass guitar", "violin", "flute", "saxophone"
    ],
    
    "moods": [
        "melancholic", "euphoric", "mysterious", "energetic", "peaceful",
        "intense", "playful", "serious", "nostalgic", "futuristic"
    ]
}