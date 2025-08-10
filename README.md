# ASAL for Music - Evolutionary Music Generation System

An evolutionary music generation system inspired by the "Automating the Search for Artificial Life with Foundation Models" (ASAL) paper. This system generates, evaluates, and evolves 15-second musical clips using AI models, foundation model embeddings for evaluation, and MAP-Elites for maintaining a diverse archive.

## Features

- **Multi-model music generation**: Supports MusicGen, Stable Audio, and synthetic fallback
- **Foundation model evaluation**: Uses CLAP embeddings for human-aligned music evaluation
- **MAP-Elites evolution**: Maintains diverse archive across energy/brightness dimensions
- **Taste learning**: Adapts to user preferences through interactive feedback
- **Nightly evolution cycles**: Runs autonomous generation while you sleep
- **Morning reviews**: Interactive sessions to guide evolution direction

## Quick Start

### 1. Installation

```bash
# Clone or create project directory
mkdir asal-music && cd asal-music

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Create project structure
mkdir -p src/{core,config,generators,analysis,evolution,storage,llm,models}
mkdir -p output logs

# Set up Ollama (for LLM features)
# Download from https://ollama.ai/
ollama pull llama3.2:latest
```

### 2. Optional Dependencies

For best performance, install these optional components:

```bash
# FAISS for vector search (highly recommended)
pip install faiss-cpu  # or faiss-gpu if you have CUDA

# Essentia for advanced audio analysis
pip install essentia

# Transformers for CLAP embeddings and MusicGen
pip install transformers[torch] diffusers

# Ollama for LLM integration
pip install ollama
```

### 3. First Run - Taste Onboarding

```bash
python main.py --mode onboard
```

This will:
- Ask about your musical preferences
- Generate 5 seed clips based on your taste
- Let you rate them to build your taste profile
- Save your preferences for future generations

### 4. Generate Your First Batch

```bash
python main.py --mode nightly --batch-size 20
```

This will:
- Generate 20 new clips using your taste profile
- Analyze them with audio features and embeddings
- Place elite clips in the MAP-Elites archive
- Save results for morning review

### 5. Review and Provide Feedback

```bash
python main.py --mode review
```

This will:
- Show you the best clips from latest generation
- Ask for your feedback and preferences
- Update your taste profile based on feedback
- Plan prompts for the next generation

### 6. Continuous Evolution

```bash
python main.py --mode continuous
```

This will run continuous evolution cycles, periodically asking for your feedback.

## Configuration

Create a `config.json` file to customize settings:

```json
{
  "generation": {
    "clip_duration": 15,
    "batch_size": 50,
    "musicgen_model": "facebook/musicgen-small",
    "stable_audio_model": "stabilityai/stable-audio-open-1.0",
    "novelty_weight": 0.3,
    "taste_weight": 0.4,
    "quality_weight": 0.3
  },
  "analysis": {
    "clap_model": "laion/clap-htsat-unfused",
    "grid_dimensions": ["energy", "brightness"],
    "grid_size": [10, 10]
  },
  "llm": {
    "model_name": "llama3.2:latest",
    "base_url": "http://localhost:11434",
    "temperature": 0.7
  }
}
```

Then run with: `python main.py --config config.json`

## System Architecture

### Core Components

1. **Music Generator Pool** (`src/generators/music_generator.py`)
   - Manages multiple generation models (MusicGen, Stable Audio, Synthetic)
   - Handles model loading, generation, and fallbacks
   - Round-robin generation for load balancing

2. **Audio Analyzer** (`src/analysis/audio_analyzer.py`)
   - Extracts CLAP embeddings for semantic understanding
   - Computes audio features (tempo, energy, brightness, etc.)
   - Provides similarity calculations and quality metrics

3. **MAP-Elites Archive** (`src/evolution/map_elites.py`)
   - Maintains diverse archive across configurable dimensions
   - Selects elite clips for each grid cell
   - Tracks archive statistics and provides visualization data

4. **Archive Manager** (`src/storage/archive_manager.py`)
   - SQLite database for metadata and relationships
   - FAISS vector index for embedding search
   - Audio file management and cleanup

5. **Conversation Manager** (`src/llm/conversation_manager.py`)
   - User interaction for onboarding and feedback
   - LLM-powered prompt generation and evolution
   - Taste profile learning and adaptation

### Evolution Process

1. **Initialization**: User taste onboarding with preference collection and seed generation
2. **Generation**: Batch creation using evolved prompts from previous cycles
3. **Evaluation**: Multi-dimensional scoring (taste fit, novelty, quality)
4. **Selection**: MAP-Elites archive update with elite clip placement
5. **Feedback**: User review and preference updates
6. **Planning**: Next generation prompt creation based on feedback and archive analysis

### Data Models

- **ClipData**: Complete audio clip with metadata, features, and scores
- **TasteProfile**: User preferences and learned taste vector
- **UserFeedback**: Session feedback with ratings and text input
- **GenerationSummary**: Statistics and results from each evolution cycle

## Features Explained

### MAP-Elites Grid

The system uses a 2D grid to maintain diversity:

- **X-axis**: Energy (0=calm, 1=energetic)
- **Y-axis**: Brightness (0=dark/bass-heavy, 1=bright/treble-heavy)
- **Grid Size**: 10x10 = 100 cells for different musical niches
- **Elite Selection**: Only the best clip in each cell survives

### Scoring System

Each clip gets multiple scores:

- **Taste Score**: Cosine similarity to your taste vector (CLAP embeddings)
- **Novelty Score**: Distance to nearest neighbor in archive
- **Quality Score**: Audio analysis (tempo consistency, dynamic range, etc.)
- **Combined Score**: Weighted combination for final fitness

### Taste Learning

Your taste profile evolves through:

- Initial preference questionnaire
- Clip ratings during onboarding
- Feedback during morning reviews
- Implicit learning from interaction patterns

## Advanced Usage

### Custom Grid Dimensions

Modify `config.json` to use different MAP-Elites dimensions:

```json
{
  "analysis": {
    "grid_dimensions": ["tempo", "harmonic_complexity"],
    "grid_size": [8, 12]
  }
}
```

Available dimensions: energy, brightness, tempo, harmonic_complexity, rhythm_strength, spectral_complexity

### Batch Processing

Generate large batches for exploration:

```bash
python main.py --mode nightly --batch-size 100 --duration 30
```

### Export Archive

```python
from src.storage.archive_manager import ArchiveManager
from src.config.settings import SystemConfig

config = SystemConfig()
archive = ArchiveManager(config.storage)
await archive.initialize()

# Export all clips
archive_data = await archive.export_archive()
print(f"Archive contains {len(archive_data)} clips")
```

## Troubleshooting

### Common Issues

1. **CUDA out of memory**: Reduce batch size or use CPU-only models
2. **Ollama connection failed**: Check if Ollama is running (`ollama serve`)
3. **Audio playback issues**: Install additional audio codecs or use different formats
4. **FAISS not available**: Install with `pip install faiss-cpu`

### Performance Tips

- Use GPU for faster generation (requires CUDA)
- Install FAISS for efficient vector search
- Use smaller batch sizes if memory is limited
- Enable cleanup to manage disk space

### Logs and Debugging

Logs are saved to `logs/` directory with timestamps. Increase log level:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Extending the System

### Adding New Generators

Create a new generator class in `src/generators/`:

```python
class MyCustomGenerator(BaseMusicGenerator):
    async def initialize(self):
        # Load your model
        pass
    
    async def generate(self, prompt: str, duration: int = 15) -> Optional[np.ndarray]:
        # Generate audio from prompt
        pass
```

### Custom Analysis Features

Add new audio features in `src/analysis/audio_analyzer.py`:

```python
def _extract_custom_features(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
    features = {}
    # Your custom feature extraction
    return features
```

### New MAP-Elites Dimensions

Define new dimensions in the feature extraction and coordinate calculation methods.

## Research and Development

This system implements concepts from:

- **ASAL Paper**: Using foundation models for automated discovery
- **MAP-Elites**: Quality-diversity algorithm for diverse archives  
- **CLAP**: Contrastive Language-Audio Pre-training for semantic understanding
- **Quality-Diversity**: Balancing fitness and diversity in evolutionary systems

The system serves as a research platform for:

- Human-AI collaboration in creative domains
- Foundation model evaluation of generated content
- Interactive evolution and preference learning
- Automated creative discovery systems

## License

This project is for research and educational purposes. Please respect the licenses of all included models and dependencies.

## Contributing

Contributions welcome! Areas of interest:

- New music generation models
- Additional audio analysis features
- Alternative evolution strategies
- UI/visualization improvements
- Performance optimizations

## Citations

If you use this system in research, please cite the original ASAL paper:

```bibtex
@article{kumar2024automating,
  title={Automating the Search for Artificial Life with Foundation Models},
  author={Kumar, Akarsh and Lu, Chris and Kirsch, Louis and Tang, Yujin and Stanley, Kenneth O and Isola, Phillip and Ha, David},
  journal={arXiv preprint arXiv:2412.17799},
  year={2024}
}
```