"""
Data models for clips and metadata
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, TYPE_CHECKING
from datetime import datetime
import uuid

# Avoid circular imports
if TYPE_CHECKING:
    from typing import ForwardRef
    TasteProfile = ForwardRef('TasteProfile')

@dataclass
class GenerationMetadata:
    """Metadata about how a clip was generated"""
    generation: int
    parent_prompts: List[str] = field(default_factory=list)
    creation_time: datetime = field(default_factory=datetime.now)
    generator_used: str = ""
    mutation_type: str = ""
    crossover_parents: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'generation': self.generation,
            'parent_prompts': self.parent_prompts,
            'creation_time': self.creation_time.isoformat(),
            'generator_used': self.generator_used,
            'mutation_type': self.mutation_type,
            'crossover_parents': self.crossover_parents
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GenerationMetadata':
        """Create from dictionary"""
        data_copy = data.copy()
        if 'creation_time' in data_copy:
            data_copy['creation_time'] = datetime.fromisoformat(data_copy['creation_time'])
        return cls(**data_copy)

@dataclass
class ClipData:
    """Complete data for a musical clip"""
    # Core data
    audio_data: np.ndarray
    prompt: str
    embedding: np.ndarray
    features: Dict[str, Any]
    metadata: GenerationMetadata
    
    # Optional fields
    clip_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    simple_id: str = ""  # Human-friendly ID like "clip_0001"
    scores: Dict[str, float] = field(default_factory=dict)
    fitness: float = 0.0
    rating: Optional[int] = None  # User rating 1-5
    tags: List[str] = field(default_factory=list)
    notes: str = ""
    
    # File paths (filled when saved)
    audio_path: Optional[str] = None
    embedding_path: Optional[str] = None
    
    def __post_init__(self):
        """Validate data after initialization"""
        if len(self.audio_data) == 0:
            raise ValueError("Audio data cannot be empty")
        if len(self.embedding) == 0:
            raise ValueError("Embedding cannot be empty")
        if not self.prompt.strip():
            raise ValueError("Prompt cannot be empty")
    
    @property
    def duration(self) -> float:
        """Get clip duration in seconds"""
        return self.features.get('duration', 0.0)
    
    @property
    def sample_rate(self) -> int:
        """Get sample rate"""
        return self.features.get('sample_rate', 44100)
    
    def to_dict(self, include_audio: bool = False, include_embedding: bool = False) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        data = {
            'clip_id': self.clip_id,
            'prompt': self.prompt,
            'features': self.features,
            'metadata': self.metadata.to_dict(),
            'scores': self.scores,
            'fitness': self.fitness,
            'rating': self.rating,
            'tags': self.tags,
            'notes': self.notes,
            'audio_path': self.audio_path,
            'embedding_path': self.embedding_path
        }
        
        if include_audio:
            data['audio_data'] = self.audio_data.tolist()
        
        if include_embedding:
            data['embedding'] = self.embedding.tolist()
        
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'ClipData':
        """Create from dictionary"""
        # Handle numpy arrays
        if 'audio_data' in data and isinstance(data['audio_data'], list):
            data['audio_data'] = np.array(data['audio_data'])
        
        if 'embedding' in data and isinstance(data['embedding'], list):
            data['embedding'] = np.array(data['embedding'])
        
        # Handle metadata
        if 'metadata' in data and isinstance(data['metadata'], dict):
            data['metadata'] = GenerationMetadata.from_dict(data['metadata'])
        
        return cls(**data)

@dataclass
class UserFeedback:
    """User feedback from morning review"""
    session_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Clip ratings
    ratings: Dict[str, int] = field(default_factory=dict)  # clip_id -> rating (1-5)
    preferred_clips: List[str] = field(default_factory=list)  # clip_ids
    disliked_clips: List[str] = field(default_factory=list)  # clip_ids
    
    # Text feedback
    text_feedback: str = ""
    style_preferences: List[str] = field(default_factory=list)
    mood_preferences: List[str] = field(default_factory=list)
    
    # Specific requests
    requests: List[str] = field(default_factory=list)
    avoid_keywords: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'session_id': self.session_id,
            'timestamp': self.timestamp.isoformat(),
            'ratings': self.ratings,
            'preferred_clips': self.preferred_clips,
            'disliked_clips': self.disliked_clips,
            'text_feedback': self.text_feedback,
            'style_preferences': self.style_preferences,
            'mood_preferences': self.mood_preferences,
            'requests': self.requests,
            'avoid_keywords': self.avoid_keywords
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'UserFeedback':
        """Create from dictionary"""
        data_copy = data.copy()
        if 'timestamp' in data_copy:
            data_copy['timestamp'] = datetime.fromisoformat(data_copy['timestamp'])
        return cls(**data_copy)

@dataclass
class TasteProfile:
    """User's musical taste profile"""
    profile_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    updated_at: datetime = field(default_factory=datetime.now)
    
    # Core taste vector
    taste_vector: np.ndarray = field(default_factory=lambda: np.array([]))
    
    # Preference data
    preferred_genres: List[str] = field(default_factory=list)
    preferred_moods: List[str] = field(default_factory=list)
    preferred_instruments: List[str] = field(default_factory=list)
    tempo_range: tuple = (60, 180)  # BPM range
    energy_preference: float = 0.5  # 0=low, 1=high
    
    # Learning data
    feedback_history: List[UserFeedback] = field(default_factory=list)
    adaptation_rate: float = 0.1
    
    def update_from_feedback(self, feedback: UserFeedback, clip_embeddings: Dict[str, np.ndarray]):
        """Update taste profile based on user feedback"""
        self.feedback_history.append(feedback)
        self.updated_at = datetime.now()
        
        # Update taste vector based on ratings
        if feedback.ratings and len(self.taste_vector) > 0:
            positive_embeddings = []
            negative_embeddings = []
            
            for clip_id, rating in feedback.ratings.items():
                if clip_id in clip_embeddings:
                    embedding = clip_embeddings[clip_id]
                    if rating >= 4:  # High rating
                        positive_embeddings.append(embedding)
                    elif rating <= 2:  # Low rating
                        negative_embeddings.append(embedding)
            
            # Move taste vector towards positive examples, away from negative
            if positive_embeddings:
                positive_centroid = np.mean(positive_embeddings, axis=0)
                self.taste_vector = (
                    (1 - self.adaptation_rate) * self.taste_vector +
                    self.adaptation_rate * positive_centroid
                )
            
            if negative_embeddings:
                negative_centroid = np.mean(negative_embeddings, axis=0)
                # Move away from negative examples
                direction = self.taste_vector - negative_centroid
                direction = direction / (np.linalg.norm(direction) + 1e-8)
                self.taste_vector = self.taste_vector + self.adaptation_rate * direction
            
            # Normalize
            self.taste_vector = self.taste_vector / (np.linalg.norm(self.taste_vector) + 1e-8)
        
        # Update preferences from text feedback
        self._update_preferences_from_text(feedback.text_feedback)
    
    def _update_preferences_from_text(self, text: str):
        """Update preferences based on text feedback"""
        text_lower = text.lower()
        
        # Extract genre preferences
        genres = ['hip hop', 'jazz', 'electronic', 'rock', 'classical', 'ambient', 'techno', 'house']
        for genre in genres:
            if genre in text_lower and genre not in self.preferred_genres:
                if any(word in text_lower for word in ['like', 'love', 'prefer', 'want more']):
                    self.preferred_genres.append(genre)
        
        # Extract mood preferences  
        moods = ['dark', 'bright', 'energetic', 'calm', 'aggressive', 'peaceful', 'mysterious']
        for mood in moods:
            if mood in text_lower and mood not in self.preferred_moods:
                if any(word in text_lower for word in ['like', 'love', 'prefer', 'want more']):
                    self.preferred_moods.append(mood)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'profile_id': self.profile_id,
            'created_at': self.created_at.isoformat(),
            'updated_at': self.updated_at.isoformat(),
            'taste_vector': self.taste_vector.tolist() if len(self.taste_vector) > 0 else [],
            'preferred_genres': self.preferred_genres,
            'preferred_moods': self.preferred_moods,
            'preferred_instruments': self.preferred_instruments,
            'tempo_range': self.tempo_range,
            'energy_preference': self.energy_preference,
            'feedback_history': [fb.to_dict() for fb in self.feedback_history],
            'adaptation_rate': self.adaptation_rate
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TasteProfile':
        """Create from dictionary"""
        data_copy = data.copy()
        
        # Handle timestamps
        if 'created_at' in data_copy:
            data_copy['created_at'] = datetime.fromisoformat(data_copy['created_at'])
        if 'updated_at' in data_copy:
            data_copy['updated_at'] = datetime.fromisoformat(data_copy['updated_at'])
        
        # Handle numpy array
        if 'taste_vector' in data_copy and data_copy['taste_vector']:
            data_copy['taste_vector'] = np.array(data_copy['taste_vector'])
        else:
            data_copy['taste_vector'] = np.array([])
        
        # Handle feedback history
        if 'feedback_history' in data_copy:
            data_copy['feedback_history'] = [
                UserFeedback.from_dict(fb) for fb in data_copy['feedback_history']
            ]
        
        return cls(**data_copy)

@dataclass 
class GenerationSummary:
    """Summary of an evolution generation"""
    generation: int
    timestamp: datetime = field(default_factory=datetime.now)
    
    # Statistics
    clips_generated: int = 0
    elites_selected: int = 0
    cells_filled: int = 0
    
    # Score statistics
    avg_fitness: float = 0.0
    max_fitness: float = 0.0
    avg_novelty: float = 0.0
    avg_quality: float = 0.0
    avg_taste_score: float = 0.0
    
    # Best clips
    best_clips: List[str] = field(default_factory=list)  # clip_ids
    most_novel_clips: List[str] = field(default_factory=list)
    
    # Prompts used
    prompts_used: List[str] = field(default_factory=list)
    
    # User feedback (if any)
    user_feedback: Optional[UserFeedback] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        data = {
            'generation': self.generation,
            'timestamp': self.timestamp.isoformat(),
            'clips_generated': self.clips_generated,
            'elites_selected': self.elites_selected,
            'cells_filled': self.cells_filled,
            'avg_fitness': self.avg_fitness,
            'max_fitness': self.max_fitness,
            'avg_novelty': self.avg_novelty,
            'avg_quality': self.avg_quality,
            'avg_taste_score': self.avg_taste_score,
            'best_clips': self.best_clips,
            'most_novel_clips': self.most_novel_clips,
            'prompts_used': self.prompts_used,
            'user_feedback': self.user_feedback.to_dict() if self.user_feedback else None
        }
        return data
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'GenerationSummary':
        """Create from dictionary"""
        data_copy = data.copy()
        
        # Handle timestamp
        if 'timestamp' in data_copy:
            data_copy['timestamp'] = datetime.fromisoformat(data_copy['timestamp'])
        
        # Handle user feedback
        if 'user_feedback' in data_copy and data_copy['user_feedback']:
            data_copy['user_feedback'] = UserFeedback.from_dict(data_copy['user_feedback'])
        
        return cls(**data_copy)

# Additional utility classes
@dataclass
class EvolutionConfig:
    """Configuration for evolution parameters"""
    population_size: int = 50
    elite_ratio: float = 0.2
    mutation_rate: float = 0.1
    crossover_rate: float = 0.3
    novelty_threshold: float = 0.5
    fitness_weights: Dict[str, float] = field(default_factory=lambda: {
        'taste': 0.4,
        'novelty': 0.3,
        'quality': 0.3
    })

@dataclass
class SystemState:
    """Current state of the evolution system"""
    current_generation: int = 0
    total_clips_generated: int = 0
    system_uptime: datetime = field(default_factory=datetime.now)
    last_review_time: Optional[datetime] = None
    taste_profile: Optional['TasteProfile'] = None  # Now properly forward referenced
    
    # Performance metrics
    average_generation_time: float = 0.0
    success_rate: float = 0.0
    user_satisfaction: float = 0.0
    
    def update_metrics(self, generation_time: float, clips_generated: int, clips_successful: int):
        """Update performance metrics"""
        self.current_generation += 1
        self.total_clips_generated += clips_generated
        
        # Update average generation time (exponential moving average)
        alpha = 0.1  # Smoothing factor
        self.average_generation_time = (
            alpha * generation_time + 
            (1 - alpha) * self.average_generation_time
        )
        
        # Update success rate
        if clips_generated > 0:
            current_success_rate = clips_successful / clips_generated
            self.success_rate = (
                alpha * current_success_rate + 
                (1 - alpha) * self.success_rate
            )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'current_generation': self.current_generation,
            'total_clips_generated': self.total_clips_generated,
            'system_uptime': self.system_uptime.isoformat(),
            'last_review_time': self.last_review_time.isoformat() if self.last_review_time else None,
            'taste_profile': self.taste_profile.to_dict() if self.taste_profile else None,
            'average_generation_time': self.average_generation_time,
            'success_rate': self.success_rate,
            'user_satisfaction': self.user_satisfaction
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'SystemState':
        """Create from dictionary"""
        data_copy = data.copy()
        
        # Handle timestamps
        if 'system_uptime' in data_copy:
            data_copy['system_uptime'] = datetime.fromisoformat(data_copy['system_uptime'])
        if 'last_review_time' in data_copy and data_copy['last_review_time']:
            data_copy['last_review_time'] = datetime.fromisoformat(data_copy['last_review_time'])
        
        # Handle taste profile
        if 'taste_profile' in data_copy and data_copy['taste_profile']:
            data_copy['taste_profile'] = TasteProfile.from_dict(data_copy['taste_profile'])
        
        return cls(**data_copy)

@dataclass
class ArchiveStats:
    """Statistics about the archive"""
    total_clips: int = 0
    unique_prompts: int = 0
    average_fitness: float = 0.0
    best_fitness: float = 0.0
    coverage_percentage: float = 0.0  # MAP-Elites grid coverage
    
    # Diversity metrics
    prompt_diversity: float = 0.0
    embedding_diversity: float = 0.0
    feature_diversity: float = 0.0
    
    # Quality metrics
    average_rating: float = 0.0
    clips_with_ratings: int = 0
    
    def update_from_clips(self, clips: List[ClipData]):
        """Update stats from clip list"""
        if not clips:
            return
        
        self.total_clips = len(clips)
        
        # Fitness stats
        fitnesses = [clip.fitness for clip in clips]
        self.average_fitness = float(np.mean(fitnesses))
        self.best_fitness = float(np.max(fitnesses))
        
        # Prompt diversity
        prompts = [clip.prompt for clip in clips]
        self.unique_prompts = len(set(prompts))
        self.prompt_diversity = self.unique_prompts / max(len(prompts), 1)
        
        # Rating stats
        rated_clips = [clip for clip in clips if clip.rating is not None]
        self.clips_with_ratings = len(rated_clips)
        if rated_clips:
            ratings = [clip.rating for clip in rated_clips]
            self.average_rating = float(np.mean(ratings))
        
        # Embedding diversity (if available)
        embeddings = [clip.embedding for clip in clips if len(clip.embedding) > 0]
        if len(embeddings) > 1:
            embeddings_array = np.array(embeddings)
            # Calculate pairwise distances
            from scipy.spatial.distance import pdist
            distances = pdist(embeddings_array, metric='cosine')
            self.embedding_diversity = float(np.mean(distances))
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for serialization"""
        return {
            'total_clips': self.total_clips,
            'unique_prompts': self.unique_prompts,
            'average_fitness': self.average_fitness,
            'best_fitness': self.best_fitness,
            'coverage_percentage': self.coverage_percentage,
            'prompt_diversity': self.prompt_diversity,
            'embedding_diversity': self.embedding_diversity,
            'feature_diversity': self.feature_diversity,
            'average_rating': self.average_rating,
            'clips_with_ratings': self.clips_with_ratings
        }

# Utility functions for data validation and conversion
def validate_clip_data(clip_data: Dict[str, Any]) -> bool:
    """Validate clip data dictionary"""
    required_fields = ['prompt', 'features', 'metadata']
    
    for field in required_fields:
        if field not in clip_data:
            return False
    
    # Validate prompt
    if not isinstance(clip_data['prompt'], str) or not clip_data['prompt'].strip():
        return False
    
    # Validate features
    if not isinstance(clip_data['features'], dict):
        return False
    
    # Validate metadata
    if not isinstance(clip_data['metadata'], dict):
        return False
    
    return True

def convert_legacy_clip_format(legacy_data: Dict[str, Any]) -> Dict[str, Any]:
    """Convert legacy clip format to current format"""
    converted = legacy_data.copy()
    
    # Handle old metadata format
    if 'metadata' in converted and isinstance(converted['metadata'], str):
        # If metadata is a string, try to parse as JSON
        try:
            import json
            converted['metadata'] = json.loads(converted['metadata'])
        except:
            # Create minimal metadata
            converted['metadata'] = {
                'generation': 0,
                'creation_time': datetime.now().isoformat()
            }
    
    # Ensure required fields exist
    if 'clip_id' not in converted:
        converted['clip_id'] = str(uuid.uuid4())
    
    if 'scores' not in converted:
        converted['scores'] = {}
    
    if 'features' not in converted:
        converted['features'] = {}
    
    return converted

def merge_user_feedback(feedback_list: List[UserFeedback]) -> UserFeedback:
    """Merge multiple feedback sessions into one"""
    if not feedback_list:
        return UserFeedback()
    
    if len(feedback_list) == 1:
        return feedback_list[0]
    
    merged = UserFeedback()
    
    # Merge ratings (later feedback overwrites earlier)
    for feedback in feedback_list:
        merged.ratings.update(feedback.ratings)
    
    # Combine preferred and disliked clips (remove duplicates)
    all_preferred = set()
    all_disliked = set()
    
    for feedback in feedback_list:
        all_preferred.update(feedback.preferred_clips)
        all_disliked.update(feedback.disliked_clips)
    
    merged.preferred_clips = list(all_preferred)
    merged.disliked_clips = list(all_disliked)
    
    # Combine text feedback
    text_parts = [fb.text_feedback for fb in feedback_list if fb.text_feedback.strip()]
    merged.text_feedback = " | ".join(text_parts)
    
    # Combine requests and avoid keywords
    all_requests = set()
    all_avoid = set()
    
    for feedback in feedback_list:
        all_requests.update(feedback.requests)
        all_avoid.update(feedback.avoid_keywords)
    
    merged.requests = list(all_requests)
    merged.avoid_keywords = list(all_avoid)
    
    # Use most recent timestamp
    merged.timestamp = max(fb.timestamp for fb in feedback_list)
    
    return merged

def calculate_clip_similarity(clip1: ClipData, clip2: ClipData) -> float:
    """Calculate similarity between two clips"""
    similarities = []
    
    # Embedding similarity (most important)
    if len(clip1.embedding) > 0 and len(clip2.embedding) > 0:
        embedding_sim = np.dot(clip1.embedding, clip2.embedding) / (
            np.linalg.norm(clip1.embedding) * np.linalg.norm(clip2.embedding) + 1e-8
        )
        similarities.append(embedding_sim * 0.6)  # 60% weight
    
    # Feature similarity
    common_features = set(clip1.features.keys()) & set(clip2.features.keys())
    if common_features:
        feature_sims = []
        for feature in common_features:
            val1, val2 = clip1.features[feature], clip2.features[feature]
            if isinstance(val1, (int, float)) and isinstance(val2, (int, float)):
                # Normalize by feature range (simple approach)
                diff = abs(val1 - val2)
                max_val = max(abs(val1), abs(val2), 1.0)
                feature_sim = 1.0 - (diff / max_val)
                feature_sims.append(feature_sim)
        
        if feature_sims:
            similarities.append(np.mean(feature_sims) * 0.3)  # 30% weight
    
    # Prompt similarity (simple word overlap)
    words1 = set(clip1.prompt.lower().split())
    words2 = set(clip2.prompt.lower().split())
    if words1 and words2:
        prompt_sim = len(words1 & words2) / len(words1 | words2)
        similarities.append(prompt_sim * 0.1)  # 10% weight
    
    return float(np.sum(similarities)) if similarities else 0.0

# Export all data model classes for easy importing
__all__ = [
    'GenerationMetadata',
    'ClipData', 
    'UserFeedback',
    'TasteProfile',
    'GenerationSummary',
    'EvolutionConfig',
    'SystemState',
    'ArchiveStats',
    'validate_clip_data',
    'convert_legacy_clip_format', 
    'merge_user_feedback',
    'calculate_clip_similarity'
]