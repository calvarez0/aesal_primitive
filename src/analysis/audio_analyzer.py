"""
Complete Audio Analysis System - Extracts features and embeddings from audio
"""

import asyncio
import logging
import numpy as np
import librosa
from typing import Dict, Any, Optional, List
import torch

try:
    import essentia
    import essentia.standard as es
    ESSENTIA_AVAILABLE = True
except ImportError:
    ESSENTIA_AVAILABLE = False
    logging.warning("Essentia not available. Some audio features will be limited.")

try:
    from transformers import ClapModel, ClapProcessor
    CLAP_AVAILABLE = True
except ImportError:
    CLAP_AVAILABLE = False
    logging.warning("CLAP model not available. Audio embeddings will be limited.")

from ..config.settings import AnalysisConfig

class AudioAnalyzer:
    """Comprehensive audio analysis system"""
    
    def __init__(self, config: AnalysisConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        # CLAP model for embeddings
        self.clap_model = None
        self.clap_processor = None
        
        # Essentia algorithms
        self.essentia_algorithms = {}
        
        # Feature extraction cache
        self._feature_cache = {}
        
    async def initialize(self):
        """Initialize analysis models and algorithms"""
        self.logger.info("Initializing audio analyzer...")
        
        # Initialize CLAP for embeddings
        await self._initialize_clap()
        
        # Initialize Essentia algorithms
        self._initialize_essentia()
        
        self.logger.info("Audio analyzer initialization complete")
    
    async def _initialize_clap(self):
        """Initialize CLAP model for audio-text embeddings"""
        if not CLAP_AVAILABLE:
            self.logger.warning("CLAP not available, using fallback embeddings")
            return
        
        try:
            self.logger.info(f"Loading CLAP model: {self.config.clap_model}")
            self.clap_processor = ClapProcessor.from_pretrained(self.config.clap_model)
            self.clap_model = ClapModel.from_pretrained(self.config.clap_model)
            self.clap_model.to(self.device)
            self.clap_model.eval()
            self.logger.info("CLAP model loaded successfully")
        except Exception as e:
            self.logger.error(f"Failed to load CLAP model: {e}")
            self.clap_model = None
    
    def _initialize_essentia(self):
        """Initialize Essentia audio analysis algorithms"""
        if not ESSENTIA_AVAILABLE:
            self.logger.warning("Essentia not available, using fallback feature extraction")
            return
        
        try:
            # Rhythm analysis
            self.essentia_algorithms['rhythm_extractor'] = es.RhythmExtractor2013()
            self.essentia_algorithms['beat_tracker'] = es.BeatTrackerMultiFeature()
            
            # Spectral analysis
            self.essentia_algorithms['spectral_centroid'] = es.SpectralCentroidTime()
            # Use SpectralRolloff instead of SpectralRolloffTime
            try:
                self.essentia_algorithms['spectral_rolloff'] = es.SpectralRolloff()
            except AttributeError:
                self.logger.warning("SpectralRolloff not available in this Essentia version")
            self.essentia_algorithms['mfcc'] = es.MFCC()
            
            # Tonal analysis
            self.essentia_algorithms['key_extractor'] = es.KeyExtractor()
            # Use Chromagram instead of ChromaAnalysis
            try:
                self.essentia_algorithms['chroma'] = es.Chromagram()
            except AttributeError:
                try:
                    self.essentia_algorithms['chroma'] = es.HPCP()
                except AttributeError:
                    self.logger.warning("No chroma analysis available in this Essentia version")
            
            # Loudness and dynamics
            self.essentia_algorithms['loudness'] = es.Loudness()
            self.essentia_algorithms['dynamic_complexity'] = es.DynamicComplexity()
            
            # Time analysis
            self.essentia_algorithms['onset_detection'] = es.OnsetDetection()
            
            self.logger.info("Essentia algorithms initialized")
        except Exception as e:
            self.logger.error(f"Failed to initialize Essentia: {e}")
    
    async def extract_embedding(self, audio: np.ndarray, sample_rate: int = 44100) -> np.ndarray:
        """Extract CLAP embedding from audio"""
        if self.clap_model is None:
            # Fallback: use simple spectral features as embedding
            return await asyncio.to_thread(self._extract_fallback_embedding, audio, sample_rate)
        
        try:
            # Wrap heavy computation in thread
            return await asyncio.to_thread(self._extract_clap_embedding_sync, audio, sample_rate)
            
        except Exception as e:
            self.logger.error(f"CLAP embedding extraction failed: {e}")
            return await asyncio.to_thread(self._extract_fallback_embedding, audio, sample_rate)
    
    def _extract_clap_embedding_sync(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Synchronous CLAP embedding extraction"""
        # Ensure audio is the right format for CLAP
        if len(audio.shape) > 1:
            audio = audio.mean(axis=0)  # Convert to mono
        
        # Resample to CLAP's expected sample rate (48kHz)
        if sample_rate != 48000:
            audio = librosa.resample(audio, orig_sr=sample_rate, target_sr=48000)
        
        # Process audio
        inputs = self.clap_processor(
            audios=audio,
            sampling_rate=48000,
            return_tensors="pt"
        ).to(self.device)
        
        # Extract embedding
        with torch.no_grad():
            audio_embeds = self.clap_model.get_audio_features(**inputs)
            embedding = audio_embeds.cpu().numpy()[0]
        
        # L2 normalize the embedding (fix issue #6)
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        
        return embedding
    
    def _extract_fallback_embedding(self, audio: np.ndarray, sample_rate: int) -> np.ndarray:
        """Fallback embedding extraction using librosa"""
        try:
            # Extract various features to create a pseudo-embedding
            features = []
            
            # Spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)[0]
            features.extend([np.mean(spectral_centroid), np.std(spectral_centroid)])
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate)[0]
            features.extend([np.mean(spectral_rolloff), np.std(spectral_rolloff)])
            
            # MFCC features
            mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
            features.extend(np.mean(mfccs, axis=1))
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
            features.extend(np.mean(chroma, axis=1))
            
            # Tempo and rhythm
            tempo, _ = librosa.beat.beat_track(y=audio, sr=sample_rate)
            features.append(tempo)
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            features.extend([np.mean(zcr), np.std(zcr)])
            
            # Spectral contrast
            contrast = librosa.feature.spectral_contrast(y=audio, sr=sample_rate)
            features.extend(np.mean(contrast, axis=1))
            
            # Tonnetz
            tonnetz = librosa.feature.tonnetz(y=audio, sr=sample_rate)
            features.extend(np.mean(tonnetz, axis=1))
            
            # Convert to numpy array and normalize
            embedding = np.array(features, dtype=np.float32)
            
            # Pad or truncate to standard size (64 dimensions)
            if len(embedding) < 64:
                embedding = np.pad(embedding, (0, 64 - len(embedding)), mode='constant')
            else:
                embedding = embedding[:64]
            
            # Normalize
            embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"Fallback embedding extraction failed: {e}")
            # Return random normalized vector as last resort
            embedding = np.random.randn(64).astype(np.float32)
            return embedding / (np.linalg.norm(embedding) + 1e-8)
    
    async def extract_features(self, audio: np.ndarray, sample_rate: int = 44100) -> Dict[str, Any]:
        """Extract comprehensive audio features"""
        # Wrap heavy computation in thread
        return await asyncio.to_thread(self._extract_features_sync, audio, sample_rate)
    
    def _extract_features_sync(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Synchronous feature extraction"""
        features = {}
        
        # Basic audio properties
        features['duration'] = len(audio) / sample_rate
        features['sample_rate'] = sample_rate
        features['rms_energy'] = float(np.sqrt(np.mean(audio**2)))
        features['peak_amplitude'] = float(np.max(np.abs(audio)))
        
        # Librosa-based features
        features.update(self._extract_librosa_features(audio, sample_rate))
        
        # Essentia-based features (if available)
        if ESSENTIA_AVAILABLE:
            features.update(self._extract_essentia_features(audio, sample_rate))
        
        # Calculate derived features
        features.update(self._calculate_derived_features(features, audio, sample_rate))
        
        return features
    
    def _extract_librosa_features(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Extract features using librosa"""
        features = {}
        
        try:
            # Tempo and beat tracking
            tempo, beats = librosa.beat.beat_track(y=audio, sr=sample_rate)
            features['tempo'] = float(tempo)
            features['beat_count'] = len(beats)
            
            # Spectral features
            spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate)[0]
            features['spectral_centroid'] = float(np.mean(spectral_centroid))
            features['spectral_centroid_std'] = float(np.std(spectral_centroid))
            
            spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate)[0]
            features['spectral_rolloff'] = float(np.mean(spectral_rolloff))
            
            spectral_bandwidth = librosa.feature.spectral_bandwidth(y=audio, sr=sample_rate)[0]
            features['spectral_bandwidth'] = float(np.mean(spectral_bandwidth))
            
            # Zero crossing rate
            zcr = librosa.feature.zero_crossing_rate(audio)[0]
            features['zero_crossing_rate'] = float(np.mean(zcr))
            
            # MFCC features
            mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13)
            for i in range(13):
                features[f'mfcc_{i}'] = float(np.mean(mfccs[i]))
            
            # Chroma features
            chroma = librosa.feature.chroma_stft(y=audio, sr=sample_rate)
            features['chroma_energy'] = float(np.sum(chroma))
            for i in range(12):
                features[f'chroma_{i}'] = float(np.mean(chroma[i]))
            
            # Tonnetz (harmonic network)
            tonnetz = librosa.feature.tonnetz(y=audio, sr=sample_rate)
            features['tonnetz_mean'] = float(np.mean(tonnetz))
            for i in range(6):
                features[f'tonnetz_{i}'] = float(np.mean(tonnetz[i]))
            
            # Spectral contrast
            contrast = librosa.feature.spectral_contrast(y=audio, sr=sample_rate)
            features['spectral_contrast'] = float(np.mean(contrast))
            
            # Onset detection
            onset_frames = librosa.onset.onset_detect(y=audio, sr=sample_rate)
            features['onset_count'] = len(onset_frames)
            features['onset_density'] = float(len(onset_frames) / (len(audio) / sample_rate))
            
        except Exception as e:
            self.logger.warning(f"Librosa feature extraction failed: {e}")
        
        return features
    
    def _extract_essentia_features(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Extract features using Essentia"""
        features = {}
        
        try:
            # Convert to float32 for Essentia
            audio_essentia = audio.astype(np.float32)
            
            # Rhythm analysis
            if 'rhythm_extractor' in self.essentia_algorithms:
                try:
                    rhythm_result = self.essentia_algorithms['rhythm_extractor'](audio_essentia)
                    if len(rhythm_result) >= 5:
                        bpm, beats, beats_confidence, _, beats_intervals = rhythm_result
                        features['essentia_bpm'] = float(bpm) if isinstance(bpm, (int, float)) else 120.0
                        features['beat_confidence'] = float(beats_confidence) if isinstance(beats_confidence, (int, float)) else 0.0
                        if isinstance(beats_intervals, (list, np.ndarray)) and len(beats_intervals) > 1:
                            features['rhythm_regularity'] = float(np.std(np.diff(beats_intervals)))
                        else:
                            features['rhythm_regularity'] = 0.0
                    else:
                        # Fallback values if rhythm_result doesn't have expected format
                        features['essentia_bpm'] = 120.0
                        features['beat_confidence'] = 0.0
                        features['rhythm_regularity'] = 0.0
                except (ValueError, TypeError) as e:
                    self.logger.warning(f"Rhythm extraction failed: {e}")
                    features['essentia_bpm'] = 120.0
                    features['beat_confidence'] = 0.0
                    features['rhythm_regularity'] = 0.0
            
            # Key detection
            if 'key_extractor' in self.essentia_algorithms:
                try:
                    key_result = self.essentia_algorithms['key_extractor'](audio_essentia)
                    if len(key_result) >= 3:
                        key, scale, strength = key_result
                        features['key'] = str(key) if key else 'C'
                        features['scale'] = str(scale) if scale else 'major'
                        features['key_strength'] = float(strength) if isinstance(strength, (int, float)) else 0.0
                except (ValueError, TypeError) as e:
                    self.logger.warning(f"Key extraction failed: {e}")
                    features['key'] = 'C'
                    features['scale'] = 'major'
                    features['key_strength'] = 0.0
            
            # Loudness
            if 'loudness' in self.essentia_algorithms:
                try:
                    loudness = self.essentia_algorithms['loudness'](audio_essentia)
                    features['loudness'] = float(loudness) if isinstance(loudness, (int, float)) else 0.0
                except (ValueError, TypeError) as e:
                    self.logger.warning(f"Loudness extraction failed: {e}")
                    features['loudness'] = 0.0
            
            # Dynamic complexity
            if 'dynamic_complexity' in self.essentia_algorithms:
                try:
                    dynamic_complexity = self.essentia_algorithms['dynamic_complexity'](audio_essentia)
                    features['dynamic_complexity'] = float(dynamic_complexity) if isinstance(dynamic_complexity, (int, float)) else 0.0
                except (ValueError, TypeError) as e:
                    self.logger.warning(f"Dynamic complexity extraction failed: {e}")
                    features['dynamic_complexity'] = 0.0
            
        except Exception as e:
            self.logger.warning(f"Essentia feature extraction failed: {e}")
        
        return features
    
    def _calculate_derived_features(self, features: Dict[str, Any], audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Calculate derived and composite features"""
        derived = {}
        
        try:
            # Dynamic range
            if 'peak_amplitude' in features and 'rms_energy' in features:
                peak_db = 20 * np.log10(features['peak_amplitude'] + 1e-8)
                rms_db = 20 * np.log10(features['rms_energy'] + 1e-8)
                derived['dynamic_range'] = float(peak_db - rms_db)
            
            # Brightness (high frequency energy ratio)
            stft = librosa.stft(audio)
            magnitude = np.abs(stft)
            total_energy = np.sum(magnitude)
            
            # Define "bright" as energy above 2kHz
            bright_cutoff_bin = int(2000 * stft.shape[0] / (sample_rate / 2))
            bright_energy = np.sum(magnitude[bright_cutoff_bin:])
            
            derived['brightness'] = float(bright_energy / (total_energy + 1e-8))
            
            # Energy (overall loudness measure)
            derived['energy'] = float(np.log10(np.mean(audio**2) + 1e-8))
            
            # Rhythmic consistency
            if 'beat_count' in features and 'duration' in features:
                expected_beats = features['duration'] * (features.get('tempo', 120) / 60)
                beat_accuracy = features['beat_count'] / (expected_beats + 1e-8)
                derived['rhythm_consistency'] = float(min(beat_accuracy, 2.0 - beat_accuracy))
            
            # Spectral centroid normalized (brightness indicator)
            if 'spectral_centroid' in features:
                # Normalize by Nyquist frequency
                nyquist = sample_rate / 2
                derived['normalized_spectral_centroid'] = float(features['spectral_centroid'] / nyquist)
            
            # Harmonic-percussive separation
            y_harmonic, y_percussive = librosa.effects.hpss(audio)
            harmonic_energy = np.sum(y_harmonic**2)
            percussive_energy = np.sum(y_percussive**2)
            total_hp_energy = harmonic_energy + percussive_energy
            
            if total_hp_energy > 0:
                derived['harmonic_ratio'] = float(harmonic_energy / total_hp_energy)
                derived['percussive_ratio'] = float(percussive_energy / total_hp_energy)
            
            # Spectral flatness (measure of how noise-like vs tonal)
            spectral_flatness = librosa.feature.spectral_flatness(y=audio)[0]
            derived['spectral_flatness'] = float(np.mean(spectral_flatness))
            
            # Swing factor (rhythm analysis)
            if 'tempo' in features and features['tempo'] > 0:
                # Simple swing detection based on beat intervals
                tempo = features['tempo']
                beat_duration = 60.0 / tempo
                
                # Analyze micro-timing variations
                onset_times = librosa.onset.onset_detect(y=audio, sr=sample_rate, units='time')
                if len(onset_times) > 2:
                    intervals = np.diff(onset_times)
                    expected_interval = beat_duration / 2  # Eighth note intervals
                    timing_variations = np.abs(intervals - expected_interval)
                    derived['swing_factor'] = float(np.mean(timing_variations))
                else:
                    derived['swing_factor'] = 0.0
            
            # Complexity measure (combination of spectral and temporal complexity)
            complexity_factors = []
            if 'spectral_bandwidth' in features:
                complexity_factors.append(features['spectral_bandwidth'] / (sample_rate / 2))
            if 'zero_crossing_rate' in features:
                complexity_factors.append(features['zero_crossing_rate'])
            if 'onset_density' in features:
                complexity_factors.append(min(features['onset_density'] / 10.0, 1.0))  # Normalize
            
            if complexity_factors:
                derived['complexity'] = float(np.mean(complexity_factors))
            
            # Timbral features
            if all(f'mfcc_{i}' in features for i in range(13)):
                # Timbral centroid (weighted average of MFCC coefficients)
                mfcc_weights = np.array([features[f'mfcc_{i}'] for i in range(13)])
                derived['timbral_centroid'] = float(np.average(range(13), weights=np.abs(mfcc_weights)))
            
            # Spectral entropy (measure of spectral randomness)
            stft_db = librosa.amplitude_to_db(np.abs(stft))
            spectral_entropy = []
            for frame in stft_db.T:
                # Convert to probability distribution
                probs = np.exp(frame - np.max(frame))
                probs = probs / np.sum(probs)
                # Calculate entropy
                entropy = -np.sum(probs * np.log(probs + 1e-8))
                spectral_entropy.append(entropy)
            
            derived['spectral_entropy'] = float(np.mean(spectral_entropy))
            
        except Exception as e:
            self.logger.warning(f"Derived feature calculation failed: {e}")
        
        return derived
    
    async def extract_text_embedding(self, text: str) -> np.ndarray:
        """Extract CLAP text embedding for comparison with audio"""
        if self.clap_model is None:
            # Fallback: create simple text embedding
            return self._extract_fallback_text_embedding(text)
        
        try:
            inputs = self.clap_processor(
                text=[text],
                return_tensors="pt"
            ).to(self.device)
            
            with torch.no_grad():
                text_embeds = self.clap_model.get_text_features(**inputs)
                embedding = text_embeds.cpu().numpy()[0]
            
            return embedding
            
        except Exception as e:
            self.logger.error(f"CLAP text embedding extraction failed: {e}")
            return self._extract_fallback_text_embedding(text)
    
    def _extract_fallback_text_embedding(self, text: str) -> np.ndarray:
        """Fallback text embedding using simple word features"""
        # Enhanced keyword-based text encoding
        keywords = {
            # Instruments
            'bass': [1, 0, 0, 0, 0, 0.8, 0.2, 0.1],
            'drums': [0, 1, 0, 0, 0, 0.2, 0.8, 0.9],
            'piano': [0, 0, 1, 0, 0, 0.6, 0.4, 0.3],
            'guitar': [0, 0, 0, 1, 0, 0.5, 0.5, 0.4],
            'synth': [0, 0, 0, 0, 1, 0.3, 0.7, 0.6],
            
            # Moods
            'dark': [0.2, 0.8, 0.1, 0.3, 0.6, 0.9, 0.1, 0.2],
            'bright': [0.8, 0.2, 0.9, 0.7, 0.4, 0.1, 0.9, 0.8],
            'energetic': [0.9, 0.8, 0.7, 0.6, 0.8, 0.3, 0.9, 0.9],
            'calm': [0.1, 0.2, 0.3, 0.4, 0.2, 0.8, 0.2, 0.1],
            'aggressive': [0.9, 0.9, 0.2, 0.8, 0.7, 0.2, 0.8, 0.9],
            
            # Genres
            'electronic': [0.3, 0.7, 0.5, 0.4, 0.8, 0.4, 0.7, 0.6],
            'acoustic': [0.7, 0.3, 0.8, 0.9, 0.2, 0.6, 0.3, 0.4],
            'hip hop': [0.4, 0.9, 0.3, 0.2, 0.6, 0.7, 0.5, 0.7],
            'jazz': [0.5, 0.4, 0.9, 0.8, 0.3, 0.6, 0.6, 0.4],
            'techno': [0.2, 0.8, 0.3, 0.2, 0.9, 0.3, 0.8, 0.8],
            
            # Tempo descriptors
            'fast': [0.8, 0.9, 0.6, 0.5, 0.7, 0.2, 0.8, 0.9],
            'slow': [0.2, 0.1, 0.4, 0.5, 0.3, 0.8, 0.2, 0.1],
            'medium': [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
        }
        
        text_lower = text.lower()
        embedding = np.zeros(64)
        match_count = 0
        
        # Simple keyword matching with weighted contributions
        for keyword, features in keywords.items():
            if keyword in text_lower:
                # Weight by keyword importance (longer keywords get higher weight)
                weight = len(keyword) / 10.0
                embedding[:len(features)] += np.array(features) * weight
                match_count += 1
        
        # Add some randomness based on text content but keep it deterministic
        text_hash = hash(text) % 1000
        np.random.seed(text_hash)
        
        # Add structured noise based on text characteristics
        text_features = []
        text_features.append(len(text) / 100.0)  # Text length
        text_features.append(len(text.split()) / 20.0)  # Word count
        text_features.append(text.count(' ') / len(text) if len(text) > 0 else 0)  # Density
        
        # Extend with computed features
        for i, feature in enumerate(text_features):
            if i < 64:
                embedding[i] += feature * 0.5
        
        # Fill remaining dimensions with controlled randomness
        noise = np.random.randn(64) * 0.1
        embedding += noise
        
        # If no keywords matched, use a more generic embedding based on text structure
        if match_count == 0:
            # Create embedding based on text characteristics
            for i, char in enumerate(text.lower()[:64]):
                embedding[i] += (ord(char) - ord('a')) / 26.0 if 'a' <= char <= 'z' else 0.1
        
        # Normalize
        embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
        return embedding.astype(np.float32)
    
    def calculate_similarity(self, embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Calculate cosine similarity between embeddings"""
        try:
            dot_product = np.dot(embedding1, embedding2)
            norm1 = np.linalg.norm(embedding1)
            norm2 = np.linalg.norm(embedding2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            similarity = dot_product / (norm1 * norm2)
            return float(np.clip(similarity, -1.0, 1.0))
            
        except Exception as e:
            self.logger.error(f"Similarity calculation failed: {e}")
            return 0.0
    
    def calculate_novelty(self, embedding: np.ndarray, archive_embeddings: List[np.ndarray]) -> float:
        """Calculate novelty score based on distance to archive"""
        if not archive_embeddings:
            return 1.0  # Maximum novelty if no archive
        
        try:
            similarities = [self.calculate_similarity(embedding, arch_emb) for arch_emb in archive_embeddings]
            max_similarity = max(similarities)
            novelty = 1.0 - max_similarity
            return float(np.clip(novelty, 0.0, 1.0))
            
        except Exception as e:
            self.logger.error(f"Novelty calculation failed: {e}")
            return 1.0
    
    def get_feature_importance_weights(self) -> Dict[str, float]:
        """Get weights for different features in evaluation"""
        return {
            # Rhythm and timing
            'tempo': 0.8,
            'rhythm_consistency': 0.9,
            'beat_confidence': 0.7,
            'swing_factor': 0.6,
            
            # Spectral characteristics
            'brightness': 1.0,
            'energy': 1.0,
            'spectral_centroid': 0.8,
            'spectral_rolloff': 0.6,
            'spectral_bandwidth': 0.7,
            
            # Timbral qualities
            'harmonic_ratio': 0.8,
            'percussive_ratio': 0.8,
            'timbral_centroid': 0.7,
            
            # Quality metrics
            'dynamic_range': 0.9,
            'spectral_flatness': 0.6,
            'complexity': 0.7,
            
            # Basic properties
            'rms_energy': 0.8,
            'peak_amplitude': 0.5,
        }
    
    async def batch_extract_features(self, audio_clips: List[np.ndarray], sample_rate: int = 44100) -> List[Dict[str, Any]]:
        """Extract features from multiple audio clips efficiently"""
        tasks = [self.extract_features(clip, sample_rate) for clip in audio_clips]
        return await asyncio.gather(*tasks)
    
    async def batch_extract_embeddings(self, audio_clips: List[np.ndarray], sample_rate: int = 44100) -> List[np.ndarray]:
        """Extract embeddings from multiple audio clips efficiently"""
        tasks = [self.extract_embedding(clip, sample_rate) for clip in audio_clips]
        return await asyncio.gather(*tasks)
    
    def validate_audio(self, audio: np.ndarray, sample_rate: int) -> Dict[str, Any]:
        """Validate audio quality and detect issues"""
        issues = {}
        
        try:
            # Check for silence
            rms = np.sqrt(np.mean(audio**2))
            if rms < 1e-6:
                issues['silence'] = True
            
            # Check for clipping
            clipping_ratio = np.sum(np.abs(audio) > 0.99) / len(audio)
            if clipping_ratio > 0.01:  # More than 1% clipped
                issues['clipping'] = clipping_ratio
            
            # Check for DC offset
            dc_offset = np.mean(audio)
            if abs(dc_offset) > 0.1:
                issues['dc_offset'] = dc_offset
            
            # Check dynamic range
            peak = np.max(np.abs(audio))
            if peak > 0:
                peak_db = 20 * np.log10(peak)
                rms_db = 20 * np.log10(rms + 1e-8)
                dynamic_range = peak_db - rms_db
                
                if dynamic_range < 6:  # Less than 6dB dynamic range
                    issues['low_dynamic_range'] = dynamic_range
            
            # Check for NaN or infinite values
            if np.any(np.isnan(audio)) or np.any(np.isinf(audio)):
                issues['invalid_values'] = True
            
            # Overall quality score
            quality_score = 1.0
            if 'silence' in issues:
                quality_score *= 0.1
            if 'clipping' in issues:
                quality_score *= (1.0 - min(issues['clipping'], 0.5))
            if 'low_dynamic_range' in issues:
                quality_score *= (dynamic_range / 20.0)  # Normalize to 20dB
            if 'invalid_values' in issues:
                quality_score = 0.0
            
            issues['quality_score'] = quality_score
            
        except Exception as e:
            self.logger.error(f"Audio validation failed: {e}")
            issues['validation_error'] = str(e)
            issues['quality_score'] = 0.0
        
        return issues
    
    async def cleanup(self):
        """Cleanup analyzer resources"""
        if self.clap_model is not None:
            del self.clap_model
            del self.clap_processor
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        
        # Clear cache
        self._feature_cache.clear()
        
        self.logger.info("Audio analyzer cleanup complete")