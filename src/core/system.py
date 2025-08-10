"""
Core Music Evolution System - Main orchestrator class
"""

import asyncio
import logging
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from datetime import datetime

from ..config.settings import SystemConfig
from ..generators.music_generator import MusicGeneratorPool
from ..analysis.audio_analyzer import AudioAnalyzer
from ..evolution.map_elites import MAPElites
from ..storage.archive_manager import ArchiveManager
from ..llm.conversation_manager import ConversationManager
from ..models.clip_data import ClipData, GenerationMetadata

class MusicEvolutionSystem:
    """Main system orchestrator for evolutionary music generation"""
    
    def __init__(self, config: SystemConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Initialize components
        self.generator_pool = MusicGeneratorPool(config.generation)
        self.analyzer = AudioAnalyzer(config.analysis)
        self.map_elites = MAPElites(config.analysis, config.generation)
        self.archive = ArchiveManager(config.storage)
        self.conversation = ConversationManager(config.llm)
        
        # System state
        self.taste_vector: Optional[np.ndarray] = None
        self.generation_count: int = 0
        self.is_running: bool = False
        
        # Ensure output directory exists
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
    
    async def initialize(self, synthetic_only: bool = False):
        """Initialize all system components"""
        self.logger.info("Initializing music evolution system...")
        
        await asyncio.gather(
            self.generator_pool.initialize(synthetic_only=synthetic_only),
            self.analyzer.initialize(),
            self.archive.initialize(),
            self.conversation.initialize()
        )
        
        # Load existing taste vector if available
        self.taste_vector = await self.archive.load_taste_vector()
        if self.taste_vector is not None:
            self.logger.info("Loaded existing taste vector")
        
        self.logger.info("System initialization complete")
    
    async def onboard_taste(self) -> np.ndarray:
        """Interactive taste onboarding process"""
        self.logger.info("Starting taste onboarding...")
        
        if self.taste_vector is not None:
            response = await self.conversation.ask_yes_no(
                "I found an existing taste profile. Would you like to update it?"
            )
            if not response:
                return self.taste_vector
        
        # Ask about musical preferences
        preferences = await self.conversation.collect_taste_preferences()
        
        # Generate seed clips based on preferences
        seed_prompts = await self.conversation.generate_seed_prompts(preferences)
        self.logger.info(f"Generated {len(seed_prompts)} seed prompts")
        
        # Generate and analyze seed clips
        seed_clips = []
        for i, prompt in enumerate(seed_prompts):
            self.logger.info(f"Generating seed clip {i+1}/{len(seed_prompts)}: {prompt}")
            audio_data = await self.generator_pool.generate_clip(prompt, duration=30)  # Fixed: use 30 seconds
            
            if audio_data is not None:
                # Analyze the clip
                features = await self.analyzer.extract_features(audio_data)
                embedding = await self.analyzer.extract_embedding(audio_data)
                
                clip = ClipData(
                    audio_data=audio_data,
                    prompt=prompt,
                    embedding=embedding,
                    features=features,
                    metadata=GenerationMetadata(
                        generation=0,
                        parent_prompts=[prompt],
                        creation_time=datetime.now()
                    )
                )
                seed_clips.append(clip)
                
                # Save immediately so you can listen to it!
                await self.archive.store_clip(clip)
                self.logger.info(f"💾 Saved seed clip {i+1} to: {self.archive.audio_dir / f'{clip.simple_id}.wav'}")
        
        if not seed_clips:
            raise RuntimeError("Failed to generate any seed clips")
        
        # Let LLM automatically rate the clips based on your taste preferences
        rated_clips = await self._llm_rate_clips(seed_clips, preferences)
        
        # Compute taste vector from ratings
        self.taste_vector = self._compute_taste_vector(rated_clips)
        
        # Save taste vector and initial clips
        await self.archive.save_taste_vector(self.taste_vector)
        for clip in rated_clips:
            await self.archive.store_clip(clip)
        
        self.logger.info("Taste onboarding complete")
        return self.taste_vector
    
    async def run_nightly_cycle(self):
        """Run one complete evolutionary cycle"""
        if self.taste_vector is None:
            self.logger.warning("No taste vector found. Running onboarding first...")
            await self.onboard_taste()
        
        self.logger.info(f"Starting nightly cycle {self.generation_count + 1}")
        
        # Generate new batch
        new_clips = await self._generate_batch()
        
        # Analyze and score clips
        scored_clips = await self._analyze_and_score_clips(new_clips)
        
        # Update MAP-Elites archive
        elite_clips = await self.map_elites.update_archive(scored_clips)
        
        # Store results
        for clip in elite_clips:
            await self.archive.store_clip(clip)
        
        # Update generation count
        self.generation_count += 1
        
        # Generate summary
        summary = await self._generate_cycle_summary(elite_clips)
        await self.archive.store_generation_summary(self.generation_count, summary)
        
        self.logger.info(f"Nightly cycle {self.generation_count} complete. Generated {len(elite_clips)} elite clips")
    
    async def morning_review(self):
        """Present morning review to user"""
        self.logger.info("Starting morning review...")
        
        # Get latest generation results
        latest_clips = await self.archive.get_latest_clips(limit=20)
        if not latest_clips:
            self.logger.warning("No clips found for review")
            return
        
        # Present review to user
        feedback = await self.conversation.present_morning_review(latest_clips)
        
        # Update taste vector based on feedback
        if feedback.ratings or feedback.text_feedback:
            await self._update_taste_vector(feedback)
        
        # Plan next generation based on feedback
        next_prompts = await self.conversation.plan_next_generation(feedback)
        await self.archive.store_next_prompts(next_prompts)
        
        self.logger.info("Morning review complete")
    
    async def run_continuous(self):
        """Run continuous evolution loop"""
        self.logger.info("Starting continuous evolution mode...")
        self.is_running = True
        
        try:
            while self.is_running:
                await self.run_nightly_cycle()
                
                # Check if it's time for review
                if self.generation_count % 5 == 0:  # Every 5 generations
                    await self.morning_review()
                
                # Sleep for a bit to avoid overwhelming the system
                await asyncio.sleep(60)  # 1 minute between cycles
                
        except KeyboardInterrupt:
            self.logger.info("Stopping continuous evolution...")
        finally:
            self.is_running = False
    
    async def _generate_batch(self) -> List[ClipData]:
        """Generate a batch of new clips"""
        clips = []
        
        # Get prompts for new generation
        base_prompts = await self._get_generation_prompts()
        
        # Generate clips in parallel
        generation_tasks = []
        for prompt in base_prompts:
            task = self._generate_single_clip(prompt)
            generation_tasks.append(task)
        
        # Wait for all generations to complete
        results = await asyncio.gather(*generation_tasks, return_exceptions=True)
        
        # Filter out failed generations
        for result in results:
            if isinstance(result, ClipData):
                clips.append(result)
            elif isinstance(result, Exception):
                self.logger.warning(f"Generation failed: {result}")
        
        self.logger.info(f"Generated {len(clips)} clips out of {len(base_prompts)} attempts")
        return clips
    
    async def _generate_single_clip(self, prompt: str) -> Optional[ClipData]:
        """Generate a single clip with analysis"""
        try:
            # Generate audio
            audio_data = await self.generator_pool.generate_clip(
                prompt, 
                duration=self.config.generation.clip_duration
            )
            
            if audio_data is None:
                return None
            
            # Analyze clip
            features = await self.analyzer.extract_features(audio_data)
            embedding = await self.analyzer.extract_embedding(audio_data)
            
            # Create clip data
            clip = ClipData(
                audio_data=audio_data,
                prompt=prompt,
                embedding=embedding,
                features=features,
                metadata=GenerationMetadata(
                    generation=self.generation_count + 1,
                    parent_prompts=[prompt],
                    creation_time=datetime.now()
                )
            )
            
            return clip
            
        except Exception as e:
            self.logger.error(f"Failed to generate clip for prompt '{prompt}': {e}")
            return None
    
    async def _analyze_and_score_clips(self, clips: List[ClipData]) -> List[ClipData]:
        """Analyze and score clips for evolution"""
        for clip in clips:
            # Calculate scores
            clip.scores = await self._calculate_clip_scores(clip)
        
        return clips
    
    async def _calculate_clip_scores(self, clip: ClipData) -> Dict[str, float]:
        """Calculate various scores for a clip"""
        scores = {}
        
        # Taste similarity score
        if self.taste_vector is not None:
            taste_similarity = np.dot(clip.embedding, self.taste_vector)
            scores['taste'] = float(taste_similarity)
        else:
            scores['taste'] = 0.0
        
        # Novelty score (distance to nearest archive neighbor)
        novelty_score = await self.archive.calculate_novelty_score(clip.embedding)
        scores['novelty'] = novelty_score
        
        # Quality score (based on audio features)
        quality_score = self._calculate_quality_score(clip.features)
        scores['quality'] = quality_score
        
        # LLM evaluation score (if available)
        if hasattr(self, 'conversation') and self.conversation.client:
            llm_score = await self._llm_evaluate_clip(clip)
            scores['llm_evaluation'] = llm_score
        
        # Combined score
        weights = self.config.generation
        combined_score = (
            weights.taste_weight * scores['taste'] +
            weights.novelty_weight * scores['novelty'] +
            weights.quality_weight * scores['quality']
        )
        scores['combined'] = combined_score
        
        return scores
    
    async def _llm_evaluate_clip(self, clip: ClipData) -> float:
        """Evaluate clip using LLM"""
        try:
            # Extract key features for LLM evaluation
            features = clip.features
            tempo = features.get('tempo', 'unknown')
            energy = features.get('rms_energy', 'unknown') 
            brightness = features.get('brightness', 'unknown')
            
            # Create evaluation prompt for LLM
            evaluation_prompt = f'''
            Evaluate this 30-second music clip on a scale of 1-10:
            
            Generated Prompt: "{clip.prompt}"
            
            Audio Features:
            - Tempo: {tempo} BPM
            - Energy Level: {energy}
            - Brightness: {brightness}
            
            Rate this clip (1-10) based on:
            1. Musical novelty and interestingness (50%)
            2. Overall musical quality and coherence (30%) 
            3. Technical execution and production (20%)
            
            Respond with just: SCORE: X (where X is 1-10)
            Then explain in 1-2 sentences why you gave this score.
            '''
            
            # Send to LLM
            response = await self.conversation._llm_generate(evaluation_prompt)
            
            # Extract score from response
            score = self._extract_llm_score(response)
            
            # Store LLM feedback in clip
            if not hasattr(clip, 'llm_feedback'):
                clip.llm_feedback = response
            
            return score / 10.0  # Normalize to 0-1
            
        except Exception as e:
            self.logger.warning(f"LLM evaluation failed: {e}")
            # Fallback to feature-based scoring
            return self._fallback_llm_score(clip)
    
    def _extract_llm_score(self, llm_response: str) -> float:
        """Extract numerical score from LLM response"""
        try:
            import re
            # Look for "SCORE: X" pattern
            match = re.search(r'SCORE:\s*(\d+)', llm_response, re.IGNORECASE)
            if match:
                score = int(match.group(1))
                return max(1, min(10, score))  # Clamp to 1-10
            else:
                # Fallback: look for any number 1-10
                numbers = re.findall(r'\b([1-9]|10)\b', llm_response)
                if numbers:
                    return int(numbers[0])
                return 5  # Default middle score
        except:
            return 5
    
    def _fallback_llm_score(self, clip: ClipData) -> float:
        """Fallback scoring when LLM fails"""
        features = clip.features
        
        # Base score
        score = 0.5
        
        # Reward reasonable tempo
        tempo = features.get('tempo', 120)
        if 60 <= tempo <= 180:
            score += 0.1
        
        # Reward good energy
        energy = features.get('rms_energy', 0.1)
        if 0.05 <= energy <= 0.5:
            score += 0.1
        
        # Add some randomness for "novelty"
        import random
        score += random.uniform(-0.1, 0.2)
        
        return max(0.0, min(1.0, score))
    
    async def _llm_rate_clips(self, clips, user_preferences):
        """Have LLM automatically rate clips based on user preferences and audio analysis"""
        rated_clips = []
        
        for i, clip in enumerate(clips, 1):
            self.logger.info(f"🤖 LLM rating clip {i}/{len(clips)}...")
            
            # Extract detailed audio features for LLM analysis
            features = clip.features
            
            # Create comprehensive prompt for LLM rating
            rating_prompt = f'''
            You are an expert music critic rating a 30-second music clip. Rate this clip 1-5 stars based on how well it matches the user's stated preferences.
            
            USER'S MUSIC PREFERENCES:
            • Genres: {user_preferences.get("genres", ["electronic"])}
            • Moods: {user_preferences.get("moods", ["mysterious"])}
            • Instruments: {user_preferences.get("instruments", ["synthesizers"])}
            • Influences: {user_preferences.get("influences", ["jai paul", "aphex twin"])}
            • Tempo: {user_preferences.get("tempo", "varied")}
            • Energy: {user_preferences.get("energy", "varied")}
            
            GENERATED CLIP ANALYSIS:
            • Prompt: "{clip.prompt}"
            • Tempo: {features.get('tempo', 'unknown')} BPM
            • Energy Level: {features.get('rms_energy', 'unknown'):.3f}
            • Brightness: {features.get('brightness', 'unknown'):.3f}
            • Key: {features.get('key', 'unknown')} {features.get('scale', 'unknown')}
            • Spectral Centroid: {features.get('spectral_centroid', 'unknown')} Hz
            • Zero Crossing Rate: {features.get('zcr', 'unknown'):.3f}
            • MFCCs: {str(features.get('mfcc', []))[:100]}...
            • Dynamic Range: {features.get('dynamic_range', 'unknown'):.2f} dB
            
            RATING CRITERIA:
            1. Genre Match (25%): Does it fit the electronic/experimental style?
            2. Mood Alignment (25%): Does it capture the mysterious, atmospheric vibe?
            3. Influence Similarity (25%): Does it feel like Jai Paul/Aphex Twin/Portishead?
            4. Technical Quality (15%): Good production values, interesting sounds?
            5. Innovation Factor (10%): Unexpected, creative elements?
            
            Respond with: RATING: X/5
            Then explain your reasoning in 2-3 sentences, focusing on how well it matches the user's taste.
            '''
            
            try:
                # Send to LLM
                response = await self.conversation._llm_generate(rating_prompt)
                
                # Extract rating
                rating = self._extract_rating_from_response(response)
                
                # Add rating and LLM feedback to clip
                clip.rating = rating
                clip.llm_feedback = response
                clip.notes = f"Auto-rated {rating}/5 by LLM"
                
                self.logger.info(f"  📊 Rated {rating}/5 - {clip.prompt[:60]}...")
                
            except Exception as e:
                self.logger.warning(f"LLM rating failed: {e}")
                # Fallback rating based on features
                clip.rating = self._fallback_feature_rating(clip, user_preferences)
                clip.notes = f"Fallback rating {clip.rating}/5"
            
            rated_clips.append(clip)
        
        return rated_clips
    
    def _extract_rating_from_response(self, response: str) -> int:
        """Extract rating from LLM response"""
        import re
        
        # Look for "RATING: X/5" pattern
        match = re.search(r'RATING:\s*(\d+)(?:/5)?', response, re.IGNORECASE)
        if match:
            rating = int(match.group(1))
            return max(1, min(5, rating))
        
        # Fallback: look for "X/5" pattern
        match = re.search(r'(\d+)/5', response)
        if match:
            rating = int(match.group(1))
            return max(1, min(5, rating))
        
        # Fallback: look for any number 1-5
        numbers = re.findall(r'\b([1-5])\b', response)
        if numbers:
            return int(numbers[0])
        
        return 3  # Default middle rating
    
    def _fallback_feature_rating(self, clip, user_preferences) -> int:
        """Fallback rating based on audio features when LLM fails"""
        features = clip.features
        score = 3  # Start with middle rating
        
        # Genre match (electronic preferences)
        if 'electronic' in str(user_preferences.get("genres", [])).lower():
            # Reward higher spectral activity (more electronic-sounding)
            if features.get('brightness', 0) > 0.5:
                score += 0.5
            if features.get('zcr', 0) > 0.1:  # More complex waveforms
                score += 0.5
        
        # Tempo preferences
        tempo = features.get('tempo', 120)
        tempo_pref = user_preferences.get("tempo", "varied")
        if tempo_pref == "varied" or (60 <= tempo <= 180):
            score += 0.5
        
        # Mysterious/atmospheric (prefer lower energy, more complex)
        if 'mysterious' in str(user_preferences.get("moods", [])).lower():
            energy = features.get('rms_energy', 0.2)
            if 0.1 <= energy <= 0.4:  # Mid-low energy
                score += 0.5
        
        return max(1, min(5, int(score)))
    
    def _calculate_quality_score(self, features: Dict) -> float:
        """Calculate quality score based on audio features"""
        score = 0.0
        
        # Tempo consistency (prefer on-beat tempos)
        if 'tempo' in features:
            tempo = features['tempo']
            # Prefer tempos in common ranges
            if 60 <= tempo <= 180:
                score += 0.3
        
        # Dynamic range (avoid clipping)
        if 'dynamic_range' in features:
            dr = features['dynamic_range']
            if dr > 6:  # Good dynamic range
                score += 0.3
        
        # Spectral balance
        if 'spectral_centroid' in features:
            centroid = features['spectral_centroid']
            # Prefer balanced frequency content
            if 1000 <= centroid <= 4000:
                score += 0.2
        
        # Rhythmic consistency
        if 'rhythm_consistency' in features:
            score += features['rhythm_consistency'] * 0.2
        
        return min(score, 1.0)
    
    async def _get_generation_prompts(self) -> List[str]:
        """Get prompts for next generation"""
        # Get stored prompts from previous review
        stored_prompts = await self.archive.get_next_prompts()
        if stored_prompts:
            return stored_prompts
        
        # Generate new prompts based on archive
        recent_clips = await self.archive.get_recent_clips(limit=20)
        if recent_clips:
            prompts = await self.conversation.evolve_prompts(recent_clips)
        else:
            # Fallback to base prompts
            prompts = await self.conversation.generate_base_prompts(
                self.config.generation.batch_size
            )
        
        return prompts[:self.config.generation.batch_size]
    
    def _compute_taste_vector(self, rated_clips: List[ClipData]) -> np.ndarray:
        """Compute taste vector from rated clips"""
        # Weight embeddings by ratings
        weighted_embeddings = []
        
        for clip in rated_clips:
            if hasattr(clip, 'rating') and clip.rating > 0:
                # Weight by rating (higher rated clips contribute more)
                weight = clip.rating / 5.0  # Normalize to 0-1
                weighted_embedding = clip.embedding * weight
                weighted_embeddings.append(weighted_embedding)
        
        if not weighted_embeddings:
            # Fallback: use average of all embeddings
            embeddings = [clip.embedding for clip in rated_clips]
            return np.mean(embeddings, axis=0)
        
        # Return weighted average
        return np.mean(weighted_embeddings, axis=0)
    
    async def _update_taste_vector(self, feedback):
        """Update taste vector based on user feedback"""
        # This is a simplified update - in practice you'd want more sophisticated learning
        if hasattr(feedback, 'preferred_clips') and feedback.preferred_clips:
            preferred_embeddings = []
            for clip_id in feedback.preferred_clips:
                clip = await self.archive.get_clip(clip_id)
                if clip:
                    preferred_embeddings.append(clip.embedding)
            
            if preferred_embeddings:
                # Move taste vector towards preferred clips
                preferred_centroid = np.mean(preferred_embeddings, axis=0)
                learning_rate = 0.1  # How fast to adapt
                self.taste_vector = (
                    (1 - learning_rate) * self.taste_vector + 
                    learning_rate * preferred_centroid
                )
                
                # Save updated taste vector
                await self.archive.save_taste_vector(self.taste_vector)
    
    async def _generate_cycle_summary(self, elite_clips: List[ClipData]) -> Dict:
        """Generate summary of evolution cycle"""
        summary = {
            'generation': self.generation_count + 1,
            'elite_count': len(elite_clips),
            'timestamp': datetime.now().isoformat(),
            'avg_scores': {},
            'best_clips': []
        }
        
        if elite_clips:
            # Calculate average scores
            all_scores = {key: [] for key in elite_clips[0].scores.keys()}
            for clip in elite_clips:
                for key, value in clip.scores.items():
                    all_scores[key].append(value)
            
            summary['avg_scores'] = {
                key: float(np.mean(values)) 
                for key, values in all_scores.items()
            }
            
            # Get best clips by combined score
            sorted_clips = sorted(
                elite_clips, 
                key=lambda c: c.scores.get('combined', 0), 
                reverse=True
            )
            
            summary['best_clips'] = [
                {
                    'prompt': clip.prompt,
                    'scores': clip.scores,
                    'features': {k: v for k, v in clip.features.items() 
                               if isinstance(v, (int, float, str))}
                }
                for clip in sorted_clips[:5]  # Top 5
            ]
        
        return summary
    
    async def cleanup(self):
        """Cleanup system resources"""
        self.logger.info("Cleaning up system resources...")
        self.is_running = False
        
        await asyncio.gather(
            self.generator_pool.cleanup(),
            self.analyzer.cleanup(),
            self.archive.cleanup(),
            return_exceptions=True
        )