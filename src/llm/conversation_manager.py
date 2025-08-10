"""
Complete LLM Conversation Manager - Handles user interactions and prompt generation
"""

import asyncio
import logging
import json
import random
from typing import List, Dict, Optional, Any
from datetime import datetime

try:
    import ollama
    OLLAMA_AVAILABLE = True
except ImportError:
    OLLAMA_AVAILABLE = False
    logging.warning("Ollama client not available. LLM features will be limited.")

from ..config.settings import LLMConfig, PROMPT_TEMPLATES
from ..models.clip_data import ClipData, UserFeedback

class ConversationManager:
    """Manages conversations with user and LLM prompt generation"""
    
    def __init__(self, config: LLMConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        self.client = None
        self.conversation_history = []
        
    async def initialize(self):
        """Initialize LLM client"""
        if OLLAMA_AVAILABLE:
            try:
                self.client = ollama.AsyncClient(host=self.config.base_url)
                # Test connection
                await self.client.list()
                self.logger.info(f"Connected to Ollama at {self.config.base_url}")
            except Exception as e:
                self.logger.warning(f"Failed to connect to Ollama: {e}")
                self.client = None
        else:
            self.logger.warning("Ollama not available, using fallback responses")
    
    async def collect_taste_preferences(self) -> Dict[str, Any]:
        """Interactive taste preference collection"""
        preferences = {
            'genres': [],
            'moods': [],
            'instruments': [],
            'tempo_preference': 'medium',
            'energy_preference': 'medium',
            'style_influences': [],
            'avoid_genres': [],
            'complexity_preference': 'medium'
        }
        
        questions = [
            {
                'question': "What are your favorite music genres? (e.g., hip hop, jazz, electronic, rock, classical)",
                'key': 'genres',
                'type': 'list',
                'examples': ['hip hop', 'jazz', 'electronic', 'rock', 'classical', 'ambient', 'house', 'techno']
            },
            {
                'question': "What moods do you like in music? (e.g., dark, energetic, peaceful, mysterious, uplifting)",
                'key': 'moods', 
                'type': 'list',
                'examples': ['dark', 'bright', 'energetic', 'calm', 'mysterious', 'uplifting', 'melancholic', 'aggressive']
            },
            {
                'question': "Any favorite instruments or sounds? (e.g., piano, guitar, synthesizer, drums, bass)",
                'key': 'instruments',
                'type': 'list',
                'examples': ['piano', 'guitar', 'synthesizer', 'drums', 'bass', 'strings', 'brass', 'vocals']
            },
            {
                'question': "Tempo preference? (slow/medium/fast/varied)",
                'key': 'tempo_preference',
                'type': 'choice',
                'choices': ['slow', 'medium', 'fast', 'varied']
            },
            {
                'question': "Energy preference? (low/medium/high/varied)",
                'key': 'energy_preference',
                'type': 'choice',
                'choices': ['low', 'medium', 'high', 'varied']
            },
            {
                'question': "Musical complexity preference? (simple/medium/complex/varied)",
                'key': 'complexity_preference',
                'type': 'choice',
                'choices': ['simple', 'medium', 'complex', 'varied']
            },
            {
                'question': "Any artists, producers, or albums that influence your taste?",
                'key': 'style_influences',
                'type': 'list'
            },
            {
                'question': "Any genres or styles you want to avoid?",
                'key': 'avoid_genres',
                'type': 'list'
            }
        ]
        
        print("\n" + "="*50)
        print("🎵 MUSIC TASTE ONBOARDING 🎵")
        print("="*50)
        print("Let's learn about your musical preferences!")
        print("This will help me generate music that matches your taste.\n")
        
        for i, q in enumerate(questions, 1):
            try:
                print(f"\n[{i}/{len(questions)}] {q['question']}")
                
                # Show examples if available
                if 'examples' in q:
                    print(f"Examples: {', '.join(q['examples'][:6])}")
                
                response = input("> ").strip()
                
                if not response:
                    print("Skipped.")
                    continue
                
                if q['type'] == 'list':
                    # Split by commas and clean up
                    items = [item.strip().lower() for item in response.split(',') if item.strip()]
                    preferences[q['key']] = items
                    print(f"✓ Added: {', '.join(items)}")
                
                elif q['type'] == 'choice':
                    response_lower = response.lower()
                    if response_lower in q['choices']:
                        preferences[q['key']] = response_lower
                        print(f"✓ Set to: {response_lower}")
                    else:
                        print(f"Invalid choice. Using default: {preferences[q['key']]}")
                
                else:
                    preferences[q['key']] = response
                    print(f"✓ Noted: {response}")
                    
            except KeyboardInterrupt:
                print("\n\nOnboarding interrupted. Using partial preferences.")
                break
            except Exception as e:
                self.logger.error(f"Error collecting preferences: {e}")
        
        # Summary
        print(f"\n" + "="*50)
        print("🎯 TASTE PROFILE SUMMARY")
        print("="*50)
        
        for key, value in preferences.items():
            if value:
                display_key = key.replace('_', ' ').title()
                if isinstance(value, list):
                    print(f"  {display_key}: {', '.join(value)}")
                else:
                    print(f"  {display_key}: {value}")
        
        print("\nGreat! I'll use this to generate music that matches your taste.")
        print("="*50)
        
        return preferences
    
    async def generate_seed_prompts(self, preferences: Dict[str, Any]) -> List[str]:
        """Generate initial seed prompts based on user preferences"""
        prompts = []
        
        # Base prompt from preferences
        base_elements = []
        
        if preferences.get('genres'):
            base_elements.extend(preferences['genres'][:3])  # Top 3 genres
        
        if preferences.get('moods'):
            base_elements.extend(preferences['moods'][:2])   # Top 2 moods
        
        if preferences.get('instruments'):
            base_elements.append(f"featuring {preferences['instruments'][0]}")
        
        # Generate prompts combining preferences
        for i in range(5):  # 5 seed prompts
            elements = random.sample(base_elements, min(len(base_elements), 3))
            
            # Add tempo/energy descriptors based on preferences
            if preferences.get('tempo_preference') == 'fast':
                elements.append('uptempo')
            elif preferences.get('tempo_preference') == 'slow':
                elements.append('downtempo')
            elif preferences.get('tempo_preference') == 'varied':
                elements.append(random.choice(['uptempo', 'downtempo', 'mid-tempo']))
            
            if preferences.get('energy_preference') == 'high':
                elements.append('energetic')
            elif preferences.get('energy_preference') == 'low':
                elements.append('mellow')
            elif preferences.get('energy_preference') == 'varied':
                elements.append(random.choice(['energetic', 'mellow', 'balanced']))
            
            # Add complexity descriptors
            if preferences.get('complexity_preference') == 'complex':
                elements.append('intricate')
            elif preferences.get('complexity_preference') == 'simple':
                elements.append('minimalist')
            
            prompt = ' '.join(elements)
            if prompt:
                prompts.append(prompt)
        
        # Add some base templates if we don't have enough
        while len(prompts) < 5:
            template = random.choice(PROMPT_TEMPLATES['base_styles'])
            if template not in prompts:
                prompts.append(template)
        
        # Use LLM to enhance prompts if available
        if self.client:
            enhanced_prompts = await self._enhance_prompts_with_llm(prompts, preferences)
            return enhanced_prompts
        
        return prompts[:5]
    
    async def _enhance_prompts_with_llm(self, prompts: List[str], preferences: Dict[str, Any]) -> List[str]:
        """Use LLM to enhance and refine prompts"""
        try:
            system_prompt = """You are a music producer helping to create prompts for AI music generation. 
Given user preferences and basic prompts, enhance them to be more specific and creative while staying true to the user's taste.
Each prompt should describe a 15-second musical clip that would work well for AI generation.
Make the prompts descriptive but concise (under 20 words each).
Return exactly 5 enhanced prompts, one per line, without numbering."""
            
            user_message = f"""User preferences: {json.dumps(preferences, indent=2)}
            
Basic prompts to enhance:
{chr(10).join([f"- {p}" for p in prompts])}

Please enhance these prompts to be more specific, creative, and aligned with the user's taste. Focus on musical elements like rhythm, melody, harmony, and texture."""
            
            response = await self.client.chat(
                model=self.config.model_name,
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_message}
                ],
                options={
                    'temperature': self.config.temperature,
                    'num_predict': self.config.max_tokens
                }
            )
            
            enhanced_text = response['message']['content']
            enhanced_prompts = [
                line.strip().lstrip('- ').lstrip('* ').lstrip(f'{i}. ')
                for i, line in enumerate(enhanced_text.split('\n'), 1)
                if line.strip() and not line.strip().startswith('#') and len(line.strip()) > 5
            ]
            
            # Return first 5 valid prompts
            if len(enhanced_prompts) >= 5:
                return enhanced_prompts[:5]
            else:
                # Mix enhanced with originals if we don't have enough
                result = enhanced_prompts + prompts
                return result[:5]
            
        except Exception as e:
            self.logger.error(f"LLM prompt enhancement failed: {e}")
            return prompts
    
    async def rate_clips(self, clips: List[ClipData]) -> List[ClipData]:
        """Let user rate clips interactively"""
        print(f"\n" + "="*50)
        print(f"🎧 CLIP RATING SESSION")
        print("="*50)
        print(f"Please rate {len(clips)} clips from 1-5:")
        print("  1 = Hate it    2 = Dislike    3 = Neutral    4 = Like    5 = Love it")
        print("You can also type 'skip' to skip a clip, or 'quit' to finish early")
        print("Type 'play' to see clip details, or just enter the rating number")
        print("="*50)
        
        rated_clips = []
        
        for i, clip in enumerate(clips):
            try:
                print(f"\n📻 Clip {i+1}/{len(clips)}")
                print(f"Prompt: {clip.prompt}")
                
                # Show basic features if available
                if clip.features:
                    tempo = clip.features.get('tempo', 'unknown')
                    energy = clip.features.get('energy', 'unknown')
                    print(f"Features: tempo={tempo}, energy={energy}")
                
                while True:
                    try:
                        response = input("Rating (1-5), 'skip', 'play', or 'quit': ").strip().lower()
                        
                        if response == 'quit':
                            print("\n🛑 Rating session ended early")
                            return rated_clips
                            
                        elif response == 'skip':
                            print("⏭️  Skipped")
                            break
                            
                        elif response == 'play':
                            # Save and play the audio temporarily
                            await self._play_clip_audio(clip)
                            self._show_clip_details(clip)
                            continue
                            
                        elif response.isdigit() and 1 <= int(response) <= 5:
                            rating = int(response)
                            clip.rating = rating
                            rated_clips.append(clip)
                            
                            rating_emoji = ['😡', '😞', '😐', '😊', '😍'][rating-1]
                            print(f"✓ Rated {rating}/5 {rating_emoji}")
                            break
                            
                        else:
                            print("Please enter 1-5, 'skip', 'play', or 'quit'")
                            
                    except KeyboardInterrupt:
                        print("\n\n🛑 Rating interrupted")
                        return rated_clips
                    
            except Exception as e:
                self.logger.error(f"Error rating clip: {e}")
        
        print(f"\n" + "="*50)
        print(f"✅ Rating complete! Rated {len(rated_clips)} out of {len(clips)} clips")
        
        # Show rating summary
        if rated_clips:
            ratings = [clip.rating for clip in rated_clips]
            avg_rating = sum(ratings) / len(ratings)
            print(f"Average rating: {avg_rating:.1f}/5")
            
            rating_counts = {i: ratings.count(i) for i in range(1, 6)}
            for rating, count in rating_counts.items():
                if count > 0:
                    print(f"  {rating}/5: {count} clips")
        
        print("="*50)
        return rated_clips
    
    def _show_clip_details(self, clip: ClipData):
        """Show detailed information about a clip"""
        print(f"\n🔍 CLIP DETAILS:")
        print(f"  Prompt: {clip.prompt}")
        print(f"  Duration: {clip.features.get('duration', 'unknown')} seconds")
        
        if clip.features:
            interesting_features = [
                'tempo', 'energy', 'brightness', 'key', 'loudness',
                'rhythm_consistency', 'spectral_centroid', 'harmonic_ratio'
            ]
            
            print("  Key features:")
            for feature in interesting_features:
                if feature in clip.features:
                    value = clip.features[feature]
                    if isinstance(value, float):
                        print(f"    {feature}: {value:.3f}")
                    else:
                        print(f"    {feature}: {value}")
        
        if hasattr(clip, 'scores') and clip.scores:
            print("  Scores:")
            for score_name, score_value in clip.scores.items():
                print(f"    {score_name}: {score_value:.3f}")
        
        print(f"  Fitness: {clip.fitness:.3f}")
    
    async def present_morning_review(self, clips: List[ClipData]) -> UserFeedback:
        """Present morning review to user"""
        print(f"\n" + "="*60)
        print(f"🌅 MORNING REVIEW - Generation Results")
        print("="*60)
        print(f"Here are {len(clips)} clips from the latest generation!")
        print("Let's see what the AI discovered while you were sleeping...")
        
        feedback = UserFeedback()
        
        # Show top clips by different metrics
        try:
            # Sort by fitness
            sorted_clips = sorted(clips, key=lambda c: c.fitness, reverse=True)[:10]
            
            print(f"\n🏆 TOP CLIPS BY FITNESS:")
            print("-" * 40)
            for i, clip in enumerate(sorted_clips[:5]):
                scores_str = ""
                if hasattr(clip, 'scores') and clip.scores:
                    scores_str = f" (taste: {clip.scores.get('taste', 0):.2f}, novelty: {clip.scores.get('novelty', 0):.2f})"
                print(f"{i+1}. {clip.prompt}")
                print(f"   Fitness: {clip.fitness:.3f}{scores_str}")
            
            # Show most novel clips if available
            if clips and hasattr(clips[0], 'scores'):
                novel_clips = sorted(clips, key=lambda c: c.scores.get('novelty', 0), reverse=True)[:3]
                print(f"\n🆕 MOST NOVEL CLIPS:")
                print("-" * 40)
                for i, clip in enumerate(novel_clips):
                    novelty = clip.scores.get('novelty', 0)
                    print(f"{i+1}. {clip.prompt} (novelty: {novelty:.3f})")
            
            # Interactive feedback collection
            print(f"\n" + "="*60)
            print("💬 YOUR FEEDBACK")
            print("="*60)
            
            # Ask for preferred clips
            print(f"\nWhich clips do you like? (enter numbers 1-5, separated by commas)")
            print("Example: 1,3,5 for clips 1, 3, and 5")
            response = input("> ").strip()
            
            if response:
                try:
                    indices = [int(x.strip()) - 1 for x in response.split(',') if x.strip().isdigit()]
                    for idx in indices:
                        if 0 <= idx < len(sorted_clips):
                            clip_id = sorted_clips[idx].clip_id
                            feedback.preferred_clips.append(clip_id)
                            feedback.ratings[clip_id] = 5  # Liked clips get 5 stars
                    
                    if feedback.preferred_clips:
                        print(f"✓ Marked {len(feedback.preferred_clips)} clips as preferred")
                
                except ValueError:
                    print("Invalid input, skipping clip selection")
            
            # Ask for disliked clips
            print(f"\nAny clips you dislike? (enter numbers 1-5, separated by commas)")
            response = input("> ").strip()
            
            if response:
                try:
                    indices = [int(x.strip()) - 1 for x in response.split(',') if x.strip().isdigit()]
                    for idx in indices:
                        if 0 <= idx < len(sorted_clips):
                            clip_id = sorted_clips[idx].clip_id
                            feedback.disliked_clips.append(clip_id)
                            feedback.ratings[clip_id] = 1  # Disliked clips get 1 star
                    
                    if feedback.disliked_clips:
                        print(f"✓ Marked {len(feedback.disliked_clips)} clips as disliked")
                        
                except ValueError:
                    print("Invalid input, skipping dislike selection")
            
            # General feedback
            print(f"\n💭 General feedback about the music direction:")
            print("(style, mood, energy, instruments, etc.)")
            text_feedback = input("> ").strip()
            if text_feedback:
                feedback.text_feedback = text_feedback
                print("✓ Feedback recorded")
            
            # Specific requests
            print(f"\n🎯 Anything specific you'd like more of?")
            print("(genres, moods, instruments, techniques)")
            requests = input("> ").strip()
            if requests:
                feedback.requests = [req.strip() for req in requests.split(',') if req.strip()]
                print(f"✓ Added {len(feedback.requests)} requests")
            
            # Things to avoid
            print(f"\n🚫 Anything you'd like to avoid or reduce?")
            avoid = input("> ").strip()
            if avoid:
                feedback.avoid_keywords = [word.strip() for word in avoid.split(',') if word.strip()]
                print(f"✓ Added {len(feedback.avoid_keywords)} items to avoid")
            
            # Summary
            print(f"\n" + "="*60)
            print("📝 FEEDBACK SUMMARY")
            print("="*60)
            print(f"Preferred clips: {len(feedback.preferred_clips)}")
            print(f"Disliked clips: {len(feedback.disliked_clips)}")
            if feedback.text_feedback:
                print(f"General feedback: {feedback.text_feedback}")
            if feedback.requests:
                print(f"Requests: {', '.join(feedback.requests)}")
            if feedback.avoid_keywords:
                print(f"Avoid: {', '.join(feedback.avoid_keywords)}")
            print("="*60)
        
        except KeyboardInterrupt:
            print("\n\n🛑 Review interrupted")
        except Exception as e:
            self.logger.error(f"Error collecting feedback: {e}")
            print(f"Error during review: {e}")
        
        return feedback
    
    async def plan_next_generation(self, feedback: UserFeedback) -> List[str]:
        """Plan prompts for next generation based on feedback"""
        if not self.client:
            return self._fallback_prompt_generation(feedback)
        
        try:
            system_prompt = """You are a music producer planning the next batch of AI-generated music clips.
Based on user feedback, generate 20 creative and specific prompts for 15-second musical clips.
Each prompt should be descriptive but concise (under 25 words).
Focus on musical elements like rhythm, melody, harmony, texture, and mood.
Return exactly 20 prompts, one per line, without numbering or bullet points."""
            
            feedback_summary = []
            if feedback.text_feedback:
                feedback_summary.append(f"General feedback: {feedback.text_feedback}")
            if feedback.requests:
                feedback_summary.append(f"Wants more: {', '.join(feedback.requests)}")
            if feedback.avoid_keywords:
                feedback_summary.append(f"Wants to avoid: {', '.join(feedback.avoid_keywords)}")
            if feedback.preferred_clips:
                feedback_summary.append(f"Liked {len(feedback.preferred_clips)} clips from last batch")
            if feedback.disliked_clips:
                feedback_summary.append(f"Disliked {len(feedback.disliked_clips)} clips from last batch")
            
            user_message = f"""User feedback from morning review:
{chr(10).join(feedback_summary)}

Generate 20 creative prompts that:
1. Incorporate the user's requests and preferences
2. Avoid elements they disliked
3. Explore new creative directions while staying true to their taste
4. Include variety in tempo, mood, and instrumentation

Each prompt should describe a complete 15-second musical idea."""
            
            response = await self.client.chat(
                model=self.config.model_name,
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_message}
                ],
                options={
                    'temperature': self.config.temperature,
                    'num_predict': self.config.max_tokens
                }
            )
            
            prompts_text = response['message']['content']
            prompts = [
                line.strip().lstrip('- ').lstrip('* ').lstrip(f'{i}. ')
                for i, line in enumerate(prompts_text.split('\n'), 1)
                if line.strip() and not line.strip().startswith('#') and len(line.strip()) > 10
            ]
            
            # Ensure we have exactly 20 prompts
            if len(prompts) >= 20:
                return prompts[:20]
            else:
                # Fill remaining with fallback prompts
                fallback_prompts = self._fallback_prompt_generation(feedback)
                combined = prompts + fallback_prompts
                return combined[:20]
            
        except Exception as e:
            self.logger.error(f"LLM planning failed: {e}")
            return self._fallback_prompt_generation(feedback)
    
    def _fallback_prompt_generation(self, feedback: UserFeedback) -> List[str]:
        """Fallback prompt generation without LLM"""
        prompts = []
        
        # Use feedback requests first
        if feedback.requests:
            for request in feedback.requests[:8]:  # Up to 8 request-based prompts
                base_styles = PROMPT_TEMPLATES['base_styles']
                base = random.choice(base_styles)
                prompts.append(f"{base} with {request}")
        
        # Add variations of base styles
        base_styles = PROMPT_TEMPLATES['base_styles']
        mutations = PROMPT_TEMPLATES['mutations']
        elements = PROMPT_TEMPLATES['elements']
        adjectives = PROMPT_TEMPLATES['adjectives']
        
        while len(prompts) < 20:
            if len(prompts) % 3 == 0:
                # Use base style
                style = random.choice(base_styles)
                # Check if it contains avoided keywords
                if not any(avoid in style.lower() for avoid in feedback.avoid_keywords):
                    prompts.append(style)
            else:
                # Create mutation
                base = random.choice(base_styles)
                mutation = random.choice(mutations)
                
                # Replace placeholders
                if '{element}' in mutation:
                    element = random.choice(elements)
                    mutation = mutation.replace('{element}', element)
                if '{adjective}' in mutation:
                    adjective = random.choice(adjectives)
                    mutation = mutation.replace('{adjective}', adjective)
                
                prompt = f"{base}, {mutation}"
                
                # Check if it contains avoided keywords
                if not any(avoid in prompt.lower() for avoid in feedback.avoid_keywords):
                    prompts.append(prompt)
        
        return prompts[:20]
    
    async def evolve_prompts(self, clips: List[ClipData]) -> List[str]:
        """Evolve prompts based on successful clips"""
        if not self.client:
            return self._fallback_evolve_prompts(clips)
        
        try:
            # Get top performing clips
            top_clips = sorted(clips, key=lambda c: c.fitness, reverse=True)[:10]
            
            system_prompt = """You are a music producer evolving successful musical concepts.
Given a list of successful music prompts and their fitness scores, create 15 new prompts that:
1. Build upon the successful elements
2. Introduce creative variations and mutations
3. Explore new but related directions
4. Maintain musical coherence and creativity

Each prompt should describe a complete 15-second musical idea.
Return exactly 15 prompts, one per line, without numbering."""
            
            clip_info = []
            for clip in top_clips:
                scores_info = ""
                if hasattr(clip, 'scores') and clip.scores:
                    taste = clip.scores.get('taste', 0)
                    novelty = clip.scores.get('novelty', 0)
                    scores_info = f" [taste: {taste:.2f}, novelty: {novelty:.2f}]"
                
                clip_info.append(f"- {clip.prompt} (fitness: {clip.fitness:.3f}){scores_info}")
            
            user_message = f"""Successful clips to evolve from:
{chr(10).join(clip_info)}

Create 15 evolved prompts that build on these successes while adding creative variations.
Focus on the musical elements that made these clips successful."""
            
            response = await self.client.chat(
                model=self.config.model_name,
                messages=[
                    {'role': 'system', 'content': system_prompt},
                    {'role': 'user', 'content': user_message}
                ],
                options={
                    'temperature': self.config.temperature,
                    'num_predict': self.config.max_tokens
                }
            )
            
            prompts_text = response['message']['content']
            prompts = [
                line.strip().lstrip('- ').lstrip('* ').lstrip(f'{i}. ')
                for i, line in enumerate(prompts_text.split('\n'), 1)
                if line.strip() and not line.strip().startswith('#') and len(line.strip()) > 10
            ]
            
            return prompts[:15] if len(prompts) >= 15 else prompts
            
        except Exception as e:
            self.logger.error(f"LLM prompt evolution failed: {e}")
            return self._fallback_evolve_prompts(clips)
    
    def _fallback_evolve_prompts(self, clips: List[ClipData]) -> List[str]:
        """Fallback prompt evolution without LLM"""
        if not clips:
            return random.sample(PROMPT_TEMPLATES['base_styles'], 15)
        
        # Get top clips
        top_clips = sorted(clips, key=lambda c: c.fitness, reverse=True)[:5]
        
        evolved_prompts = []
        mutations = PROMPT_TEMPLATES['mutations']
        elements = PROMPT_TEMPLATES['elements']
        adjectives = PROMPT_TEMPLATES['adjectives']
        
        for clip in top_clips:
            base_prompt = clip.prompt
            
            # Create 3 mutations per top clip
            for _ in range(3):
                mutation = random.choice(mutations)
                
                # Replace placeholders
                if '{element}' in mutation:
                    mutation = mutation.replace('{element}', random.choice(elements))
                if '{adjective}' in mutation:
                    mutation = mutation.replace('{adjective}', random.choice(adjectives))
                
                evolved_prompt = f"{base_prompt}, {mutation}"
                evolved_prompts.append(evolved_prompt)
        
        return evolved_prompts[:15]
    
    async def generate_base_prompts(self, count: int = 20) -> List[str]:
        """Generate base prompts for initial generation"""
        if count <= len(PROMPT_TEMPLATES['base_styles']):
            return random.sample(PROMPT_TEMPLATES['base_styles'], count)
        
        prompts = PROMPT_TEMPLATES['base_styles'].copy()
        
        # Generate additional prompts by combining templates
        while len(prompts) < count:
            base = random.choice(PROMPT_TEMPLATES['base_styles'])
            element = random.choice(PROMPT_TEMPLATES['elements'])
            adjective = random.choice(PROMPT_TEMPLATES['adjectives'])
            
            # Create variations
            variations = [
                f"{adjective} {base}",
                f"{base} with {element}",
                f"{adjective} {base} featuring {element}",
                f"experimental {base} with {adjective} {element}"
            ]
            
            new_prompt = random.choice(variations)
            if new_prompt not in prompts:
                prompts.append(new_prompt)
        
        return prompts[:count]
    
    async def _llm_generate(self, prompt: str) -> str:
        """Generate text using the LLM"""
        try:
            if not self.client:
                raise RuntimeError("LLM client not initialized")
            
            response = await self.client.chat(
                model=self.config.model_name,
                messages=[
                    {
                        "role": "user", 
                        "content": prompt
                    }
                ],
                options={
                    "temperature": self.config.temperature,
                    "max_tokens": self.config.max_tokens
                }
            )
            
            return response['message']['content']
            
        except Exception as e:
            self.logger.error(f"LLM generation failed: {e}")
            raise
    
    async def ask_yes_no(self, question: str) -> bool:
        """Ask a yes/no question"""
        try:
            while True:
                response = input(f"{question} (y/n): ").strip().lower()
                if response in ['y', 'yes']:
                    return True
                elif response in ['n', 'no']:
                    return False
                else:
                    print("Please enter 'y' or 'n'")
        except KeyboardInterrupt:
            return False
        except Exception as e:
            self.logger.error(f"Error asking question: {e}")
            return False
    
    async def get_user_input(self, prompt: str, default: str = "") -> str:
        """Get text input from user"""
        try:
            full_prompt = f"{prompt}"
            if default:
                full_prompt += f" (default: {default})"
            full_prompt += ": "
            
            response = input(full_prompt).strip()
            return response if response else default
        except KeyboardInterrupt:
            return default
        except Exception as e:
            self.logger.error(f"Error getting user input: {e}")
            return default
    
    def add_to_conversation_history(self, role: str, content: str):
        """Add message to conversation history"""
        self.conversation_history.append({
            'role': role,
            'content': content,
            'timestamp': datetime.now()
        })
        
        # Keep only last 20 messages to avoid memory issues
        if len(self.conversation_history) > 20:
            self.conversation_history = self.conversation_history[-20:]
    
    async def _play_clip_audio(self, clip):
        """Play audio clip temporarily during rating"""
        try:
            import tempfile
            import subprocess
            import soundfile as sf
            from pathlib import Path
            
            # Create temporary file
            temp_dir = Path(tempfile.gettempdir())
            temp_file = temp_dir / f"temp_clip_{clip.clip_id[:8]}.wav"
            
            # Save audio to temporary file
            sample_rate = clip.features.get('sample_rate', 44100)
            sf.write(str(temp_file), clip.audio_data, sample_rate)
            
            print(f"🎵 Playing: {temp_file.name}")
            print(f"📁 Saved temporarily to: {temp_file}")
            
            # Try to play on macOS
            try:
                subprocess.run(['open', str(temp_file)], check=True)
                print("🔊 Audio should be playing in your default audio player")
            except subprocess.CalledProcessError:
                # Fallback: just show file location
                print(f"⚠️  Couldn't auto-play. Manually open: {temp_file}")
            except FileNotFoundError:
                print(f"⚠️  'open' command not found. Manually open: {temp_file}")
            
        except Exception as e:
            print(f"❌ Error playing audio: {e}")
            print("The clip exists in memory but couldn't be played")

    async def cleanup(self):
        """Cleanup conversation manager"""
        self.conversation_history.clear()
        if self.client:
            # Ollama client doesn't need explicit cleanup
            pass