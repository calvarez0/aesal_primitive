"""
Archive Manager - Storage and retrieval system for clips and metadata
"""

import asyncio
import logging
import sqlite3
import pickle
import json
import numpy as np
from pathlib import Path
from typing import List, Dict, Optional, Any, Tuple
from datetime import datetime, timedelta
import aiosqlite

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False
    logging.warning("FAISS not available. Vector search will be limited.")

from ..config.settings import StorageConfig
from ..models.clip_data import ClipData, GenerationSummary, TasteProfile, UserFeedback

class ArchiveManager:
    """Manages storage and retrieval of clips, embeddings, and metadata"""
    
    def __init__(self, config: StorageConfig):
        self.config = config
        self.logger = logging.getLogger(__name__)
        
        # Database paths
        self.db_path = Path(config.archive_db)
        self.vector_db_path = Path(config.vector_db)
        self.base_audio_dir = Path(config.audio_dir)
        self.backup_dir = Path(config.backup_dir)
        
        # Create timestamped audio directory
        from datetime import datetime
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.audio_dir = self.base_audio_dir / f"session_{timestamp}"
        
        # Create directories
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.backup_dir.mkdir(parents=True, exist_ok=True)
        
        # Simple ID counter
        self.clip_counter = 1
        
        # Vector index
        self.vector_index = None
        self.clip_id_to_index = {}
        self.index_to_clip_id = {}
        self.embedding_dim = None
        
        # Cache
        self._cache = {}
        
    async def initialize(self):
        """Initialize the archive system"""
        self.logger.info("Initializing archive manager...")
        
        # Initialize SQLite database
        await self._initialize_database()
        
        # Initialize vector index
        await self._initialize_vector_index()
        
        self.logger.info("Archive manager initialization complete")
    
    async def _initialize_database(self):
        """Initialize SQLite database with tables"""
        async with aiosqlite.connect(self.db_path) as db:
            # Clips table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS clips (
                    clip_id TEXT PRIMARY KEY,
                    prompt TEXT NOT NULL,
                    audio_path TEXT,
                    embedding_path TEXT,
                    features TEXT,  -- JSON
                    scores TEXT,    -- JSON
                    metadata TEXT,  -- JSON
                    fitness REAL,
                    rating INTEGER,
                    tags TEXT,      -- JSON array
                    notes TEXT,
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP
                )
            """)
            
            # Taste profiles table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS taste_profiles (
                    profile_id TEXT PRIMARY KEY,
                    taste_vector_path TEXT,
                    preferences TEXT,  -- JSON
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP,
                    is_active BOOLEAN DEFAULT 1
                )
            """)
            
            # Generation summaries table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS generation_summaries (
                    generation INTEGER PRIMARY KEY,
                    summary_data TEXT,  -- JSON
                    created_at TIMESTAMP
                )
            """)
            
            # User feedback table
            await db.execute("""
                CREATE TABLE IF NOT EXISTS user_feedback (
                    session_id TEXT PRIMARY KEY,
                    feedback_data TEXT,  -- JSON
                    created_at TIMESTAMP
                )
            """)
            
            # Next prompts table (for planning)
            await db.execute("""
                CREATE TABLE IF NOT EXISTS next_prompts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prompt TEXT NOT NULL,
                    priority REAL DEFAULT 1.0,
                    used BOOLEAN DEFAULT 0,
                    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
                )
            """)
            
            # Create indexes
            await db.execute("CREATE INDEX IF NOT EXISTS idx_clips_created_at ON clips(created_at)")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_clips_fitness ON clips(fitness)")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_clips_rating ON clips(rating)")
            await db.execute("CREATE INDEX IF NOT EXISTS idx_generation_summaries_generation ON generation_summaries(generation)")
            
            await db.commit()
    
    async def _initialize_vector_index(self):
        """Initialize FAISS vector index"""
        if not FAISS_AVAILABLE:
            self.logger.warning("FAISS not available, vector operations will be limited")
            return
        
        try:
            if self.vector_db_path.exists():
                # Load existing index
                self.vector_index = faiss.read_index(str(self.vector_db_path))
                
                # Load clip ID mappings
                mapping_path = self.vector_db_path.with_suffix('.mapping')
                if mapping_path.exists():
                    with open(mapping_path, 'rb') as f:
                        mappings = pickle.load(f)
                        self.clip_id_to_index = mappings.get('clip_id_to_index', {})
                        self.index_to_clip_id = mappings.get('index_to_clip_id', {})
                        self.embedding_dim = mappings.get('embedding_dim')
                
                self.logger.info(f"Loaded existing vector index with {self.vector_index.ntotal} vectors")
            else:
                # Will be created when first embedding is added
                self.logger.info("No existing vector index found, will create new one")
                
        except Exception as e:
            self.logger.error(f"Failed to load vector index: {e}")
            self.vector_index = None
    
    async def store_clip(self, clip: ClipData) -> bool:
        """Store a clip in the archive"""
        try:
            # Generate simple ID if not set
            if not hasattr(clip, 'simple_id') or not clip.simple_id:
                clip.simple_id = f"clip_{self.clip_counter:04d}"
                self.clip_counter += 1
            
            # Save audio file with simple name
            audio_filename = f"{clip.simple_id}.wav"
            audio_path = self.audio_dir / audio_filename
            await self._save_audio_file(clip.audio_data, audio_path, clip.sample_rate)
            clip.audio_path = str(audio_path)
            
            # Save embedding to vector index
            await self._add_embedding_to_index(clip.clip_id, clip.embedding)
            
            # Save to database
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    INSERT OR REPLACE INTO clips 
                    (clip_id, prompt, audio_path, features, scores, metadata, 
                     fitness, rating, tags, notes, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    clip.clip_id,
                    clip.prompt,
                    clip.audio_path,
                    json.dumps(clip.features),
                    json.dumps(clip.scores),
                    json.dumps(clip.metadata.to_dict()),
                    clip.fitness,
                    clip.rating,
                    json.dumps(clip.tags),
                    clip.notes,
                    clip.metadata.creation_time,
                    datetime.now()
                ))
                await db.commit()
            
            self.logger.debug(f"Stored clip {clip.clip_id}")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to store clip {clip.clip_id}: {e}")
            return False
    
    async def _save_audio_file(self, audio_data: np.ndarray, path: Path, sample_rate: int):
        """Save audio data to file"""
        try:
            import soundfile as sf
            sf.write(str(path), audio_data, sample_rate)
        except ImportError:
            # Fallback using scipy
            try:
                from scipy.io import wavfile
                # Normalize to 16-bit range
                audio_int16 = (audio_data * 32767).astype(np.int16)
                wavfile.write(str(path), sample_rate, audio_int16)
            except ImportError:
                # Last resort: save as numpy array
                np.save(str(path.with_suffix('.npy')), audio_data)
                self.logger.warning(f"Saved audio as numpy array: {path}")
    
    async def _add_embedding_to_index(self, clip_id: str, embedding: np.ndarray):
        """Add embedding to vector index"""
        if not FAISS_AVAILABLE:
            return
        
        try:
            # Initialize index if needed
            if self.vector_index is None:
                self.embedding_dim = len(embedding)
                self.vector_index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product for cosine similarity
                self.logger.info(f"Created new vector index with dimension {self.embedding_dim}")
            
            # Normalize embedding for cosine similarity
            normalized_embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            # Add to index
            index_position = self.vector_index.ntotal
            self.vector_index.add(normalized_embedding.reshape(1, -1).astype(np.float32))
            
            # Update mappings
            self.clip_id_to_index[clip_id] = index_position
            self.index_to_clip_id[index_position] = clip_id
            
            # Save index periodically
            if self.vector_index.ntotal % 100 == 0:
                await self._save_vector_index()
            
        except Exception as e:
            self.logger.error(f"Failed to add embedding to index: {e}")
    
    async def _save_vector_index(self):
        """Save vector index to disk"""
        if not FAISS_AVAILABLE or self.vector_index is None:
            return
        
        try:
            # Save FAISS index
            faiss.write_index(self.vector_index, str(self.vector_db_path))
            
            # Save mappings
            mappings = {
                'clip_id_to_index': self.clip_id_to_index,
                'index_to_clip_id': self.index_to_clip_id,
                'embedding_dim': self.embedding_dim
            }
            
            mapping_path = self.vector_db_path.with_suffix('.mapping')
            with open(mapping_path, 'wb') as f:
                pickle.dump(mappings, f)
            
            self.logger.debug(f"Saved vector index with {self.vector_index.ntotal} vectors")
            
        except Exception as e:
            self.logger.error(f"Failed to save vector index: {e}")
    
    async def get_clip(self, clip_id: str) -> Optional[ClipData]:
        """Retrieve a clip by ID"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute("""
                    SELECT * FROM clips WHERE clip_id = ?
                """, (clip_id,)) as cursor:
                    row = await cursor.fetchone()
            
            if not row:
                return None
            
            # Parse row data
            clip_data = {
                'clip_id': row[0],
                'prompt': row[1],
                'audio_path': row[2],
                'features': json.loads(row[4]) if row[4] else {},
                'scores': json.loads(row[5]) if row[5] else {},
                'metadata': json.loads(row[6]) if row[6] else {},
                'fitness': row[7] or 0.0,
                'rating': row[8],
                'tags': json.loads(row[9]) if row[9] else [],
                'notes': row[10] or ""
            }
            
            # Load audio data
            if clip_data['audio_path'] and Path(clip_data['audio_path']).exists():
                audio_data = await self._load_audio_file(Path(clip_data['audio_path']))
            else:
                self.logger.debug(f"Audio file not found for clip {clip_id} (path: {clip_data.get('audio_path', 'N/A')})")
                return None
            
            # Load embedding
            embedding = await self._get_embedding_from_index(clip_id)
            if embedding is None:
                self.logger.debug(f"Embedding not found for clip {clip_id}")
                return None
            
            # Create ClipData object
            from ..models.clip_data import GenerationMetadata
            metadata = GenerationMetadata.from_dict(clip_data['metadata'])
            
            clip = ClipData(
                audio_data=audio_data,
                prompt=clip_data['prompt'],
                embedding=embedding,
                features=clip_data['features'],
                metadata=metadata,
                clip_id=clip_data['clip_id'],
                scores=clip_data['scores'],
                fitness=clip_data['fitness'],
                rating=clip_data['rating'],
                tags=clip_data['tags'],
                notes=clip_data['notes'],
                audio_path=clip_data['audio_path']
            )
            
            return clip
            
        except Exception as e:
            self.logger.error(f"Failed to retrieve clip {clip_id}: {e}")
            return None
    
    async def _load_audio_file(self, path: Path) -> np.ndarray:
        """Load audio data from file"""
        try:
            import soundfile as sf
            audio_data, _ = sf.read(str(path))
            return audio_data
        except ImportError:
            try:
                from scipy.io import wavfile
                _, audio_data = wavfile.read(str(path))
                return audio_data.astype(np.float32) / 32767.0
            except ImportError:
                # Last resort: load numpy array
                npy_path = path.with_suffix('.npy')
                if npy_path.exists():
                    return np.load(str(npy_path))
                else:
                    raise FileNotFoundError(f"Could not load audio file: {path}")
    
    async def _get_embedding_from_index(self, clip_id: str) -> Optional[np.ndarray]:
        """Get embedding from vector index"""
        if not FAISS_AVAILABLE or self.vector_index is None:
            return None
        
        try:
            if clip_id not in self.clip_id_to_index:
                return None
            
            index_position = self.clip_id_to_index[clip_id]
            embedding = self.vector_index.reconstruct(index_position)
            return embedding
            
        except Exception as e:
            self.logger.error(f"Failed to get embedding for clip {clip_id}: {e}")
            return None
    
    async def get_latest_clips(self, limit: int = 20) -> List[ClipData]:
        """Get most recently created clips"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute("""
                    SELECT clip_id FROM clips 
                    ORDER BY created_at DESC 
                    LIMIT ?
                """, (limit,)) as cursor:
                    rows = await cursor.fetchall()
            
            clips = []
            for row in rows:
                clip = await self.get_clip(row[0])
                if clip:
                    clips.append(clip)
            
            return clips
            
        except Exception as e:
            self.logger.error(f"Failed to get latest clips: {e}")
            return []
    
    async def get_recent_clips(self, limit: int = 20, days: int = 7) -> List[ClipData]:
        """Get clips from recent days"""
        try:
            cutoff_date = datetime.now() - timedelta(days=days)
            
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute("""
                    SELECT clip_id FROM clips 
                    WHERE created_at >= ?
                    ORDER BY created_at DESC 
                    LIMIT ?
                """, (cutoff_date, limit)) as cursor:
                    rows = await cursor.fetchall()
            
            clips = []
            for row in rows:
                clip = await self.get_clip(row[0])
                if clip:
                    clips.append(clip)
            
            return clips
            
        except Exception as e:
            self.logger.error(f"Failed to get recent clips: {e}")
            return []
    
    async def calculate_novelty_score(self, embedding: np.ndarray, k: int = 10) -> float:
        """Calculate novelty score based on distance to k nearest neighbors"""
        if not FAISS_AVAILABLE or self.vector_index is None or self.vector_index.ntotal == 0:
            return 1.0  # Maximum novelty if no archive
        
        try:
            # Normalize embedding
            normalized_embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            # Search for k nearest neighbors
            k_actual = min(k, self.vector_index.ntotal)
            similarities, indices = self.vector_index.search(
                normalized_embedding.reshape(1, -1).astype(np.float32), 
                k_actual
            )
            
            # Calculate novelty as 1 - max_similarity
            max_similarity = np.max(similarities[0]) if len(similarities[0]) > 0 else 0.0
            novelty = 1.0 - max_similarity
            
            return float(np.clip(novelty, 0.0, 1.0))
            
        except Exception as e:
            self.logger.error(f"Failed to calculate novelty score: {e}")
            return 1.0
    
    async def find_similar_clips(self, embedding: np.ndarray, k: int = 5) -> List[Tuple[str, float]]:
        """Find k most similar clips to given embedding"""
        if not FAISS_AVAILABLE or self.vector_index is None or self.vector_index.ntotal == 0:
            return []
        
        try:
            # Normalize embedding
            normalized_embedding = embedding / (np.linalg.norm(embedding) + 1e-8)
            
            # Search
            k_actual = min(k, self.vector_index.ntotal)
            similarities, indices = self.vector_index.search(
                normalized_embedding.reshape(1, -1).astype(np.float32), 
                k_actual
            )
            
            # Convert to clip IDs
            results = []
            for similarity, index in zip(similarities[0], indices[0]):
                if index in self.index_to_clip_id:
                    clip_id = self.index_to_clip_id[index]
                    results.append((clip_id, float(similarity)))
            
            return results
            
        except Exception as e:
            self.logger.error(f"Failed to find similar clips: {e}")
            return []
    
    async def save_taste_vector(self, taste_vector: np.ndarray) -> bool:
        """Save taste vector"""
        try:
            # Save vector to file
            taste_vector_path = Path("taste_vector.npy")
            np.save(taste_vector_path, taste_vector)
            
            # Create taste profile
            profile = TasteProfile(taste_vector=taste_vector)
            
            # Save to database
            async with aiosqlite.connect(self.db_path) as db:
                # Deactivate old profiles
                await db.execute("UPDATE taste_profiles SET is_active = 0")
                
                # Insert new profile
                await db.execute("""
                    INSERT INTO taste_profiles 
                    (profile_id, taste_vector_path, preferences, created_at, updated_at, is_active)
                    VALUES (?, ?, ?, ?, ?, 1)
                """, (
                    profile.profile_id,
                    str(taste_vector_path),
                    json.dumps(profile.to_dict()),
                    profile.created_at,
                    profile.updated_at
                ))
                await db.commit()
            
            self.logger.info("Saved taste vector")
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to save taste vector: {e}")
            return False
    
    async def load_taste_vector(self) -> Optional[np.ndarray]:
        """Load current taste vector"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute("""
                    SELECT taste_vector_path FROM taste_profiles 
                    WHERE is_active = 1 
                    ORDER BY updated_at DESC 
                    LIMIT 1
                """) as cursor:
                    row = await cursor.fetchone()
            
            if not row:
                return None
            
            taste_vector_path = Path(row[0])
            if taste_vector_path.exists():
                taste_vector = np.load(taste_vector_path)
                self.logger.info("Loaded taste vector")
                return taste_vector
            
            return None
            
        except Exception as e:
            self.logger.error(f"Failed to load taste vector: {e}")
            return None
    
    async def store_generation_summary(self, generation: int, summary: GenerationSummary) -> bool:
        """Store generation summary"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                await db.execute("""
                    INSERT OR REPLACE INTO generation_summaries 
                    (generation, summary_data, created_at)
                    VALUES (?, ?, ?)
                """, (
                    generation,
                    json.dumps(summary.to_dict()),
                    datetime.now()
                ))
                await db.commit()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to store generation summary: {e}")
            return False
    
    async def store_next_prompts(self, prompts: List[str]) -> bool:
        """Store prompts for next generation"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                # Clear old unused prompts
                await db.execute("DELETE FROM next_prompts WHERE used = 0")
                
                # Insert new prompts
                for prompt in prompts:
                    await db.execute("""
                        INSERT INTO next_prompts (prompt, priority, created_at)
                        VALUES (?, 1.0, ?)
                    """, (prompt, datetime.now()))
                
                await db.commit()
            
            return True
            
        except Exception as e:
            self.logger.error(f"Failed to store next prompts: {e}")
            return False
    
    async def get_next_prompts(self) -> List[str]:
        """Get stored prompts for next generation"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute("""
                    SELECT prompt FROM next_prompts 
                    WHERE used = 0 
                    ORDER BY priority DESC, created_at ASC
                """) as cursor:
                    rows = await cursor.fetchall()
                
                # Mark as used
                await db.execute("UPDATE next_prompts SET used = 1 WHERE used = 0")
                await db.commit()
            
            return [row[0] for row in rows]
            
        except Exception as e:
            self.logger.error(f"Failed to get next prompts: {e}")
            return []
    
    async def cleanup(self):
        """Cleanup resources and save data"""
        try:
            # Save vector index
            if self.vector_index is not None:
                await self._save_vector_index()
            
            # Cleanup old files if needed
            await self._cleanup_old_files()
            
            self.logger.info("Archive cleanup complete")
            
        except Exception as e:
            self.logger.error(f"Archive cleanup failed: {e}")
    
    async def _cleanup_old_files(self):
        """Cleanup old files if archive is too large"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute("SELECT COUNT(*) FROM clips") as cursor:
                    total_clips = (await cursor.fetchone())[0]
            
            if total_clips > self.config.max_archive_size:
                # Remove oldest low-fitness clips
                clips_to_remove = total_clips - int(self.config.max_archive_size * self.config.cleanup_threshold)
                
                async with aiosqlite.connect(self.db_path) as db:
                    async with db.execute("""
                        SELECT clip_id, audio_path FROM clips 
                        ORDER BY fitness ASC, created_at ASC 
                        LIMIT ?
                    """, (clips_to_remove,)) as cursor:
                        clips_to_delete = await cursor.fetchall()
                    
                    # Delete files and database entries
                    for clip_id, audio_path in clips_to_delete:
                        # Delete audio file
                        if audio_path and Path(audio_path).exists():
                            Path(audio_path).unlink()
                        
                        # Delete from database
                        await db.execute("DELETE FROM clips WHERE clip_id = ?", (clip_id,))
                        
                        # Remove from vector index mappings
                        if clip_id in self.clip_id_to_index:
                            index_pos = self.clip_id_to_index[clip_id]
                            del self.clip_id_to_index[clip_id]
                            if index_pos in self.index_to_clip_id:
                                del self.index_to_clip_id[index_pos]
                    
                    await db.commit()
                
                self.logger.info(f"Cleaned up {len(clips_to_delete)} old clips")
                
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")

    # Add this method to ArchiveManager class in archive_manager.py

    async def _rebuild_vector_index(self):
        """Rebuild FAISS index from active clips (handles deletions)"""
        if not FAISS_AVAILABLE:
            return
        
        try:
            self.logger.info("Rebuilding vector index...")
            
            # Get all active clip embeddings from database
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute("""
                    SELECT clip_id FROM clips ORDER BY created_at ASC
                """) as cursor:
                    active_clip_ids = [row[0] for row in await cursor.fetchall()]
            
            if not active_clip_ids:
                # No clips, reset everything
                self.vector_index = None
                self.clip_id_to_index.clear()
                self.index_to_clip_id.clear()
                return
            
            # Load embeddings for active clips
            active_embeddings = []
            active_clip_mapping = {}
            
            for clip_id in active_clip_ids:
                clip = await self.get_clip(clip_id)
                if clip and len(clip.embedding) > 0:
                    active_embeddings.append(clip.embedding)
                    active_clip_mapping[len(active_embeddings) - 1] = clip_id
            
            if not active_embeddings:
                self.vector_index = None
                self.clip_id_to_index.clear()
                self.index_to_clip_id.clear()
                return
            
            # Create new index
            embedding_dim = len(active_embeddings[0])
            new_index = faiss.IndexFlatIP(embedding_dim)
            
            # Normalize and add all embeddings
            normalized_embeddings = []
            for emb in active_embeddings:
                normalized = emb / (np.linalg.norm(emb) + 1e-8)
                normalized_embeddings.append(normalized)
            
            embeddings_array = np.array(normalized_embeddings, dtype=np.float32)
            new_index.add(embeddings_array)
            
            # Update mappings
            new_clip_id_to_index = {}
            new_index_to_clip_id = {}
            
            for index, clip_id in active_clip_mapping.items():
                new_clip_id_to_index[clip_id] = index
                new_index_to_clip_id[index] = clip_id
            
            # Replace old index
            self.vector_index = new_index
            self.clip_id_to_index = new_clip_id_to_index
            self.index_to_clip_id = new_index_to_clip_id
            self.embedding_dim = embedding_dim
            
            # Save rebuilt index
            await self._save_vector_index()
            
            self.logger.info(f"Vector index rebuilt with {new_index.ntotal} vectors")
            
        except Exception as e:
            self.logger.error(f"Failed to rebuild vector index: {e}")

    # Update the cleanup method to call rebuild:
    async def _cleanup_old_files(self):
        """Cleanup old files if archive is too large"""
        try:
            async with aiosqlite.connect(self.db_path) as db:
                async with db.execute("SELECT COUNT(*) FROM clips") as cursor:
                    total_clips = (await cursor.fetchone())[0]
            
            if total_clips > self.config.max_archive_size:
                # Remove oldest low-fitness clips
                clips_to_remove = total_clips - int(self.config.max_archive_size * self.config.cleanup_threshold)
                
                async with aiosqlite.connect(self.db_path) as db:
                    async with db.execute("""
                        SELECT clip_id, audio_path FROM clips 
                        ORDER BY fitness ASC, created_at ASC 
                        LIMIT ?
                    """, (clips_to_remove,)) as cursor:
                        clips_to_delete = await cursor.fetchall()
                    
                    # Delete files and database entries
                    for clip_id, audio_path in clips_to_delete:
                        # Delete audio file
                        if audio_path and Path(audio_path).exists():
                            Path(audio_path).unlink()
                        
                        # Delete from database
                        await db.execute("DELETE FROM clips WHERE clip_id = ?", (clip_id,))
                    
                    await db.commit()
                
                # IMPORTANT: Rebuild FAISS index after deletions
                await self._rebuild_vector_index()
                
                self.logger.info(f"Cleaned up {len(clips_to_delete)} old clips and rebuilt index")
                
        except Exception as e:
            self.logger.error(f"Cleanup failed: {e}")