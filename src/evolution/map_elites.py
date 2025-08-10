"""
MAP-Elites Implementation for Music Evolution
Based on the ASAL paper's illumination approach
"""

import logging
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from dataclasses import dataclass
from collections import defaultdict

from ..config.settings import AnalysisConfig, GenerationConfig
from ..models.clip_data import ClipData

@dataclass
class Cell:
    """Represents a cell in the MAP-Elites grid"""
    clip: Optional[ClipData] = None
    fitness: float = -float('inf')
    coordinates: Tuple[int, int] = (0, 0)
    occupied: bool = False

class MAPElites:
    """MAP-Elites algorithm for maintaining diverse archive of musical clips"""
    
    def __init__(self, analysis_config: AnalysisConfig, generation_config: GenerationConfig):
        self.analysis_config = analysis_config
        self.generation_config = generation_config
        self.logger = logging.getLogger(__name__)
        
        # Grid configuration
        self.dimensions = analysis_config.grid_dimensions  # e.g., ("energy", "brightness")
        self.grid_size = analysis_config.grid_size  # e.g., (10, 10)
        
        # Initialize grid
        self.grid: Dict[Tuple[int, int], Cell] = {}
        self._initialize_grid()
        
        # Dynamic range tracking for normalization
        self.feature_ranges: Dict[str, Dict[str, float]] = {}
        for dim in self.dimensions:
            self.feature_ranges[dim] = {
                'min': float('inf'),
                'max': float('-inf'),
                'count': 0
            }
        
        # Statistics
        self.generation_count = 0
        self.total_clips_processed = 0
        self.cells_filled = 0
        
    def _initialize_grid(self):
        """Initialize empty MAP-Elites grid"""
        for i in range(self.grid_size[0]):
            for j in range(self.grid_size[1]):
                coordinates = (i, j)
                self.grid[coordinates] = Cell(coordinates=coordinates)
        
        self.logger.info(f"Initialized MAP-Elites grid with dimensions {self.grid_size}")
    
    async def update_archive(self, clips: List[ClipData]) -> List[ClipData]:
        """Update archive with new clips and return elite clips"""
        elite_clips = []
        
        for clip in clips:
            # Calculate grid coordinates for this clip
            coordinates = self._calculate_coordinates(clip)
            
            if coordinates is None:
                self.logger.warning(f"Could not calculate coordinates for clip: {clip.prompt}")
                continue
            
            # Get fitness score
            fitness = self._calculate_fitness(clip)
            clip.fitness = fitness
            
            # Check if this clip should be placed in the grid
            cell = self.grid[coordinates]
            
            if not cell.occupied or fitness > cell.fitness:
                # Place clip in cell (either empty or better than current)
                if not cell.occupied:
                    self.cells_filled += 1
                
                cell.clip = clip
                cell.fitness = fitness
                cell.occupied = True
                
                elite_clips.append(clip)
                
                self.logger.debug(f"Placed clip in cell {coordinates} with fitness {fitness:.3f}")
        
        self.generation_count += 1
        self.total_clips_processed += len(clips)
        
        self.logger.info(f"Archive update complete. {self.cells_filled}/{len(self.grid)} cells filled")
        
        return elite_clips
    
    def _calculate_coordinates(self, clip: ClipData) -> Optional[Tuple[int, int]]:
        """Calculate grid coordinates for a clip based on its features"""
        try:
            features = clip.features
            
            # Extract feature values for each dimension
            coords = []
            
            for dim_name in self.dimensions:
                value = self._extract_feature_value(features, dim_name)
                if value is None:
                    return None
                
                # Normalize to grid coordinates
                coord = self._normalize_to_grid_coordinate(value, dim_name)
                coords.append(coord)
            
            return tuple(coords)
            
        except Exception as e:
            self.logger.error(f"Coordinate calculation failed: {e}")
            return None
    
    def _extract_feature_value(self, features: Dict[str, Any], feature_name: str) -> Optional[float]:
        """Extract feature value by name with fallback strategies"""
        
        # Direct feature lookup
        if feature_name in features:
            return float(features[feature_name])
        
        # Feature mapping and fallbacks
        feature_mappings = {
            'energy': ['energy', 'rms_energy', 'loudness', 'dynamic_range'],
            'brightness': ['brightness', 'spectral_centroid', 'normalized_spectral_centroid'],
            'tempo': ['tempo', 'essentia_bpm'],
            'harmonic_complexity': ['harmonic_ratio', 'chroma_energy', 'key_strength'],
            'rhythm_strength': ['percussive_ratio', 'rhythm_consistency', 'beat_confidence'],
            'spectral_complexity': ['spectral_bandwidth', 'spectral_rolloff', 'mfcc_0']
        }
        
        if feature_name in feature_mappings:
            for candidate in feature_mappings[feature_name]:
                if candidate in features:
                    return float(features[candidate])
        
        # If no direct mapping, try to compute derived features
        derived_value = self._compute_derived_feature(features, feature_name)
        if derived_value is not None:
            return derived_value
        
        self.logger.warning(f"Could not extract feature '{feature_name}' from clip features")
        return None
    
    def _compute_derived_feature(self, features: Dict[str, Any], feature_name: str) -> Optional[float]:
        """Compute derived features from existing features"""
        
        if feature_name == 'energy' and 'rms_energy' in features:
            # Convert RMS energy to log scale
            return np.log10(features['rms_energy'] + 1e-8)
        
        elif feature_name == 'brightness' and 'spectral_centroid' in features:
            # Normalize spectral centroid (assume 44.1kHz sample rate)
            return features['spectral_centroid'] / 22050.0
        
        elif feature_name == 'complexity':
            # Combine multiple features for complexity measure
            complexity_features = ['spectral_bandwidth', 'zero_crossing_rate', 'dynamic_complexity']
            values = [features.get(f, 0) for f in complexity_features]
            if any(v != 0 for v in values):
                return np.mean(values)
        
        elif feature_name == 'swing' and 'rhythm_regularity' in features:
            # Invert rhythm regularity to get swing (less regular = more swing)
            return 1.0 - features['rhythm_regularity']
        
        return None
    
    def _normalize_to_grid_coordinate(self, value: float, feature_name: str) -> int:
        """Normalize feature value to grid coordinate using dynamic ranges"""
        
        # Update dynamic range for this feature
        if feature_name in self.feature_ranges:
            range_info = self.feature_ranges[feature_name]
            range_info['min'] = min(range_info['min'], value)
            range_info['max'] = max(range_info['max'], value)
            range_info['count'] += 1
            
            # Use dynamic range if we have enough samples
            if range_info['count'] >= 10 and range_info['max'] > range_info['min']:
                min_val = range_info['min']
                max_val = range_info['max']
                # Add 10% padding to avoid edge effects
                padding = (max_val - min_val) * 0.1
                min_val -= padding
                max_val += padding
            else:
                # Fallback to static ranges for initial samples
                min_val, max_val = self._get_fallback_range(feature_name)
        else:
            # Fallback for unknown features
            min_val, max_val = self._get_fallback_range(feature_name)
        
        # Normalize value to [0, 1]
        if max_val <= min_val:
            normalized = 0.5  # Default to middle if no range
        else:
            normalized = (value - min_val) / (max_val - min_val)
            normalized = np.clip(normalized, 0.0, 1.0)
        
        # Map to grid coordinates
        grid_size = self.grid_size[0] if feature_name == self.dimensions[0] else self.grid_size[1]
        coordinate = int(normalized * (grid_size - 1))
        
        return coordinate
    
    def _get_fallback_range(self, feature_name: str) -> Tuple[float, float]:
        """Get fallback ranges for features during early generations"""
        fallback_ranges = {
            'energy': (-6.0, 0.0),  # Log RMS energy range
            'brightness': (0.0, 1.0),  # Normalized spectral centroid
            'tempo': (60.0, 180.0),  # BPM range
            'harmonic_complexity': (0.0, 1.0),
            'rhythm_strength': (0.0, 1.0),
            'spectral_complexity': (0.0, 1.0),
            'swing': (0.0, 1.0),
            'complexity': (0.0, 1.0)
        }
        
        return fallback_ranges.get(feature_name, (0.0, 1.0))
    
    def get_archive_stats(self) -> Dict[str, Any]:
        """Get comprehensive archive statistics"""
        occupied_cells = sum(1 for cell in self.grid.values() if cell.occupied)
        
        if occupied_cells == 0:
            return {
                'generation_count': self.generation_count,
                'total_clips_processed': self.total_clips_processed,
                'cells_filled': 0,
                'coverage': 0.0,
                'feature_ranges': self.feature_ranges
            }
        
        # Collect fitness scores
        fitnesses = [cell.fitness for cell in self.grid.values() if cell.occupied]
        
        return {
            'generation_count': self.generation_count,
            'total_clips_processed': self.total_clips_processed,
            'cells_filled': occupied_cells,
            'coverage': occupied_cells / len(self.grid),
            'average_fitness': float(np.mean(fitnesses)),
            'max_fitness': float(np.max(fitnesses)),
            'feature_ranges': self.feature_ranges,
            'grid_size': self.grid_size,
            'dimensions': self.dimensions
        }
    
    def _calculate_fitness(self, clip: ClipData) -> float:
        """Calculate fitness score for a clip"""
        if not hasattr(clip, 'scores') or not clip.scores:
            # Fallback fitness calculation
            return self._calculate_basic_fitness(clip)
        
        # Use combined score if available
        if 'combined' in clip.scores:
            return clip.scores['combined']
        
        # Calculate weighted fitness from available scores
        weights = {
            'taste': self.generation_config.taste_weight,
            'novelty': self.generation_config.novelty_weight,
            'quality': self.generation_config.quality_weight
        }
        
        fitness = 0.0
        total_weight = 0.0
        
        for score_name, weight in weights.items():
            if score_name in clip.scores:
                fitness += weight * clip.scores[score_name]
                total_weight += weight
        
        if total_weight > 0:
            return fitness / total_weight
        else:
            return self._calculate_basic_fitness(clip)
    
    def _calculate_basic_fitness(self, clip: ClipData) -> float:
        """Basic fitness calculation from features only"""
        features = clip.features
        fitness = 0.0
        
        # Basic quality checks
        if 'dynamic_range' in features:
            # Reward good dynamic range
            dr = features['dynamic_range']
            if dr > 6:  # Good dynamic range
                fitness += 0.3
        
        if 'rhythm_consistency' in features:
            # Reward rhythmic consistency
            fitness += features['rhythm_consistency'] * 0.3
        
        if 'rms_energy' in features:
            # Avoid clips that are too quiet or too loud
            energy = features['rms_energy']
            if 0.1 < energy < 0.8:
                fitness += 0.2
        
        # Tempo preference (avoid extreme tempos)
        if 'tempo' in features:
            tempo = features['tempo']
            if 60 <= tempo <= 180:
                fitness += 0.2
        
        return min(fitness, 1.0)
    
    def get_archive_statistics(self) -> Dict[str, Any]:
        """Get statistics about the current archive"""
        stats = {
            'total_cells': len(self.grid),
            'filled_cells': self.cells_filled,
            'fill_percentage': (self.cells_filled / len(self.grid)) * 100,
            'generation_count': self.generation_count,
            'total_clips_processed': self.total_clips_processed,
            'average_fitness': 0.0,
            'best_fitness': -float('inf'),
            'fitness_distribution': defaultdict(int)
        }
        
        filled_cells = [cell for cell in self.grid.values() if cell.occupied]
        
        if filled_cells:
            fitnesses = [cell.fitness for cell in filled_cells]
            stats['average_fitness'] = np.mean(fitnesses)
            stats['best_fitness'] = np.max(fitnesses)
            
            # Fitness distribution (binned)
            bins = np.linspace(0, 1, 11)  # 10 bins from 0 to 1
            hist, _ = np.histogram(fitnesses, bins=bins)
            for i, count in enumerate(hist):
                stats['fitness_distribution'][f'bin_{i}'] = int(count)
        
        return stats
    
    def get_best_clips(self, n: int = 10) -> List[ClipData]:
        """Get the n best clips from the archive"""
        filled_cells = [cell for cell in self.grid.values() if cell.occupied]
        
        if not filled_cells:
            return []
        
        # Sort by fitness
        sorted_cells = sorted(filled_cells, key=lambda c: c.fitness, reverse=True)
        
        return [cell.clip for cell in sorted_cells[:n]]
    
    def get_diverse_clips(self, n: int = 10) -> List[ClipData]:
        """Get diverse clips spread across the grid"""
        filled_cells = [cell for cell in self.grid.values() if cell.occupied]
        
        if not filled_cells:
            return []
        
        if len(filled_cells) <= n:
            return [cell.clip for cell in filled_cells]
        
        # Sample clips to maximize diversity across grid
        selected_clips = []
        used_coordinates = set()
        
        # Sort by fitness first
        sorted_cells = sorted(filled_cells, key=lambda c: c.fitness, reverse=True)
        
        for cell in sorted_cells:
            if len(selected_clips) >= n:
                break
            
            # Check if this region is already represented
            coord = cell.coordinates
            nearby_used = any(
                abs(coord[0] - used[0]) <= 1 and abs(coord[1] - used[1]) <= 1
                for used in used_coordinates
            )
            
            if not nearby_used:
                selected_clips.append(cell.clip)
                used_coordinates.add(coord)
        
        # Fill remaining slots with best unused clips
        while len(selected_clips) < n and len(selected_clips) < len(filled_cells):
            for cell in sorted_cells:
                if cell.clip not in selected_clips:
                    selected_clips.append(cell.clip)
                    break
        
        return selected_clips
    
    def get_grid_visualization_data(self) -> Dict[str, Any]:
        """Get data for visualizing the grid"""
        grid_data = {
            'dimensions': self.dimensions,
            'grid_size': self.grid_size,
            'cells': []
        }
        
        for coordinates, cell in self.grid.items():
            cell_data = {
                'coordinates': coordinates,
                'occupied': cell.occupied,
                'fitness': cell.fitness if cell.occupied else None
            }
            
            if cell.occupied and cell.clip:
                cell_data.update({
                    'prompt': cell.clip.prompt,
                    'features': {k: v for k, v in cell.clip.features.items() 
                               if isinstance(v, (int, float))},
                    'scores': cell.clip.scores if hasattr(cell.clip, 'scores') else {}
                })
            
            grid_data['cells'].append(cell_data)
        
        return grid_data
    
    def export_archive(self) -> List[Dict[str, Any]]:
        """Export all clips in archive for external use"""
        archive_data = []
        
        for cell in self.grid.values():
            if cell.occupied and cell.clip:
                clip_data = {
                    'prompt': cell.clip.prompt,
                    'grid_coordinates': cell.coordinates,
                    'fitness': cell.fitness,
                    'features': cell.clip.features,
                    'scores': getattr(cell.clip, 'scores', {}),
                    'metadata': {
                        'generation': cell.clip.metadata.generation,
                        'creation_time': cell.clip.metadata.creation_time.isoformat(),
                        'parent_prompts': cell.clip.metadata.parent_prompts
                    }
                }
                archive_data.append(clip_data)
        
        return archive_data