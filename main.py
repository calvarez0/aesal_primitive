#!/usr/bin/env python3
"""
ASAL for Music - Main Runner
Evolutionary music generation system inspired by the ASAL paper
"""

import argparse
import asyncio
import logging
from pathlib import Path
from datetime import datetime

from src.core.system import MusicEvolutionSystem
from src.config.settings import SystemConfig

def setup_logging():
    """Setup logging configuration"""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"music_evolution_{timestamp}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )

async def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description="ASAL Music Evolution System")
    parser.add_argument("--mode", choices=["onboard", "nightly", "review", "continuous"], 
                       default="onboard", help="System mode")
    parser.add_argument("--config", type=str, help="Config file path")
    parser.add_argument("--output-dir", type=str, default="output", help="Output directory")
    parser.add_argument("--batch-size", type=int, default=50, help="Generation batch size")
    parser.add_argument("--duration", type=int, default=30, help="Clip duration in seconds")
    parser.add_argument("--synthetic-only", action="store_true", help="Use only synthetic generator for testing")
    
    args = parser.parse_args()
    
    setup_logging()
    logger = logging.getLogger(__name__)
    
    # Load configuration
    config = SystemConfig()
    if args.config:
        config.load_from_file(args.config)
    
    # Override with command line args
    config.generation.batch_size = args.batch_size
    config.generation.clip_duration = args.duration
    config.output_dir = Path(args.output_dir)
    
    # Create system
    system = MusicEvolutionSystem(config)
    
    try:
        # Initialize with synthetic-only mode if requested
        await system.initialize(synthetic_only=args.synthetic_only)
        if args.mode == "onboard":
            logger.info("Starting taste onboarding...")
            await system.onboard_taste()
            
        elif args.mode == "nightly":
            logger.info("Starting nightly evolution cycle...")
            await system.run_nightly_cycle()
            
        elif args.mode == "review":
            logger.info("Starting morning review...")
            await system.morning_review()
            
        elif args.mode == "continuous":
            logger.info("Starting continuous evolution...")
            await system.run_continuous()
            
    except KeyboardInterrupt:
        logger.info("Shutting down gracefully...")
    except Exception as e:
        logger.error(f"System error: {e}", exc_info=True)
        raise
    finally:
        await system.cleanup()

if __name__ == "__main__":
    asyncio.run(main())