"""
Command-line interface for traditional counterfactuals package.
"""

import argparse
import logging
import sys
from pathlib import Path

from .utils.batch_processor import run_batch, run_single


def setup_logging(verbose: bool = False):
    """Setup logging configuration."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Generate counterfactual explanations for object detection models"
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Single image processing
    single_parser = subparsers.add_parser('single', help='Process a single image')
    single_parser.add_argument('image_path', help='Path to input image')
    single_parser.add_argument('model_type', choices=['yolo', 'fasterrcnn'], 
                               help='Type of model')
    single_parser.add_argument('model_path', help='Path to model file')
    single_parser.add_argument('--perturbation', choices=['mask', 'blur', 'noise'], 
                              default='blur', help='Type of perturbation')
    single_parser.add_argument('--output-dir', help='Output directory')
    single_parser.add_argument('--target-idx', type=int, default=0, 
                              help='Target detection index')
    single_parser.add_argument('--confidence', type=float, default=0.5, 
                              help='Confidence threshold')
    
    # Batch processing
    batch_parser = subparsers.add_parser('batch', help='Process multiple images')
    batch_parser.add_argument('input_dir', help='Directory containing input images')
    batch_parser.add_argument('model_type', choices=['yolo', 'fasterrcnn'], 
                             help='Type of model')
    batch_parser.add_argument('model_path', help='Path to model file')
    batch_parser.add_argument('--perturbation', choices=['mask', 'blur', 'noise'], 
                              default='blur', help='Type of perturbation')
    batch_parser.add_argument('--target-idx', type=int, default=0, 
                              help='Target detection index')
    batch_parser.add_argument('--confidence', type=float, default=0.45, 
                              help='Confidence threshold')
    
    # Common arguments
    parser.add_argument('--verbose', '-v', action='store_true', 
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        sys.exit(1)
    
    setup_logging(args.verbose)
    
    try:
        if args.command == 'single':
            result = run_single(
                image_path=args.image_path,
                model_type=args.model_type,
                model_path=args.model_path,
                perturbation=args.perturbation,
                output_dir=args.output_dir,
                target_detection_idx=args.target_idx,
                confidence_threshold=args.confidence,
            )
            
            if result['success']:
                print(f"✅ Success! Flip successful: {result['flip_successful']}")
                print(f"Superpixels used: {result['superpixels_used']}")
                print(f"Results saved to: {result['side_by_side_path']}")
            else:
                print(f"❌ Failed: {result.get('message', 'Unknown error')}")
                sys.exit(1)
                
        elif args.command == 'batch':
            results = run_batch(
                input_dir=args.input_dir,
                model_type=args.model_type,
                model_path=args.model_path,
                perturbation=args.perturbation,
                target_detection_idx=args.target_idx,
                confidence_threshold=args.confidence,
            )
            
            successful = sum(1 for r in results if r['success'])
            total = len(results)
            print(f"✅ Batch processing complete: {successful}/{total} images processed successfully")
            
    except Exception as e:
        logging.error(f"Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()
