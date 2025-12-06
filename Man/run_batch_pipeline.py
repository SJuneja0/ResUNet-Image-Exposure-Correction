"""
    python Project\run_batch_pipeline.py Project\dataset\SID_testing
    python Project\run_batch_pipeline.py Project\dataset\SID_testing --output-dir Result_Laplacian
"""
import argparse
import shutil
import sys
from pathlib import Path
from typing import List

from sift_image_processor import SIFT_image_process, DEFAULT_STOPS, SUPPORTED_EXTENSIONS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch processing: recursively process all image files in the specified folder."
    )
    parser.add_argument(
        "input_dir",
        type=str,
        help="Root directory path containing images to process",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="Result_Laplacian",
        help="Base output directory to save results (default: Result_Laplacian)",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Do not recursively search subdirectories (search current folder only)",
    )
    parser.add_argument(
        "--reuse-exposures",
        action="store_true",
        help="Reuse existing exposure_*.png files if they exist",
    )
    parser.add_argument(
        "--skip-sift",
        action="store_true",
        help="Skip SIFT extraction/visualization stage",
    )
    parser.add_argument(
        "--skip-overlay",
        action="store_true",
        help="Do not save final overlay image",
    )
    parser.add_argument(
        "--patch-size",
        type=int,
        default=32,
        help="Patch size for blob selection",
    )
    parser.add_argument(
        "--ref-idx",
        type=int,
        default=None,
        help="Index of the final composition reference image (None = auto-select based on gradient)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=5.0,
        help="Blob clustering distance tolerance",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        print(f"[Error] Input directory does not exist: {input_dir}", file=sys.stderr)
        sys.exit(1)
    
    if not input_dir.is_dir():
        print(f"[Error] Input path is not a directory: {input_dir}", file=sys.stderr)
        sys.exit(1)
    
    # Processing directory: inside input_dir
    processing_dir = input_dir / "Processing_images_Laplacian"
    pipeline = SIFT_image_process()
    pipeline.ensure_directory(processing_dir)
    
    # Final output directory: for final results only
    final_output_dir = Path(args.output_dir)
    pipeline.ensure_directory(final_output_dir)
    
    print(f"[Searching] Searching for image files in {input_dir}...")
    image_files = pipeline.find_all_images(input_dir, recursive=not args.no_recursive)
    
    if not image_files:
        print(f"[Warning] No image files found: {input_dir}")
        print(f"Supported extensions: {', '.join(SUPPORTED_EXTENSIONS)}")
        sys.exit(1)
    
    print(f"[Found] Found {len(image_files)} image files.")
    print(f"[Processing Directory] {processing_dir}")
    print(f"[Final Output Directory] {final_output_dir}")
    
    stops = DEFAULT_STOPS
    print(f"[Config] EV stops: {stops}")
    
    success_count = 0
    fail_count = 0
    
    for i, image_path in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing...")
        
        pipeline = SIFT_image_process(stops=stops)
        success = pipeline.process_single_image(
            image_path=image_path,
            input_root_dir=input_dir,
            processing_dir=processing_dir,
            final_output_dir=final_output_dir,
            stops=stops,
            reuse_exposures=args.reuse_exposures,
            skip_sift=args.skip_sift,
            skip_overlay=args.skip_overlay,
            patch_size=args.patch_size,
            ref_idx=args.ref_idx,
            tolerance=args.tolerance,
        )
        
        if success:
            success_count += 1
        else:
            fail_count += 1
    
    print(f"\n{'='*80}")
    print(f"[Done] Batch processing completed")
    print(f"  Success: {success_count} files")
    print(f"  Failed: {fail_count} files")
    print(f"  Total: {len(image_files)} files")
    print(f"[Processing Directory] {processing_dir}")
    print(f"[Final Output Directory] {final_output_dir}")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()

