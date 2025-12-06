import argparse
from pathlib import Path
from typing import List

'''
to run this file, run the following command:
   python Project\run_full_pipeline.py Project\dataset\training\GT_IMAGES\a3857-IMG_0030.jpg --work-dir pipeline_results_a3857-IMG_0030
'''
from sift_image_processor import SIFT_image_process, DEFAULT_STOPS


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single command pipeline: exposure simulation -> SIFT -> blob selection"
    )
    parser.add_argument("input", help="Input LDR image path")
    parser.add_argument(
        "--work-dir",
        default="pipeline_output",
        help="Root directory to save intermediate results",
    )
    parser.add_argument(
        "--reuse-exposures",
        action="store_true",
        help="If exposure_*.png already exists, reuse it",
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
    work_dir = Path(args.work_dir)

    pipeline = SIFT_image_process()
    pipeline.run_full_pipeline(
        input_path=args.input,
        work_dir=work_dir,
        reuse_exposures=args.reuse_exposures,
        skip_sift=args.skip_sift,
        skip_overlay=args.skip_overlay,
        patch_size=args.patch_size,
        ref_idx=args.ref_idx,
        tolerance=args.tolerance,
    )


if __name__ == "__main__":
    main()

