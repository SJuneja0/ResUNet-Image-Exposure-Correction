import sys
import os
from pathlib import Path
from typing import Union
import numpy as np
import cv2

script_dir = Path(__file__).parent.absolute()
if str(script_dir) not in sys.path:
    sys.path.insert(0, str(script_dir))

from sift_image_processor import SIFT_image_process, FusionConfig, DEFAULT_STOPS


def process_sift_image(
    input_image: Union[str, np.ndarray],
    patch_size: int = 32,
    tolerance: float = 5.0,
    ref_idx: int = None,
    stops: list = None,
    return_laplacian: bool = True
) -> np.ndarray:
    if stops is None:
        stops = DEFAULT_STOPS
    processor = SIFT_image_process(stops=stops)
    
    if isinstance(input_image, str):
        img = cv2.imread(input_image)
        if img is None:
            raise ValueError(f"Cannot load image from: {input_image}")
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    elif isinstance(input_image, np.ndarray):
        img = input_image.copy()
        if len(img.shape) == 3 and img.shape[2] == 3:
            pass
        else:
            raise ValueError("Input numpy array must be (H, W, 3) shape")
    else:
        raise ValueError("input_image must be str (path) or numpy.ndarray")
    
    img_float = img.astype(np.float32) / 255.0
    
    print("[Step 1] Generating exposure stack...")
    exposures, _ = processor.simulate_exposure_stack(img_float, stops)
    
    exposure_images = []
    for exp in exposures:
        exp_uint8 = np.clip(exp * 255.0, 0, 255).astype(np.uint8)
        exp_bgr = cv2.cvtColor(exp_uint8, cv2.COLOR_RGB2BGR)
        exposure_images.append(exp_bgr)
    
    print("[Step 2] Creating optimal base image...")
    base_image = processor.create_optimal_base_image(
        exposure_images,
        grid_cols=20,
        grid_rows=20
    )
    
    print("[Step 3] Detecting blobs...")
    detector = processor.create_blob_detector()
    keypoints = processor.detect_blobs_in_stack(exposure_images, detector)
    total_keypoints = sum(len(kps) for kps in keypoints)
    print(f"[Info] Total blobs detected: {total_keypoints}")
    
    print("[Step 4] Clustering keypoints...")
    clusters = processor.cluster_keypoints(keypoints, tolerance)
    print(f"[Info] Clustered into {len(clusters)} clusters")
    
    if return_laplacian:
        print("[Step 5] Selecting blobs using Laplacian metric...")
        config = FusionConfig(sharpness_metric="laplacian", patch_size=patch_size, ref_idx=ref_idx)
    else:
        print("[Step 5] Selecting blobs using Tenengrad metric...")
        config = FusionConfig(sharpness_metric="tenengrad", patch_size=patch_size, ref_idx=ref_idx)
    
    if ref_idx is None:
        config.ref_idx = len(exposure_images)
    
    selections = processor.select_best_blobs(exposure_images, clusters, config)
    print(f"[Info] Selected {len(selections)} best blobs")
    
    if not selections:
        raise RuntimeError("No blobs selected. Please adjust tolerance or detector parameters.")
    
    print("[Step 6] Composing final image...")
    base_for_composition = base_image if base_image is not None else exposure_images[config.ref_idx]
    images_for_composition = list(exposure_images) + [base_for_composition]
    base_idx_for_composition = len(exposure_images)
    
    result = processor.compose_selected_blobs(
        images_for_composition,
        selections,
        base_index=base_idx_for_composition,
        patch_size=patch_size,
    )
    
    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    
    print("[Done] Image processing completed")
    return result_rgb


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Process image using SIFT-based multi-exposure fusion")
    parser.add_argument("input_image", type=str, help="Path to input image")
    parser.add_argument("--output", type=str, default=None, help="Path to save output image (optional)")
    parser.add_argument("--patch-size", type=int, default=32, help="Patch size for blob selection")
    parser.add_argument("--tolerance", type=float, default=5.0, help="Blob clustering distance tolerance")
    parser.add_argument("--tenengrad", action="store_true", help="Use Tenengrad metric instead of Laplacian")
    
    args = parser.parse_args()
    
    result = process_sift_image(
        input_image=args.input_image,
        patch_size=args.patch_size,
        tolerance=args.tolerance,
        return_laplacian=not args.tenengrad
    )
    
    if args.output:
        output_path = args.output
    else:
        input_path = Path(args.input_image)
        output_path = input_path.parent / f"{input_path.stem}_sift_result{input_path.suffix}"
    
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(output_path), result_bgr)
    print(f"[Saved] Result saved to: {output_path}")
