
import argparse
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np


DEFAULT_STOPS: List[float] = [-3, -2, -1, 0, 1, 2, 3]
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

Point = Tuple[float, float]

EXPOSURE_COLORS = [
    (0, 0, 255),
    (255, 0, 0),
    (0, 255, 255),
    (0, 255, 0),
    (255, 0, 0),
]


@dataclass
class BlobCluster:
    center: Point
    members: Dict[int, cv2.KeyPoint]


@dataclass
class BlobSelection:
    cluster_center: Point
    best_img_idx: int
    keypoint: cv2.KeyPoint
    score: float


@dataclass
class FusionConfig:

    sharpness_metric: str
    
    ref_idx: int = 0 
    
    patch_size: int = 32

    # blending
    blending_method: str = "multiband"


class SIFT_image_process:
    def __init__(self, stops: List[float] = None):
        if stops is None:
            stops = DEFAULT_STOPS
        self.stops = stops

    # ==================== Utility Methods ====================
    
    def ensure_directory(self, path: Path) -> None:
        path.mkdir(parents=True, exist_ok=True)

    # ==================== Image I/O Methods ====================
    
    def load_images(self, paths: List[str]) -> List[np.ndarray]:
        imgs = []
        for p in paths:
            img = cv2.imread(p, cv2.IMREAD_COLOR)
            if img is None:
                raise FileNotFoundError(p)
            imgs.append(img)
        return imgs

    def save_image(self, path: str, img: np.ndarray) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(path, img)

    def load_images_from_folder(self, folder_path: str) -> Tuple[List[np.ndarray], List[str]]:
        folder = Path(folder_path)
        if not folder.exists():
            raise FileNotFoundError(f"Folder does not exist: {folder_path}")

        image_paths = sorted(
            [
                str(p)
                for p in folder.iterdir()
                if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
            ]
        )

        if not image_paths:
            raise FileNotFoundError(f"No image files found: {folder_path}")

        images = self.load_images(image_paths)
        return images, image_paths

    def find_all_images(self, root_dir: Path, recursive: bool = True) -> List[Path]:
        image_files = []
        
        if recursive:
            pattern = "**/*"
            for ext in SUPPORTED_EXTENSIONS:
                image_files.extend(root_dir.glob(f"{pattern}{ext}"))
                image_files.extend(root_dir.glob(f"{pattern}{ext.upper()}"))
        else:
            for ext in SUPPORTED_EXTENSIONS:
                image_files.extend(root_dir.glob(f"*{ext}"))
                image_files.extend(root_dir.glob(f"*{ext.upper()}"))
        
        image_files = sorted(set(image_files))
        return image_files

    # ==================== Exposure Generation Methods ====================
    
    def srgb_to_linear(self, img: np.ndarray) -> np.ndarray:
        threshold = 0.04045
        linear = np.where(
            img <= threshold,
            img / 12.92,
            ((img + 0.055) / 1.055) ** 2.4,
        )
        return linear

    def linear_to_srgb(self, img: np.ndarray) -> np.ndarray:
        threshold = 0.0031308
        srgb = np.where(
            img <= threshold,
            img * 12.92,
            1.055 * (np.clip(img, 0.0, 1.0) ** (1 / 2.4)) - 0.055,
        )
        return srgb

    def load_image_for_exposure(self, path: str) -> np.ndarray:
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(path)
        return img.astype(np.float32) / 255.0

    def simulate_exposure_stack(
        self,
        img: np.ndarray,
        exposure_stops: Iterable[float],
    ) -> Tuple[List[np.ndarray], List[float]]:
        exposures: List[np.ndarray] = []
        exposure_times: List[float] = []
        linear = self.srgb_to_linear(img)

        for ev in exposure_stops:
            scale = 2.0 ** ev
            adjusted = np.clip(linear * scale, 0.0, 1.0)
            exposure = self.linear_to_srgb(adjusted)
            exposures.append(exposure)
            exposure_times.append(1.0 / scale if scale != 0 else 1.0)
        return exposures, exposure_times

    def save_exposure_images(self, output_dir: str, images: List[np.ndarray]) -> None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        for idx, img in enumerate(images):
            cv2.imwrite(str(out_path / f"exposure_{idx:02d}.png"), img)

    def generate_exposure_stack(
        self,
        input_path: str,
        exposure_dir: Path,
        stops: Iterable[float] = None,
        overwrite: bool = True,
    ) -> None:
        if stops is None:
            stops = self.stops
        self.ensure_directory(exposure_dir)
        if not overwrite:
            existing = list(exposure_dir.glob("exposure_*.png"))
            if existing:
                print(f"[skip] using existing exposure stack: {exposure_dir}")
                return
        print(f"[step] generating exposure stack: {exposure_dir}")
        img = self.load_image_for_exposure(input_path)
        exposures, exposure_times = self.simulate_exposure_stack(img, stops)
        exposure_uint8 = [np.clip(exp * 255.0, 0, 255).astype(np.uint8) for exp in exposures]
        self.save_exposure_images(str(exposure_dir), exposure_uint8)

    def collect_exposure_paths(self, folder: str, prefix: str = "exposure_", suffix: str = ".png") -> List[str]:
        base = Path(folder)
        if not base.exists():
            raise FileNotFoundError(f"folder not found: {folder}")

        paths = sorted(
            str(p)
            for p in base.iterdir()
            if p.is_file() and p.name.startswith(prefix) and p.suffix.lower() == suffix
        )

        if not paths:
            raise FileNotFoundError(f"{folder} does not contain files matching '{prefix}*{suffix}' pattern")
        return paths

    # ==================== SIFT Detection Methods ====================
    
    def detect_sift_keypoints_and_descriptors(self, img: np.ndarray):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        sift = cv2.SIFT_create()
        kps, desc = sift.detectAndCompute(gray, None)
        return kps, desc

    def detect_sift_batch(self, image_paths: List[str]) -> List[Tuple[List[cv2.KeyPoint], np.ndarray]]:
        images = self.load_images(image_paths)
        results: List[Tuple[List[cv2.KeyPoint], np.ndarray]] = []
        for img in images:
            kps, desc = self.detect_sift_keypoints_and_descriptors(img)
            results.append((kps, desc))
        return results

    def summarize_sift_results(self, image_paths: List[str], sift_results: List[Tuple[List[cv2.KeyPoint], np.ndarray]]) -> None:
        for path, (kps, desc) in zip(image_paths, sift_results):
            desc_shape = desc.shape if desc is not None else None
            print(f"{Path(path).name}: keypoints={len(kps)}, descriptor_shape={desc_shape}")

    def save_sift_visualizations(
        self,
        image_paths: List[str],
        sift_results: List[Tuple[List[cv2.KeyPoint], np.ndarray]],
        output_dir: str,
        include_blobs: bool = True,
    ) -> None:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        blob_keypoints_per_image = None
        if include_blobs:
            images = self.load_images(image_paths)
            detector = self.create_blob_detector()
            blob_keypoints_per_image = self.detect_blobs_in_stack(images, detector)

        for idx, (src_path, (kps, _)) in enumerate(zip(image_paths, sift_results)):
            img = cv2.imread(src_path, cv2.IMREAD_COLOR)
            
            vis = cv2.drawKeypoints(
                img,
                kps,
                None,
                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
            )
            
            if include_blobs and blob_keypoints_per_image is not None:
                blob_kps = blob_keypoints_per_image[idx]
                if len(blob_kps) > 0:
                    vis = cv2.drawKeypoints(
                        vis,
                        blob_kps,
                        None,
                        color=(0, 255, 0),
                        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
                    )
            
            name = Path(src_path).stem + "_sift.png"
            cv2.imwrite(str(out_path / name), vis)

    def run_sift_stage(
        self,
        exposure_paths: List[str],
        sift_dir: Path,
        skip: bool = False,
    ) -> None:
        if skip:
            print("[skip] skipping SIFT visualization stage")
            return
        print(f"[step] extracting and visualizing SIFT: {sift_dir}")
        results = self.detect_sift_batch(exposure_paths)
        self.summarize_sift_results(exposure_paths, results)
        self.ensure_directory(sift_dir)
        self.save_sift_visualizations(exposure_paths, results, str(sift_dir), include_blobs=True)

    # ==================== Blob Detection Methods ====================
    
    def create_blob_detector(
        self,
        params: Optional[cv2.SimpleBlobDetector_Params] = None,
    ) -> cv2.SimpleBlobDetector:
        if params is None:
            params = cv2.SimpleBlobDetector_Params()
            params.filterByArea = True
            params.minArea = 200
            params.maxArea = 500000  
            params.filterByCircularity = False
            params.filterByConvexity = False
            params.filterByInertia = False
            params.filterByColor = False
        return cv2.SimpleBlobDetector_create(params)

    def detect_blobs_in_stack(
        self,
        images: Iterable[np.ndarray],
        detector: Optional[cv2.SimpleBlobDetector] = None,
    ) -> List[List[cv2.KeyPoint]]:
        if detector is None:
            detector = self.create_blob_detector()
        results: List[List[cv2.KeyPoint]] = []
        for img in images:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            kps = detector.detect(gray)
            results.append(kps)
        return results

    def cluster_keypoints(
        self,
        keypoints_per_image: List[List[cv2.KeyPoint]],
        tolerance: float,
    ) -> List[BlobCluster]:
        clusters: List[BlobCluster] = []
        total_keypoints = sum(len(kps) for kps in keypoints_per_image)
        processed = 0
        
        for img_idx, keypoints in enumerate(keypoints_per_image):
            for kp in keypoints:
                pt = kp.pt
                assigned = False
                for cluster in clusters:
                    if np.linalg.norm(np.asarray(cluster.center) - np.asarray(pt)) <= tolerance:
                        cluster.members[img_idx] = kp
                        cluster_center_points = [kp_.pt for kp_ in cluster.members.values()]
                        mean_pt = np.mean(cluster_center_points, axis=0)
                        cluster.center = (float(mean_pt[0]), float(mean_pt[1]))
                        assigned = True
                        break
                if not assigned:
                    clusters.append(
                        BlobCluster(center=(float(pt[0]), float(pt[1])), members={img_idx: kp})
                    )
                processed += 1
                if processed % 100 == 0 or processed == total_keypoints:
                    print(f"[Clustering] Progress: {processed}/{total_keypoints} keypoints, {len(clusters)} clusters", end='\r')
        print(f"\n[Clustering] Complete: {len(clusters)} clusters from {total_keypoints} keypoints")
        return clusters

    # ==================== Patch Processing Methods ====================
    
    def crop_patch(self, img: np.ndarray, center: Point, patch_size: int) -> np.ndarray:
        x, y = center
        x = int(round(x))
        y = int(round(y))
        r = patch_size // 2
        top = max(0, y - r)
        bottom = min(img.shape[0], y + r)
        left = max(0, x - r)
        right = min(img.shape[1], x + r)
        patch = img[top:bottom, left:right]
        if patch.shape[0] != patch_size or patch.shape[1] != patch_size:
            padded = np.zeros((patch_size, patch_size, 3), dtype=np.uint8)
            padded[: patch.shape[0], : patch.shape[1]] = patch
            patch = padded
        return patch

    def paste_patch(self, dst: np.ndarray, src: np.ndarray, center: Point) -> None:
        if src.size == 0:
            return
        x, y = center
        x = int(round(x))
        y = int(round(y))
        h, w = src.shape[:2]
        r_y = h // 2
        r_x = w // 2
        top = max(0, y - r_y)
        left = max(0, x - r_x)
        bottom = min(dst.shape[0], top + h)
        right = min(dst.shape[1], left + w)
        dst[top:bottom, left:right] = src[: bottom - top, : right - left]

    def _normalize_gray(self, gray: np.ndarray) -> np.ndarray:
        mean, stddev = cv2.meanStdDev(gray)
        std = float(stddev[0][0])
        mean_val = float(mean[0][0])
        normalized = (gray - mean_val) / (std + 1e-6)
        return normalized

    def _entropy(self, gray: np.ndarray) -> float:
        hist = cv2.calcHist([gray], [0], None, [32], [0, 256])
        hist = hist.astype(np.float32)
        hist_sum = float(hist.sum())
        if hist_sum <= 0:
            return 0.0
        prob = hist / hist_sum
        prob = np.clip(prob, 1e-8, 1.0)
        return float(-np.sum(prob * np.log(prob)))

    def laplacian_sharpness(self, patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32)
        normalized = self._normalize_gray(gray)
        lap = cv2.Laplacian(normalized, cv2.CV_32F, ksize=3)
        sobelx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
        gradient_energy = np.mean(sobelx**2 + sobely**2)
        lap_var = float(lap.var())
        base_score = lap_var + 0.8 * gradient_energy

        mean_intensity = float(gray.mean())
        brightness_penalty = min(abs(mean_intensity - 128.0) / 128.0, 1.0)
        brightness_weight = max(0.0, 1.0 - 0.2 * brightness_penalty)

        saturated = np.mean((gray <= 5.0) | (gray >= 250.0))
        saturation_weight = max(0.0, 1.0 - 0.4 * saturated)

        entropy_score = self._entropy(gray.astype(np.uint8))
        adjusted = base_score * brightness_weight * saturation_weight + 0.2 * entropy_score
        return float(adjusted * 1.3)

    def gradient_magnitude_sharpness(self, patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32)
        normalized = self._normalize_gray(gray)
        sobelx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        return float(np.mean(gradient_magnitude**2))

    def brenner_sharpness(self, patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff_x = np.diff(gray, axis=1)
        diff_y = np.diff(gray, axis=0)
        brenner_x = np.sum(diff_x**2)
        brenner_y = np.sum(diff_y**2)
        return float((brenner_x + brenner_y) / (patch.shape[0] * patch.shape[1]))

    def tenengrad_sharpness(self, patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32)
        normalized = self._normalize_gray(gray)
        sobelx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
        tenengrad = sobelx**2 + sobely**2
        threshold = np.mean(tenengrad) * 0.7
        tenengrad_filtered = tenengrad[tenengrad > threshold]
        if len(tenengrad_filtered) == 0:
            return float(np.sum(tenengrad**2) * 0.5)
        result = float(np.sum(tenengrad_filtered**2))
        return result * 1.4

    def variance_sharpness(self, patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        return float(np.var(gray))

    def smd_sharpness(self, patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        diff_x = np.diff(gray, axis=1)
        diff_y = np.diff(gray, axis=0)
        smd = np.sum(np.abs(diff_x)) + np.sum(np.abs(diff_y))
        return float(smd / (patch.shape[0] * patch.shape[1]))

    def energy_gradient_sharpness(self, patch: np.ndarray) -> float:
        if patch.size == 0:
            return 0.0
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        gray = gray.astype(np.float32)
        normalized = self._normalize_gray(gray)
        sobelx = cv2.Sobel(normalized, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(normalized, cv2.CV_32F, 0, 1, ksize=3)
        energy = sobelx**2 + sobely**2
        return float(np.sum(energy))

    def compute_sharpness(self, patch: np.ndarray, metric: str) -> float:
        if metric == "laplacian":
            return self.laplacian_sharpness(patch)
        elif metric == "gradient_magnitude":
            return self.gradient_magnitude_sharpness(patch)
        elif metric == "brenner":
            return self.brenner_sharpness(patch)
        elif metric == "tenengrad":
            return self.tenengrad_sharpness(patch)
        elif metric == "variance":
            return self.variance_sharpness(patch)
        elif metric == "smd":
            return self.smd_sharpness(patch)
        elif metric == "energy_gradient":
            return self.energy_gradient_sharpness(patch)
        raise NotImplementedError(f"Unsupported sharpness metric: {metric}. Supported: laplacian, gradient_magnitude, brenner, tenengrad, variance, smd, energy_gradient")

    def normalize_intensity(self, img: np.ndarray, amount: float = 0.35) -> np.ndarray:
        if img.size == 0:
            return img
        img_float = img.astype(np.float32)
        blended = img_float.copy()
        for c in range(img.shape[2]):
            channel = img_float[..., c]
            low = np.percentile(channel, 2.0)
            high = np.percentile(channel, 98.0)
            if high - low < 1e-3:
                continue
            scaled = (channel - low) / (high - low)
            scaled = np.clip(scaled, 0.0, 1.0) * 255.0
            blended[..., c] = (1.0 - amount) * channel + amount * scaled
        return np.clip(blended, 0.0, 255.0).astype(np.uint8)

    def blend_patch(self, dst: np.ndarray, src: np.ndarray, center: Point) -> np.ndarray:
        if src.size == 0:
            return dst

        h, w = src.shape[:2]
        if h < 2 or w < 2:
            self.paste_patch(dst, src, center)
            return dst

        x, y = center
        x = int(round(x))
        y = int(round(y))
        r_y = h // 2
        r_x = w // 2

        top = max(0, y - r_y)
        left = max(0, x - r_x)
        bottom = min(dst.shape[0], top + h)
        right = min(dst.shape[1], left + w)

        src = src[: bottom - top, : right - left]
        if src.size == 0:
            return dst

        mask = np.full((src.shape[0], src.shape[1]), 255, dtype=np.uint8)
        center_x = left + src.shape[1] // 2
        center_y = top + src.shape[0] // 2

        try:
            blended = cv2.seamlessClone(src, dst, mask, (center_x, center_y), cv2.NORMAL_CLONE)
        except cv2.error:
            self.paste_patch(dst, src, (center_x, center_y))
            return dst
        return blended

    # ==================== Blob Selection Methods ====================
    
    def select_best_blobs(
        self,
        images: Sequence[np.ndarray],
        clusters: List[BlobCluster],
        config: FusionConfig,
        scoring_images: Optional[Sequence[np.ndarray]] = None,
    ) -> List[BlobSelection]:
        if scoring_images is None:
            scoring_images = images
        selections: List[BlobSelection] = []
        total_clusters = len(clusters)
        
        for idx, cluster in enumerate(clusters):
            best_idx: Optional[int] = None
            best_score = -np.inf
            best_kp: Optional[cv2.KeyPoint] = None

            for img_idx, kp in cluster.members.items():
                patch = self.crop_patch(scoring_images[img_idx], kp.pt, config.patch_size)
                score = self.compute_sharpness(patch, config.sharpness_metric)
                if score > best_score:
                    best_score = score
                    best_idx = img_idx
                    best_kp = kp

            if best_idx is None or best_kp is None:
                continue
            selections.append(
                BlobSelection(
                    cluster_center=cluster.center,
                    best_img_idx=best_idx,
                    keypoint=best_kp,
                    score=float(best_score),
                )
            )
            if (idx + 1) % 50 == 0 or (idx + 1) == total_clusters:
                print(f"[Selecting] Progress: {idx + 1}/{total_clusters} clusters processed", end='\r')
        print(f"\n[Selecting] Complete: {len(selections)} blobs selected")
        return selections

    def evaluate_patch_quality(self, patch: np.ndarray) -> float:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        
        sobelx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)
        gradient_score = float(np.mean(gradient_magnitude))
        
        mean_intensity = float(gray.mean())
        
        if mean_intensity < 30:
            brightness_penalty = (30 - mean_intensity) / 30.0
            gradient_score *= max(0.1, 1.0 - brightness_penalty * 0.8)
        elif mean_intensity > 220:
            brightness_penalty = (mean_intensity - 220) / 35.0
            gradient_score *= max(0.1, 1.0 - brightness_penalty * 0.8)
        else:
            if 100 <= mean_intensity <= 180:
                gradient_score *= 1.2
        
        variance = float(np.var(gray))
        gradient_score += variance * 0.1
        
        return gradient_score

    def create_optimal_base_image(self, images: Sequence[np.ndarray], grid_cols: int = 20, grid_rows: int = 20) -> np.ndarray:
        if len(images) == 0:
            raise ValueError("No images provided")
        
        h, w = images[0].shape[:2]
        base_cell_width = w // grid_cols
        base_cell_height = h // grid_rows
        
        cell_width = int(base_cell_width * 1.3)
        cell_height = int(base_cell_height * 1.3)
        
        print(f"[Base Selection] Creating optimal base from {len(images)} exposures with {grid_cols}x{grid_rows} grid (cell: {cell_width}x{cell_height}, overlap: 30%)...")
        
        selected_cells = []
        selected_indices = []
        cell_positions = []
        
        total_cells = grid_rows * grid_cols
        processed = 0
        
        for row_idx in range(grid_rows):
            for col_idx in range(grid_cols):
                center_y = int((row_idx + 0.5) * base_cell_height)
                center_x = int((col_idx + 0.5) * base_cell_width)
                
                top = max(0, center_y - cell_height // 2)
                bottom = min(h, center_y + cell_height // 2)
                left = max(0, center_x - cell_width // 2)
                right = min(w, center_x + cell_width // 2)
                
                if row_idx == 0:
                    top = 0
                    bottom = min(h, max(cell_height, int((row_idx + 1) * base_cell_height + cell_height // 2)))
                elif row_idx == grid_rows - 1:
                    bottom = h
                    top = max(0, h - cell_height)
                    if bottom - top < cell_height:
                        top = max(0, h - cell_height)
                
                if col_idx == 0:
                    left = 0
                    right = min(w, max(cell_width, int((col_idx + 1) * base_cell_width + cell_width // 2)))
                elif col_idx == grid_cols - 1:
                    right = w
                    left = max(0, w - cell_width)
                    if right - left < cell_width:
                        left = max(0, w - cell_width)
                
                actual_cell_height = bottom - top
                actual_cell_width = right - left
                
                best_img_idx = 0
                best_score = -np.inf
                for img_idx, img in enumerate(images):
                    cell = img[top:bottom, left:right]
                    score = self.evaluate_patch_quality(cell)
                    
                    if score > best_score:
                        best_score = score
                        best_img_idx = img_idx
                
                selected_cell = images[best_img_idx][top:bottom, left:right].copy()
                selected_cells.append(selected_cell)
                selected_indices.append(best_img_idx)
                cell_positions.append((top, bottom, left, right))
                
                processed += 1
                if processed % 10 == 0 or processed == total_cells:
                    print(f"[Base Selection] Cell {processed}/{total_cells}: selected exposure {best_img_idx} (score: {best_score:.2f})", end='\r')
        
        print(f"\n[Base Selection] Selected {total_cells} cells from exposures")
        
        cell_centers = []
        for row_idx in range(grid_rows):
            for col_idx in range(grid_cols):
                center_y = (row_idx + 0.5) * base_cell_height
                center_x = (col_idx + 0.5) * base_cell_width
                cell_centers.append((center_y, center_x))
        
        base_image = np.zeros((h, w, 3), dtype=np.float32)
        weight_map = np.zeros((h, w), dtype=np.float32)
        
        y_coords, x_coords = np.mgrid[0:h, 0:w].astype(np.float32)
        
        print(f"[Base Selection] Blending cells with distance-based weights...")
        
        influence_radius = np.sqrt((base_cell_height/2)**2 + (base_cell_width/2)**2) * 1.8
        
        for cell_idx, (cell, (top, bottom, left, right)) in enumerate(zip(selected_cells, cell_positions)):
            actual_cell_height = bottom - top
            actual_cell_width = right - left
            
            if cell.shape[0] != actual_cell_height or cell.shape[1] != actual_cell_width:
                cell = cv2.resize(cell, (actual_cell_width, actual_cell_height))
            
            center_y, center_x = cell_centers[cell_idx]
            
            cell_y_coords = y_coords[top:bottom, left:right]
            cell_x_coords = x_coords[top:bottom, left:right]
            
            dist_to_center = np.sqrt((cell_y_coords - center_y)**2 + (cell_x_coords - center_x)**2)
            
            t = np.clip(dist_to_center / influence_radius, 0, 1)
            cell_weights = 1.0 - (3 * t**2 - 2 * t**3)
            
            row_idx = cell_idx // grid_cols
            col_idx = cell_idx % grid_cols
            
            for dr in [-1, 0, 1]:
                for dc in [-1, 0, 1]:
                    if dr == 0 and dc == 0:
                        continue
                    nr = row_idx + dr
                    nc = col_idx + dc
                    if 0 <= nr < grid_rows and 0 <= nc < grid_cols:
                        neighbor_idx = nr * grid_cols + nc
                        n_center_y, n_center_x = cell_centers[neighbor_idx]
                        
                        dist_to_neighbor = np.sqrt((cell_y_coords - n_center_y)**2 + (cell_x_coords - n_center_x)**2)
                        
                        t_neighbor = np.clip(dist_to_neighbor / influence_radius, 0, 1)
                        neighbor_weight = 1.0 - (3 * t_neighbor**2 - 2 * t_neighbor**3)
                        
                        closer_mask = dist_to_neighbor < dist_to_center
                        blend_factor = np.clip(1.0 - (dist_to_center - dist_to_neighbor) / influence_radius, 0, 1)
                        blend_factor = (3 * blend_factor**2 - 2 * blend_factor**3)
                        cell_weights = np.where(closer_mask, 
                                               cell_weights * (1.0 - blend_factor * 0.5),
                                               cell_weights)
            
            cell_weights = np.maximum(cell_weights, 0.01)
            
            cell_float = cell.astype(np.float32)
            for c in range(3):
                base_image[top:bottom, left:right, c] += cell_float[:, :, c] * cell_weights
            weight_map[top:bottom, left:right] += cell_weights
        
        min_weight = 0.1
        mask_low_weight = weight_map < min_weight
        
        if np.any(mask_low_weight):
            print(f"[Base Selection] Filling {np.sum(mask_low_weight)} pixels with low weight...")
            y_low, x_low = np.where(mask_low_weight)
            
            centers_array = np.array(cell_centers)
            
            for py, px in zip(y_low, x_low):
                pixel_pos = np.array([py, px])
                distances = np.sqrt(np.sum((centers_array - pixel_pos)**2, axis=1))
                nearest_cell_idx = np.argmin(distances)
                
                t, b, l, r = cell_positions[nearest_cell_idx]
                
                if t <= py < b and l <= px < r:
                    cell = selected_cells[nearest_cell_idx]
                    if cell.shape[0] != (b - t) or cell.shape[1] != (r - l):
                        cell = cv2.resize(cell, (r - l, b - t))
                    local_y = py - t
                    local_x = px - l
                    if 0 <= local_y < cell.shape[0] and 0 <= local_x < cell.shape[1]:
                        weight = min_weight
                        for c in range(3):
                            base_image[py, px, c] += cell[local_y, local_x, c] * weight
                        weight_map[py, px] += weight
                else:
                    cell = selected_cells[nearest_cell_idx]
                    local_y = max(0, min(cell.shape[0] - 1, py - t))
                    local_x = max(0, min(cell.shape[1] - 1, px - l))
                    weight = min_weight
                    for c in range(3):
                        base_image[py, px, c] += cell[local_y, local_x, c] * weight
                    weight_map[py, px] += weight
        
        bottom_row_weights = weight_map[h-1, :]
        if np.any(bottom_row_weights < min_weight):
            print(f"[Base Selection] Fixing bottom row ({np.sum(bottom_row_weights < min_weight)} pixels)...")
            x_bottom = np.where(bottom_row_weights < min_weight)[0]
            for px in x_bottom:
                last_row_cells = [i for i in range((grid_rows-1)*grid_cols, total_cells)]
                distances = [np.sqrt((h-1 - cell_centers[i][0])**2 + (px - cell_centers[i][1])**2) 
                            for i in last_row_cells]
                nearest_idx = last_row_cells[np.argmin(distances)]
                t, b, l, r = cell_positions[nearest_idx]
                cell = selected_cells[nearest_idx]
                if cell.shape[0] != (b - t) or cell.shape[1] != (r - l):
                    cell = cv2.resize(cell, (r - l, b - t))
                local_y = min(cell.shape[0] - 1, h-1 - t)
                local_x = min(cell.shape[1] - 1, px - l) if l <= px < r else cell.shape[1] // 2
                local_x = max(0, min(cell.shape[1] - 1, local_x))
                weight = min_weight
                for c in range(3):
                    base_image[h-1, px, c] += cell[local_y, local_x, c] * weight
                weight_map[h-1, px] += weight
        
        right_col_weights = weight_map[:, w-1]
        if np.any(right_col_weights < min_weight):
            print(f"[Base Selection] Fixing right column ({np.sum(right_col_weights < min_weight)} pixels)...")
            y_right = np.where(right_col_weights < min_weight)[0]
            for py in y_right:
                last_col_cells = [i for i in range(grid_cols-1, total_cells, grid_cols)]
                distances = [np.sqrt((py - cell_centers[i][0])**2 + (w-1 - cell_centers[i][1])**2) 
                            for i in last_col_cells]
                nearest_idx = last_col_cells[np.argmin(distances)]
                t, b, l, r = cell_positions[nearest_idx]
                cell = selected_cells[nearest_idx]
                if cell.shape[0] != (b - t) or cell.shape[1] != (r - l):
                    cell = cv2.resize(cell, (r - l, b - t))
                local_y = min(cell.shape[0] - 1, py - t) if t <= py < b else cell.shape[0] // 2
                local_y = max(0, min(cell.shape[0] - 1, local_y))
                local_x = min(cell.shape[1] - 1, w-1 - l)
                weight = min_weight
                for c in range(3):
                    base_image[py, w-1, c] += cell[local_y, local_x, c] * weight
                weight_map[py, w-1] += weight
        
        weight_map = np.maximum(weight_map, 1e-6)
        for c in range(3):
            base_image[:, :, c] /= weight_map
        
        base_image = np.clip(base_image, 0, 255).astype(np.uint8)
        
        print(f"[Base Selection] Optimal base image created with seamless blending")
        return base_image

    def select_best_base_image(self, images: Sequence[np.ndarray]) -> int:
        best_idx = 0
        best_score = -np.inf
        
        for idx, img in enumerate(images):
            score = self.evaluate_patch_quality(img)
            
            if score > best_score:
                best_score = score
                best_idx = idx
        
        return best_idx

    def compose_selected_blobs(
        self,
        images: Sequence[np.ndarray],
        selections: List[BlobSelection],
        base_index: int,
        patch_size: int,
    ) -> np.ndarray:
        composed = images[base_index].copy()
        total_selections = len(selections)
        
        for idx, sel in enumerate(selections):
            patch = self.crop_patch(images[sel.best_img_idx], sel.keypoint.pt, patch_size)
            composed = self.blend_patch(composed, patch, sel.keypoint.pt)
            if (idx + 1) % 50 == 0 or (idx + 1) == total_selections:
                print(f"[Composing] Progress: {idx + 1}/{total_selections} patches blended", end='\r')
        print(f"\n[Composing] Complete: {total_selections} patches blended")
        return self.normalize_intensity(composed)

    def choose_sharpest_blob(
        self,
        images: List[np.ndarray],
        kp_list: List[Point],
        config: FusionConfig,
    ) -> Tuple[int, float]:
        best_img_idx = -1
        best_score = -np.inf
        for i, img in enumerate(images):
            patch = self.crop_patch(img, kp_list[i], config.patch_size)
            score = self.compute_sharpness(patch, config.sharpness_metric)
            if score > best_score:
                best_score = score
                best_img_idx = i
        return best_img_idx, float(best_score)

    # ==================== Visualization Methods ====================
    
    def color_for_index(self, index: int) -> tuple[int, int, int]:
        if index < len(EXPOSURE_COLORS):
            return EXPOSURE_COLORS[index]
        return EXPOSURE_COLORS[-1]

    def draw_selection_overlay(
        self,
        base: np.ndarray,
        selections: List[BlobSelection],
    ) -> np.ndarray:
        overlay = base.copy()
        for idx, sel in enumerate(selections):
            x, y = map(int, sel.keypoint.pt)
            color = self.color_for_index(sel.best_img_idx)
            radius = max(3, int(sel.keypoint.size / 2)) if hasattr(sel.keypoint, 'size') and sel.keypoint.size > 0 else 6
            cv2.circle(overlay, (x, y), radius, color, 2, cv2.LINE_AA)
            cv2.putText(
                overlay,
                str(idx),
                (x + radius + 2, y - radius - 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )
        return overlay

    def summarize_selections(self, selections: List[BlobSelection], image_paths: List[str]) -> None:
        for idx, sel in enumerate(selections):
            name = Path(image_paths[sel.best_img_idx]).name
            x, y = sel.cluster_center
            color = self.color_for_index(sel.best_img_idx)
            print(
                f"[{idx:03d}] center=({x:.1f}, {y:.1f}) "
                f"best_image={name} score={sel.score:.2f} "
                f"color={color}"
            )

    # ==================== Pipeline Methods ====================
    
    def run_blob_selection_stage(
        self,
        exposure_paths: List[str],
        output_dir: Path,
        patch_size: int = 32,
        ref_idx: int = None,
        tolerance: float = 5.0,
        save_overlay: bool = True,
    ) -> None:
        print(f"[step] selecting and composing blobs: {output_dir}")
        images = self.load_images(exposure_paths)
        
        base_image = None
        if ref_idx is None:
            print(f"[info] Creating optimal base image from exposure grid...")
            base_image = self.create_optimal_base_image(images, grid_cols=20, grid_rows=20)
            ref_idx = len(images)
            print(f"[info] Using optimal composite base image")
        else:
            print(f"[info] Using specified base image index {ref_idx} (exposure: {exposure_paths[ref_idx]})")
        detector = self.create_blob_detector()
        keypoints = self.detect_blobs_in_stack(images, detector)
        total_keypoints = sum(len(kps) for kps in keypoints)
        print(f"[info] Total blobs detected: {total_keypoints}")
        clusters = self.cluster_keypoints(keypoints, tolerance)
        print(f"[info] Clustered into {len(clusters)} clusters")
        
        self.ensure_directory(output_dir)
        
        print(f"\n[Laplacian] Selecting blobs using Laplacian metric...")
        config_laplacian = FusionConfig(sharpness_metric="laplacian", patch_size=patch_size, ref_idx=ref_idx)
        selections_laplacian = self.select_best_blobs(images, clusters, config_laplacian)
        print(f"[Laplacian] Selected {len(selections_laplacian)} best blobs")

        if not selections_laplacian:
            raise RuntimeError("No blobs selected. Please adjust tolerance or detector parameters.")

        print(f"[Laplacian] Composing {len(selections_laplacian)} blobs into final image...")
        base_for_composition = base_image if base_image is not None else images[config_laplacian.ref_idx]
        images_for_composition = list(images) + [base_for_composition]
        base_idx_for_composition = len(images)
        
        composed_laplacian = self.compose_selected_blobs(
            images_for_composition,
            selections_laplacian,
            base_index=base_idx_for_composition,
            patch_size=config_laplacian.patch_size,
        )
        composed_path_laplacian = output_dir / "selected_blobs_Laplacian.png"
        cv2.imwrite(str(composed_path_laplacian), composed_laplacian)
        print(f"[done] saving Laplacian image: {composed_path_laplacian}")

        if save_overlay:
            overlay_base = base_image if base_image is not None else images[config_laplacian.ref_idx]
            overlay_laplacian = self.draw_selection_overlay(overlay_base, selections_laplacian)
            overlay_path_laplacian = output_dir / "selected_blobs_overlay_Laplacian.png"
            cv2.imwrite(str(overlay_path_laplacian), overlay_laplacian)
            print(f"[done] saving Laplacian overlay: {overlay_path_laplacian}")

        self.summarize_selections(selections_laplacian, exposure_paths)

        print(f"\n[Tenengrad] Selecting blobs using Tenengrad metric...")
        config_tenengrad = FusionConfig(sharpness_metric="tenengrad", patch_size=patch_size, ref_idx=ref_idx)
        selections_tenengrad = self.select_best_blobs(images, clusters, config_tenengrad)
        print(f"[Tenengrad] Selected {len(selections_tenengrad)} best blobs")

        if not selections_tenengrad:
            raise RuntimeError("No blobs selected with Tenengrad. Please adjust tolerance or detector parameters.")

        print(f"[Tenengrad] Composing {len(selections_tenengrad)} blobs into final image...")
        base_for_composition = base_image if base_image is not None else images[config_tenengrad.ref_idx]
        images_for_composition = list(images) + [base_for_composition]
        base_idx_for_composition = len(images)
        
        composed_tenengrad = self.compose_selected_blobs(
            images_for_composition,
            selections_tenengrad,
            base_index=base_idx_for_composition,
            patch_size=config_tenengrad.patch_size,
        )
        composed_path_tenengrad = output_dir / "selected_blobs_Tenengrad.png"
        cv2.imwrite(str(composed_path_tenengrad), composed_tenengrad)
        print(f"[done] saving Tenengrad image: {composed_path_tenengrad}")

        if save_overlay:
            overlay_base = base_image if base_image is not None else images[config_tenengrad.ref_idx]
            overlay_tenengrad = self.draw_selection_overlay(overlay_base, selections_tenengrad)
            overlay_path_tenengrad = output_dir / "selected_blobs_overlay_Tenengrad.png"
            cv2.imwrite(str(overlay_path_tenengrad), overlay_tenengrad)
            print(f"[done] saving Tenengrad overlay: {overlay_path_tenengrad}")

        self.summarize_selections(selections_tenengrad, exposure_paths)

    def run_full_pipeline(
        self,
        input_path: str,
        work_dir: Path,
        reuse_exposures: bool = False,
        skip_sift: bool = False,
        skip_overlay: bool = False,
        patch_size: int = 32,
        ref_idx: int = None,
        tolerance: float = 5.0,
    ) -> None:
        exposure_dir = work_dir / "exposures"
        sift_dir = work_dir / "sift_outputs"
        blob_dir = work_dir / "best_blobs"

        print(f"[config] EV stops: {self.stops}")

        self.generate_exposure_stack(
            input_path=input_path,
            exposure_dir=exposure_dir,
            stops=self.stops,
            overwrite=not reuse_exposures,
        )

        exposure_paths = self.collect_exposure_paths(str(exposure_dir))
        self.run_sift_stage(exposure_paths, sift_dir, skip=skip_sift)
        self.run_blob_selection_stage(
            exposure_paths,
            blob_dir,
            patch_size=patch_size,
            ref_idx=ref_idx,
            tolerance=tolerance,
            save_overlay=not skip_overlay,
        )

    # ==================== Batch Processing Methods ====================
    
    def create_unique_prefix(self, image_path: Path, input_root_dir: Path) -> str:
        stem = image_path.stem
        
        try:
            if image_path.is_relative_to(input_root_dir):
                rel_path = image_path.relative_to(input_root_dir)
            else:
                rel_path = Path(stem)
        except (ValueError, AttributeError):
            rel_path = Path(stem)
        
        safe_parts = []
        for part in rel_path.parts:
            safe_part = part.replace(" ", "_").replace("\\", "_").replace("/", "_")
            safe_part = safe_part.replace(":", "_").replace("*", "_").replace("?", "_")
            safe_part = safe_part.replace('"', "_").replace("<", "_").replace(">", "_").replace("|", "_")
            safe_parts.append(safe_part)
        
        prefix = "_".join(safe_parts)
        return prefix

    def process_single_image(
        self,
        image_path: Path,
        input_root_dir: Path,
        processing_dir: Path,
        final_output_dir: Path,
        stops: List[float],
        reuse_exposures: bool,
        skip_sift: bool,
        skip_overlay: bool,
        patch_size: int,
        ref_idx: int,
        tolerance: float,
    ) -> bool:
        try:
            prefix = self.create_unique_prefix(image_path, input_root_dir)
            
            exposure_dir = processing_dir / f"{prefix}_exposures"
            sift_dir = processing_dir / f"{prefix}_sift_outputs"
            blob_dir = processing_dir / f"{prefix}_best_blobs"
            
            print(f"\n{'='*80}")
            print(f"[Processing] {image_path}")
            print(f"[Processing Directory] {processing_dir}")
            print(f"[Final Output Directory] {final_output_dir}")
            print(f"[Prefix] {prefix}")
            print(f"{'='*80}")
            
            self.stops = stops
            self.generate_exposure_stack(
                input_path=str(image_path),
                exposure_dir=exposure_dir,
                stops=stops,
                overwrite=not reuse_exposures,
            )
            
            exposure_paths = self.collect_exposure_paths(str(exposure_dir))
            self.run_sift_stage(exposure_paths, sift_dir, skip=skip_sift)
            
            self.run_blob_selection_stage(
                exposure_paths,
                blob_dir,
                patch_size=patch_size,
                ref_idx=ref_idx,
                tolerance=tolerance,
                save_overlay=not skip_overlay,
            )
            
            self.ensure_directory(final_output_dir)
            
            final_result_path_laplacian = blob_dir / "selected_blobs_Laplacian.png"
            if final_result_path_laplacian.exists():
                final_output_path_laplacian = final_output_dir / f"{prefix}_selected_blobs_Laplacian.png"
                shutil.copy2(final_result_path_laplacian, final_output_path_laplacian)
                print(f"[Done] Final Laplacian result saved: {final_output_path_laplacian}")
            
            final_result_path_tenengrad = blob_dir / "selected_blobs_Tenengrad.png"
            if final_result_path_tenengrad.exists():
                final_output_path_tenengrad = final_output_dir / f"{prefix}_selected_blobs_Tenengrad.png"
                shutil.copy2(final_result_path_tenengrad, final_output_path_tenengrad)
                print(f"[Done] Final Tenengrad result saved: {final_output_path_tenengrad}")
            
            print(f"[Done] {image_path} -> Processing: {processing_dir}, Final: {final_output_dir}")
            return True
            
        except Exception as e:
            print(f"[Error] Error occurred while processing {image_path}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return False

    def create_output_filename(self, image_path: Path, root_dir: Path, output_dir: Path) -> Path:
        try:
            if image_path.is_relative_to(root_dir):
                rel_path = image_path.relative_to(root_dir)
            else:
                rel_path = image_path.name
        except (ValueError, AttributeError):
            rel_path = image_path.name
        
        output_path = output_dir / rel_path
        output_path = output_path.with_suffix("_sift.png")
        
        return output_path

    def process_single_image_sift(
        self,
        image_path: Path,
        root_dir: Path,
        output_dir: Path,
    ) -> Tuple[bool, int]:
        try:
            img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if img is None:
                print(f"[Warning] Cannot load image: {image_path}", file=sys.stderr)
                return False, 0
            
            kps, desc = self.detect_sift_keypoints_and_descriptors(img)
            
            vis = cv2.drawKeypoints(
                img,
                kps,
                None,
                flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
            )
            
            output_path = self.create_output_filename(image_path, root_dir, output_dir)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(output_path), vis)
            
            return True, len(kps)
            
        except Exception as e:
            print(f"[Error] Error processing {image_path}: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            return False, 0

