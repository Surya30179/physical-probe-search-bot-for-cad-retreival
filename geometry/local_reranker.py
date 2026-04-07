"""
Maximum-Accuracy Local Structural Re-ranker for Sketch-to-CAD Matching.

Uses the most advanced computer vision techniques for sketch-based image retrieval:

1. Chamfer Distance — THE gold-standard for sketch-based retrieval 
2. Distance Transform Matching — smooth spatial comparison
3. Multi-Contour Shape Matching — handles complex multi-part CAD drawings
4. HOG (Histogram of Oriented Gradients) — edge orientation patterns
5. Fourier Descriptors — frequency-domain shape signatures
6. SSIM — pixel-level structural comparison
7. ORB Keypoint Matching — local feature correspondence
8. Oriented Edge Histogram — directional edge distribution
9. Multi-Scale Chamfer — scale-invariant matching

All methods operate on edge-domain images (both sketch and CAD → edges → compare)
to completely eliminate the domain gap.
"""
import cv2
import numpy as np
import os
from PIL import Image
from skimage.metrics import structural_similarity as ssim

from geometry.silhouette import (
    extract_silhouette, extract_edges, center_crop,
    normalize_rotation
)

# ====================== CANONICAL SIZE ======================
MATCH_SIZE = 256


# ====================== PREPROCESSING ======================

def _load_and_preprocess_sketch(sketch_bytes):
    """Load sketch from bytes → extract both silhouette and edge maps."""
    nparr = np.frombuffer(sketch_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    if img is None:
        return None, None

    sil = extract_silhouette(img)
    sil = normalize_rotation(sil)
    sil = center_crop(sil, MATCH_SIZE)

    edges = extract_edges(img)
    edges = center_crop(edges, MATCH_SIZE)

    return sil, edges


def _load_and_preprocess_cad(image_path):
    """Load a CAD image → extract both silhouette and edge maps."""
    img = cv2.imread(image_path)
    if img is None:
        return None, None

    sil = extract_silhouette(img)
    sil = normalize_rotation(sil)
    sil = center_crop(sil, MATCH_SIZE)

    edges = extract_edges(img)
    edges = center_crop(edges, MATCH_SIZE)

    return sil, edges


# ====================== SCORING METHODS ======================

def compute_chamfer_distance_score(sketch_sil, cad_sil):
    """
    Chamfer Distance — the gold standard for sketch-based image retrieval.
    Measures the average distance from each edge pixel in the sketch to
    the nearest edge pixel in the CAD image, and vice versa.
    Uses distance transforms for O(n) computation.
    Returns score in [0, 1] (higher = more similar).
    """
    try:
        # Distance transforms: each pixel = distance to nearest edge pixel
        if np.count_nonzero(sketch_sil) == 0 or np.count_nonzero(cad_sil) == 0:
            return 0.0

        # Distance from each pixel to nearest sketch edge
        dt_sketch = cv2.distanceTransform(cv2.bitwise_not(sketch_sil), cv2.DIST_L2, 5)
        # Distance from each pixel to nearest CAD edge
        dt_cad = cv2.distanceTransform(cv2.bitwise_not(cad_sil), cv2.DIST_L2, 5)

        # Forward Chamfer: avg distance from sketch edges to nearest CAD edge
        sketch_points = sketch_sil > 0
        if np.any(sketch_points):
            forward = np.mean(dt_cad[sketch_points])
        else:
            forward = MATCH_SIZE  # max possible

        # Backward Chamfer: avg distance from CAD edges to nearest sketch edge
        cad_points = cad_sil > 0
        if np.any(cad_points):
            backward = np.mean(dt_sketch[cad_points])
        else:
            backward = MATCH_SIZE

        # Symmetric Chamfer distance (average of both directions)
        chamfer = (forward + backward) / 2.0

        # Convert distance to [0,1] similarity score
        # Normalize by image diagonal, then exponential decay
        max_dist = MATCH_SIZE * 0.15  # expect good matches within 15% of image size
        score = np.exp(-chamfer / max_dist)
        return float(max(0.0, min(1.0, score)))
    except Exception as e:
        print(f"Chamfer error: {e}")
        return 0.0


def compute_distance_transform_correlation(sketch_sil, cad_sil):
    """
    Distance Transform Correlation — compares the spatial structure
    of distance fields. Unlike Chamfer (which only looks at edge pixels),
    this compares the full spatial extent.
    Returns score in [0, 1].
    """
    try:
        if np.count_nonzero(sketch_sil) == 0 or np.count_nonzero(cad_sil) == 0:
            return 0.0

        dt_sketch = cv2.distanceTransform(cv2.bitwise_not(sketch_sil), cv2.DIST_L2, 5)
        dt_cad = cv2.distanceTransform(cv2.bitwise_not(cad_sil), cv2.DIST_L2, 5)

        # Normalize distance transforms
        sk_max = dt_sketch.max()
        cd_max = dt_cad.max()
        if sk_max > 0:
            dt_sketch = dt_sketch / sk_max
        if cd_max > 0:
            dt_cad = dt_cad / cd_max

        # Pearson correlation between distance fields
        sk_flat = dt_sketch.flatten()
        cd_flat = dt_cad.flatten()

        sk_mean = sk_flat.mean()
        cd_mean = cd_flat.mean()
        sk_std = sk_flat.std()
        cd_std = cd_flat.std()

        if sk_std < 1e-6 or cd_std < 1e-6:
            return 0.0

        correlation = np.mean((sk_flat - sk_mean) * (cd_flat - cd_mean)) / (sk_std * cd_std)
        # Map from [-1, 1] to [0, 1]
        score = (correlation + 1.0) / 2.0
        return float(max(0.0, min(1.0, score)))
    except Exception as e:
        print(f"DT correlation error: {e}")
        return 0.0


def compute_multi_contour_match_score(sketch_sil, cad_sil):
    """
    Multi-contour shape matching — matches ALL significant contours,
    not just the largest. Critical for CAD drawings with multiple parts.
    Uses multiple Hu moment methods for robustness.
    Returns score in [0, 1].
    """
    try:
        sk_contours, _ = cv2.findContours(sketch_sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cad_contours, _ = cv2.findContours(cad_sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        if not sk_contours or not cad_contours:
            return 0.0

        # Filter out tiny noise contours (< 1% of image area)
        min_area = (MATCH_SIZE * MATCH_SIZE) * 0.01
        sk_contours = [c for c in sk_contours if cv2.contourArea(c) > min_area]
        cad_contours = [c for c in cad_contours if cv2.contourArea(c) > min_area]

        if not sk_contours or not cad_contours:
            return 0.0

        # Sort by area (largest first)
        sk_contours.sort(key=cv2.contourArea, reverse=True)
        cad_contours.sort(key=cv2.contourArea, reverse=True)

        # Match each sketch contour to its best CAD contour
        total_score = 0.0
        total_weight = 0.0

        for sk_cnt in sk_contours[:5]:  # Top 5 sketch contours
            sk_area = cv2.contourArea(sk_cnt)
            weight = sk_area  # Weight by area (larger contours matter more)

            best_match = 0.0
            for cad_cnt in cad_contours[:8]:  # Compare against top 8 CAD contours
                # Try all 3 Hu moment methods and take best
                d1 = cv2.matchShapes(sk_cnt, cad_cnt, cv2.CONTOURS_MATCH_I1, 0)
                d2 = cv2.matchShapes(sk_cnt, cad_cnt, cv2.CONTOURS_MATCH_I2, 0)
                d3 = cv2.matchShapes(sk_cnt, cad_cnt, cv2.CONTOURS_MATCH_I3, 0)

                s1 = np.exp(-d1 * 1.5)
                s2 = np.exp(-d2 * 0.5)
                s3 = np.exp(-d3 * 0.3)

                match_score = max(s1, s2, s3)
                best_match = max(best_match, match_score)

            total_score += weight * best_match
            total_weight += weight

        if total_weight < 1e-6:
            return 0.0

        return float(max(0.0, min(1.0, total_score / total_weight)))
    except Exception as e:
        print(f"Multi-contour error: {e}")
        return 0.0


def compute_hog_similarity(sketch_edges, cad_edges):
    """
    HOG similarity with enhanced parameters for engineering drawings.
    Returns score in [0, 1].
    """
    try:
        win_size = (MATCH_SIZE, MATCH_SIZE)
        block_size = (32, 32)
        block_stride = (16, 16)
        cell_size = (16, 16)
        n_bins = 16  # More bins for finer discrimination

        hog = cv2.HOGDescriptor(win_size, block_size, block_stride, cell_size, n_bins)

        sk = cv2.resize(sketch_edges, win_size)
        cd = cv2.resize(cad_edges, win_size)

        sk_desc = hog.compute(sk).flatten()
        cd_desc = hog.compute(cd).flatten()

        sk_norm = np.linalg.norm(sk_desc)
        cd_norm = np.linalg.norm(cd_desc)

        if sk_norm < 1e-6 or cd_norm < 1e-6:
            return 0.0

        score = float(np.dot(sk_desc / sk_norm, cd_desc / cd_norm))
        return max(0.0, min(1.0, score))
    except Exception as e:
        print(f"HOG error: {e}")
        return 0.0


def compute_ssim_score(sketch_edges, cad_edges):
    """SSIM on edge maps. Returns [0, 1]."""
    try:
        if sketch_edges.shape != cad_edges.shape:
            cad_edges = cv2.resize(cad_edges, (sketch_edges.shape[1], sketch_edges.shape[0]))
        score, _ = ssim(sketch_edges, cad_edges, full=True, win_size=7)
        return float(max(0.0, score))
    except Exception as e:
        print(f"SSIM error: {e}")
        return 0.0


def compute_fourier_descriptor_similarity(sketch_sil, cad_sil, n_descriptors=48):
    """
    Fourier Descriptors — frequency-domain shape signature.
    Invariant to translation, rotation, and scale.
    Returns score in [0, 1].
    """
    try:
        def _get_fourier_descriptors(binary_img, n_desc):
            contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            if not contours:
                return np.zeros(n_desc, dtype="float32")

            cnt = max(contours, key=cv2.contourArea)

            # Resample to fixed 256 points for stable comparison
            n_points = 256
            if len(cnt) < 4:
                return np.zeros(n_desc, dtype="float32")
            indices = np.linspace(0, len(cnt) - 1, n_points).astype(int)
            resampled = cnt[indices].reshape(-1, 2)

            z = resampled[:, 0].astype(float) + 1j * resampled[:, 1].astype(float)
            fft = np.fft.fft(z)
            fft[0] = 0  # Remove translation
            magnitudes = np.abs(fft)

            if magnitudes[1] > 1e-6:
                magnitudes = magnitudes / magnitudes[1]  # Scale invariance

            if len(magnitudes) >= n_desc + 1:
                return magnitudes[1:n_desc + 1].astype("float32")
            else:
                result = np.zeros(n_desc, dtype="float32")
                available = min(len(magnitudes) - 1, n_desc)
                result[:available] = magnitudes[1:available + 1]
                return result

        sk_fd = _get_fourier_descriptors(sketch_sil, n_descriptors)
        cad_fd = _get_fourier_descriptors(cad_sil, n_descriptors)

        sk_norm = np.linalg.norm(sk_fd)
        cad_norm = np.linalg.norm(cad_fd)

        if sk_norm < 1e-6 or cad_norm < 1e-6:
            return 0.0

        cosine = float(np.dot(sk_fd / sk_norm, cad_fd / cad_norm))
        return max(0.0, min(1.0, cosine))
    except Exception as e:
        print(f"Fourier error: {e}")
        return 0.0


def compute_orb_match_score(sketch_edges, cad_edges):
    """
    ORB (Oriented FAST and Rotated BRIEF) keypoint matching.
    Finds local feature correspondences between sketch and CAD.
    Returns score in [0, 1].
    """
    try:
        orb = cv2.ORB_create(nfeatures=500, scoreType=cv2.ORB_HARRIS_SCORE)

        kp1, des1 = orb.detectAndCompute(sketch_edges, None)
        kp2, des2 = orb.detectAndCompute(cad_edges, None)

        if des1 is None or des2 is None or len(kp1) < 2 or len(kp2) < 2:
            return 0.0

        # Brute-force matching with Hamming distance + ratio test
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)

        # Lowe's ratio test — keep only good, distinctive matches
        good_matches = []
        for m_pair in matches:
            if len(m_pair) == 2:
                m, n = m_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)

        # Score = fraction of query keypoints with good matches
        max_possible = min(len(kp1), len(kp2))
        if max_possible == 0:
            return 0.0

        score = len(good_matches) / max_possible
        return float(max(0.0, min(1.0, score)))
    except Exception as e:
        print(f"ORB error: {e}")
        return 0.0


def compute_edge_histogram_similarity(sketch_edges, cad_edges, n_regions=4, n_bins=8):
    """
    Oriented Edge Histogram — divides image into regions and compares
    the edge orientation histograms. Similar to the MPEG-7 Edge Histogram
    Descriptor used in SBIR (Sketch-Based Image Retrieval).
    Returns score in [0, 1].
    """
    try:
        def _compute_edge_histogram(edges, n_reg, n_b):
            h, w = edges.shape
            rh, rw = h // n_reg, w // n_reg
            histograms = []

            for ry in range(n_reg):
                for rx in range(n_reg):
                    region = edges[ry*rh:(ry+1)*rh, rx*rw:(rx+1)*rw]

                    # Compute gradients for orientation
                    gx = cv2.Sobel(region, cv2.CV_64F, 1, 0, ksize=3)
                    gy = cv2.Sobel(region, cv2.CV_64F, 0, 1, ksize=3)
                    magnitude = np.sqrt(gx**2 + gy**2)
                    angle = np.arctan2(gy, gx) * 180.0 / np.pi  # [-180, 180]
                    angle = (angle + 180.0) % 360.0  # [0, 360]

                    # Weighted histogram of orientations
                    hist, _ = np.histogram(angle, bins=n_b, range=(0, 360), 
                                          weights=magnitude)

                    # Normalize
                    hist_sum = hist.sum()
                    if hist_sum > 0:
                        hist = hist / hist_sum

                    histograms.extend(hist)

            return np.array(histograms, dtype="float32")

        sk_hist = _compute_edge_histogram(sketch_edges, n_regions, n_bins)
        cd_hist = _compute_edge_histogram(cad_edges, n_regions, n_bins)

        # Histogram intersection (robust similarity metric)
        intersection = np.minimum(sk_hist, cd_hist).sum()
        max_val = max(sk_hist.sum(), cd_hist.sum())

        if max_val < 1e-6:
            return 0.0

        score = intersection / max_val
        return float(max(0.0, min(1.0, score)))
    except Exception as e:
        print(f"Edge histogram error: {e}")
        return 0.0


def compute_multiscale_chamfer(sketch_sil, cad_sil):
    """
    Multi-scale Chamfer distance — tries multiple scales and takes the best.
    Handles zoom differences between sketch and CAD.
    Returns score in [0, 1].
    """
    try:
        scales = [0.65, 0.8, 1.0, 1.2, 1.4]
        best_score = 0.0

        for scale in scales:
            new_size = int(MATCH_SIZE * scale)
            sk_scaled = cv2.resize(sketch_sil, (new_size, new_size))

            # Fit into MATCH_SIZE canvas
            if new_size > MATCH_SIZE:
                offset = (new_size - MATCH_SIZE) // 2
                sk_scaled = sk_scaled[offset:offset+MATCH_SIZE, offset:offset+MATCH_SIZE]
            else:
                canvas = np.zeros((MATCH_SIZE, MATCH_SIZE), dtype=np.uint8)
                pad = (MATCH_SIZE - new_size) // 2
                canvas[pad:pad+new_size, pad:pad+new_size] = sk_scaled
                sk_scaled = canvas

            score = compute_chamfer_distance_score(sk_scaled, cad_sil)
            best_score = max(best_score, score)

        return best_score
    except Exception as e:
        print(f"Multi-scale chamfer error: {e}")
        return 0.0


def compute_edge_iou(sketch_sil, cad_sil):
    """Edge IoU with dilation tolerance. Returns [0, 1]."""
    try:
        if sketch_sil.shape != cad_sil.shape:
            cad_sil = cv2.resize(cad_sil, (sketch_sil.shape[1], sketch_sil.shape[0]))

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        sk_d = cv2.dilate(sketch_sil, kernel, iterations=2)
        cd_d = cv2.dilate(cad_sil, kernel, iterations=2)

        intersection = np.logical_and(sk_d > 0, cd_d > 0).sum()
        union = np.logical_or(sk_d > 0, cd_d > 0).sum()

        if union == 0:
            return 0.0
        return float(intersection / union)
    except Exception as e:
        print(f"Edge IoU error: {e}")
        return 0.0


# ====================== MAIN RE-RANKER ======================

# Weights tuned for maximum accuracy on engineering sketch → CAD retrieval
# Chamfer and DT correlation get the highest weights because they are
# the most discriminative for this task in academic SBIR literature.
WEIGHTS = {
    "chamfer":       0.20,   # Gold-standard SBIR metric
    "dt_corr":       0.15,   # Spatial structure comparison
    "contour":       0.15,   # Multi-contour shape matching
    "hog":           0.12,   # Edge orientation patterns
    "fourier":       0.10,   # Frequency-domain shape
    "ssim":          0.08,   # Pixel structural similarity
    "orb":           0.05,   # Keypoint feature matches
    "edge_hist":     0.05,   # Regional edge orientations
    "multiscale":    0.05,   # Scale-invariant chamfer
    "edge_iou":      0.05,   # Edge overlap
}


def rerank_locally(sketch_bytes, candidate_image_paths):
    """
    Re-rank ALL candidates using the full suite of structural matching.
    
    Args:
        sketch_bytes: Raw bytes of the sketch image
        candidate_image_paths: List of (index, image_path, clip_score) tuples

    Returns:
        List of (index, final_score) sorted by score descending, or None if failed.
    """
    try:
        sketch_sil, sketch_edges = _load_and_preprocess_sketch(sketch_bytes)
        if sketch_sil is None:
            print("LOCAL RERANKER: Failed to preprocess sketch")
            return None

        # Check if sketch has actual content
        sketch_has_content = np.count_nonzero(sketch_sil) > 100

        valid = [(idx, p, s) for idx, p, s in candidate_image_paths if p and os.path.exists(p)]
        if not valid:
            return None

        results = []
        
        for idx, img_path, clip_score in valid:
            cad_sil, cad_edges = _load_and_preprocess_cad(img_path)
            if cad_sil is None:
                results.append((idx, clip_score * 0.3))
                continue

            if not sketch_has_content:
                # If sketch preprocessing failed to extract content,
                # rely more on CLIP which can handle raw images
                results.append((idx, clip_score * 0.8))
                continue

            # === Compute ALL structural scores ===
            chamfer_sc = compute_chamfer_distance_score(sketch_sil, cad_sil)
            dt_corr_sc = compute_distance_transform_correlation(sketch_sil, cad_sil)
            contour_sc = compute_multi_contour_match_score(sketch_sil, cad_sil)
            hog_sc = compute_hog_similarity(sketch_edges, cad_edges)
            fourier_sc = compute_fourier_descriptor_similarity(sketch_sil, cad_sil)
            ssim_sc = compute_ssim_score(sketch_edges, cad_edges)
            orb_sc = compute_orb_match_score(sketch_edges, cad_edges)
            edge_hist_sc = compute_edge_histogram_similarity(sketch_edges, cad_edges)
            multiscale_sc = compute_multiscale_chamfer(sketch_sil, cad_sil)
            iou_sc = compute_edge_iou(sketch_sil, cad_sil)

            # Weighted fusion
            local_score = (
                WEIGHTS["chamfer"] * chamfer_sc +
                WEIGHTS["dt_corr"] * dt_corr_sc +
                WEIGHTS["contour"] * contour_sc +
                WEIGHTS["hog"] * hog_sc +
                WEIGHTS["fourier"] * fourier_sc +
                WEIGHTS["ssim"] * ssim_sc +
                WEIGHTS["orb"] * orb_sc +
                WEIGHTS["edge_hist"] * edge_hist_sc +
                WEIGHTS["multiscale"] * multiscale_sc +
                WEIGHTS["edge_iou"] * iou_sc
            )

            # Final blend: 30% CLIP + 70% local structural
            # (structural methods are more reliable for engineering drawings)
            final_score = 0.30 * clip_score + 0.70 * local_score

            print(f"  LOCAL RERANK {os.path.basename(img_path)}: "
                  f"chamfer={chamfer_sc:.3f} dt={dt_corr_sc:.3f} contour={contour_sc:.3f} "
                  f"hog={hog_sc:.3f} fourier={fourier_sc:.3f} ssim={ssim_sc:.3f} "
                  f"orb={orb_sc:.3f} ehist={edge_hist_sc:.3f} multi={multiscale_sc:.3f} "
                  f"iou={iou_sc:.3f} | local={local_score:.3f} clip={clip_score:.3f} "
                  f"→ final={final_score:.3f}")

            results.append((idx, float(f"{final_score:.4f}")))

        results.sort(key=lambda x: x[1], reverse=True)
        return results

    except Exception as e:
        print(f"LOCAL RERANKER: Error: {e}")
        import traceback
        traceback.print_exc()
        return None
