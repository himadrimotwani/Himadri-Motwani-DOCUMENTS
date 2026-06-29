"""
vision_motion_analysis_code_sample.py
-------------------------------------
Representative code sample from a computer-vision homework workflow.

Problem:
    Given two consecutive image frames, estimate optical flow, infer the
    focus of expansion (FOE) caused by camera motion, and decide whether
    segmented objects are moving independently of the camera.

Why this sample is included:
    - Uses PyTorch / torchvision's RAFT optical-flow model.
    - Uses OpenCV's Farneback optical-flow baseline for comparison.
    - Implements a RANSAC geometry routine for robust FOE estimation.
    - Combines centroid displacement and in-mask flow into an interpretable
      independent-motion decision.

This file is a cleaned, standalone excerpt. Dataset loading, plotting cells,
and environment-specific notebook setup were intentionally removed.

Documentation style:
    The code is intentionally verbose because it is being used as a reviewable
    sample. Each major function documents its inputs, outputs, and the reason
    behind the method. The goal is not only to show that the code runs, but
    also to make the engineering and mathematical choices easy to audit.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# Nomenclature
# ---------------------------------------------------------------------------
#
# Naming convention used throughout this file:
#
# image_...             : image arrays, usually OpenCV BGR uint8 images
# tensor_...            : PyTorch tensors
# flow_...              : dense optical flow arrays of shape (height, width, 2)
# vector_...            : 2D vectors, for example displacement or flow direction
# point_...             : image points in (x, y) coordinates
# line_...              : 2D line coefficients or line geometry
# mask_...              : boolean/object masks with image-shaped dimensions
# threshold_...         : tunable numeric decision thresholds
# object_...            : one segmented/tracked object represented as a dict
# result_...            : per-object independent-motion analysis output
# *_pixels              : distance measured in image pixels
# *_degrees             : angle measured in degrees
#
# Coordinate convention:
#     Images are indexed as image[y, x], but geometric points are stored as
#     (x, y). Optical flow follows the same geometric convention:
#     flow[y, x] = (u, v), where u is horizontal displacement and v is vertical
#     displacement from the first frame to the second frame.
#
# Why the naming is explicit:
#     Computer-vision code often mixes image indexing, Cartesian geometry,
#     tensors, masks, and model outputs. Prefixes make it easier to see what
#     type of quantity is being passed into each step.


@dataclass(frozen=True)
class MotionThresholds:
    """
    Tunable thresholds for the independent-motion decision.

    Attributes:
        angle_degrees:
            Maximum allowed angular deviation from camera-motion direction.
        distance_pixels:
            Maximum allowed perpendicular distance from the FOE ray.
        flow_angle_degrees:
            Maximum allowed angular deviation for mean in-mask optical flow.
        minimum_centroid_displacement:
            Ignore centroid movement smaller than this many pixels.
        minimum_flow_vectors:
            Require this many valid flow vectors inside an object mask.
        minimum_flow_magnitude:
            Ignore tiny optical-flow vectors because their direction is noisy.
    """

    angle_degrees: float = 15.0
    distance_pixels: float = 20.0
    flow_angle_degrees: float = 20.0
    minimum_centroid_displacement: float = 2.0
    minimum_flow_vectors: int = 10
    minimum_flow_magnitude: float = 0.5


DEFAULT_THRESHOLDS = MotionThresholds()


# ---------------------------------------------------------------------------
# Optical flow
# ---------------------------------------------------------------------------


def compute_farneback_flow(image_first_bgr: np.ndarray, image_second_bgr: np.ndarray) -> np.ndarray:
    """
    Compute dense optical flow with OpenCV's Farneback method.

    Args:
        image_first_bgr:
            First frame as a BGR uint8 image.
        image_second_bgr:
            Second frame as a BGR uint8 image.

    Returns:
        A float array with shape (height, width, 2). For pixel (x, y),
        flow[y, x] = (u, v), the displacement from the first frame to
        the second frame in pixels.

    Analysis:
        Farneback is a classical baseline. It is fast and does not require
        a neural network, but it can smooth over object boundaries and may
        be less accurate for large or complex motion than RAFT.

        The function converts to grayscale because Farneback estimates motion
        from intensity structure rather than semantic color categories. Keeping
        the input/output convention the same as RAFT makes later comparison
        straightforward.
    """

    image_first_gray = cv2.cvtColor(image_first_bgr, cv2.COLOR_BGR2GRAY)
    image_second_gray = cv2.cvtColor(image_second_bgr, cv2.COLOR_BGR2GRAY)

    flow_field = cv2.calcOpticalFlowFarneback(
        image_first_gray,
        image_second_gray,
        flow=None,
        pyr_scale=0.5,     # Build an image pyramid with half-scale levels.
        levels=3,          # Use multiple scales to handle larger motion.
        winsize=15,        # Local averaging window; larger is smoother.
        iterations=3,      # Refinement passes at each pyramid level.
        poly_n=5,          # Neighborhood size for polynomial expansion.
        poly_sigma=1.1,    # Gaussian smoothing for polynomial expansion.
        flags=0,
    )
    return flow_field


def compute_raft_flow(
    image_first_bgr: np.ndarray,
    image_second_bgr: np.ndarray,
    device_name: str | None = None,
) -> np.ndarray:
    """
    Compute dense optical flow with torchvision's pretrained RAFT-Small model.

    Args:
        image_first_bgr:
            First frame as a BGR uint8 image.
        image_second_bgr:
            Second frame as a BGR uint8 image.
        device_name:
            Optional PyTorch device string. If omitted, CUDA is used when
            available; otherwise CPU is used.

    Returns:
        A float array with shape (height, width, 2), using the same coordinate
        convention as compute_farneback_flow().

    Analysis:
        RAFT uses a learned all-pairs correlation volume and recurrent
        refinement, so it usually gives sharper, more reliable flow than
        Farneback. The tradeoff is higher compute cost and dependency on a
        pretrained PyTorch model.

        The model is loaded inside the function to keep this excerpt
        standalone. In production code, the model would usually be loaded once
        and reused across image pairs to avoid repeated initialization cost.
    """

    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    weights = Raft_Small_Weights.DEFAULT
    model = raft_small(weights=weights).to(device).eval()
    transforms = weights.transforms()

    tensor_first = _bgr_image_to_chw_tensor(image_first_bgr)
    tensor_second = _bgr_image_to_chw_tensor(image_second_bgr)

    original_height = tensor_first.shape[1]
    original_width = tensor_first.shape[2]
    tensor_first = _pad_tensor_to_multiple(tensor_first, multiple=8)
    tensor_second = _pad_tensor_to_multiple(tensor_second, multiple=8)

    # RAFT weights provide their own preprocessing transform. Using the model's
    # paired transform avoids accidentally applying a normalization mismatch.
    batch_first, batch_second = transforms(tensor_first.unsqueeze(0), tensor_second.unsqueeze(0))
    batch_first = batch_first.to(device)
    batch_second = batch_second.to(device)

    with torch.no_grad():
        flow_predictions = model(batch_first, batch_second)

    flow_tensor = flow_predictions[-1][0]
    flow_array = flow_tensor.cpu().numpy().transpose(1, 2, 0)
    return flow_array[:original_height, :original_width, :]


def _bgr_image_to_chw_tensor(image_bgr: np.ndarray) -> torch.Tensor:
    """
    Convert an OpenCV BGR image to a PyTorch CHW float tensor.

    Args:
        image_bgr:
            Input image in BGR channel order.

    Returns:
        Float tensor of shape (3, height, width) in RGB channel order.
    """

    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image_rgb).permute(2, 0, 1).float()


def _pad_tensor_to_multiple(tensor_chw: torch.Tensor, multiple: int) -> torch.Tensor:
    """
    Pad image tensor height and width so they are divisible by a given number.

    Args:
        tensor_chw:
            Image tensor with shape (channels, height, width).
        multiple:
            Required divisibility for height and width.

    Returns:
        The original tensor if no padding is needed; otherwise a zero-padded
        tensor.

    Analysis:
        RAFT expects spatial dimensions divisible by 8 because of its feature
        pyramid. Padding before inference and cropping afterward preserves the
        original image coordinate system.
    """

    height = tensor_chw.shape[1]
    width = tensor_chw.shape[2]
    padding_height = (multiple - height % multiple) % multiple
    padding_width = (multiple - width % multiple) % multiple
    if padding_height == 0 and padding_width == 0:
        return tensor_chw
    return torch.nn.functional.pad(tensor_chw, (0, padding_width, 0, padding_height))


# ---------------------------------------------------------------------------
# Focus of expansion estimation
# ---------------------------------------------------------------------------


def estimate_focus_of_expansion_ransac(
    flow_field: np.ndarray,
    flow_magnitude_threshold: float = 0.5,
    inlier_distance_threshold: float = 2.0,
    ransac_iterations: int = 500,
    moving_camera_threshold: float = 0.30,
    random_seed: int = 42,
) -> tuple[np.ndarray | None, float, np.ndarray]:
    """
    Estimate the focus of expansion from optical flow using RANSAC.

    Args:
        flow_field:
            Dense optical-flow array of shape (height, width, 2).
        flow_magnitude_threshold:
            Ignore flow vectors below this magnitude.
        inlier_distance_threshold:
            Maximum point-to-line distance for a vector to support an FOE
            hypothesis.
        ransac_iterations:
            Number of random hypotheses to evaluate.
        moving_camera_threshold:
            Minimum inlier fraction required to accept a camera-motion FOE.
        random_seed:
            Seed for repeatable RANSAC sampling.

    Returns:
        A tuple (focus_of_expansion, inlier_fraction, inlier_origins).
        focus_of_expansion is None if there is not enough global agreement.

    Analysis:
        Each optical-flow vector defines a line in the image. For a forward
        moving camera, many of those lines should intersect near the FOE.
        RANSAC protects the estimate from independently moving objects,
        noisy flow, and weak texture regions.

        The returned FOE is intentionally None when the flow field does not
        have enough global agreement. That is a useful result, not a failure:
        it means the downstream motion logic should treat the camera as
        stationary or at least avoid forcing a weak FOE explanation.
    """

    height, width = flow_field.shape[:2]
    grid_y, grid_x = np.mgrid[0:height, 0:width]
    flow_u = flow_field[..., 0]
    flow_v = flow_field[..., 1]
    flow_magnitude = np.sqrt(flow_u**2 + flow_v**2)

    # Very small flow vectors are mostly noise. Removing them before RANSAC
    # prevents near-zero directions from creating unstable line estimates.
    valid_mask = flow_magnitude >= flow_magnitude_threshold
    point_origins = np.stack([grid_x[valid_mask], grid_y[valid_mask]], axis=1).astype(np.float64)
    vector_directions_raw = np.stack([flow_u[valid_mask], flow_v[valid_mask]], axis=1).astype(np.float64)

    if len(point_origins) < 10:
        # RANSAC needs enough candidate lines to distinguish real agreement
        # from accidental intersections.
        return None, 0.0, np.empty((0, 2))

    # Normalize directions so the line-distance threshold is measured in
    # comparable pixel units for all vectors.
    direction_norms = np.linalg.norm(vector_directions_raw, axis=1, keepdims=True) + 1e-9
    vector_directions = vector_directions_raw / direction_norms

    # A 2D line through point p=(px, py) in direction d=(dx, dy):
    # a*x + b*y + c = 0 where a=-dy, b=dx, c=-(a*px + b*py).
    line_a = -vector_directions[:, 1]
    line_b = vector_directions[:, 0]
    line_c = -(line_a * point_origins[:, 0] + line_b * point_origins[:, 1])
    line_coefficients = np.stack([line_a, line_b, line_c], axis=1)

    best_count = -1
    best_point: np.ndarray | None = None
    best_inlier_mask: np.ndarray | None = None
    random_generator = np.random.default_rng(random_seed)

    for _ in range(ransac_iterations):
        sample_indices = random_generator.choice(len(point_origins), size=2, replace=False)
        line_first = line_coefficients[sample_indices[0]]
        line_second = line_coefficients[sample_indices[1]]

        # Intersect two homogeneous lines. Parallel lines have a near-zero
        # homogeneous scale term and are skipped.
        candidate_homogeneous = np.cross(line_first, line_second)
        if abs(candidate_homogeneous[2]) < 1e-9:
            continue

        candidate_point = candidate_homogeneous[:2] / candidate_homogeneous[2]
        distances = np.abs(line_a * candidate_point[0] + line_b * candidate_point[1] + line_c)

        vector_from_candidate_to_pixel = point_origins - candidate_point[np.newaxis, :]
        # Direction check: an FOE explains expansion only when the vector from
        # candidate FOE to pixel points in the same general direction as flow.
        direction_agreement = np.einsum(
            "ij,ij->i",
            vector_from_candidate_to_pixel,
            vector_directions,
        )
        inlier_mask = (distances < inlier_distance_threshold) & (direction_agreement > 0)
        inlier_count = int(inlier_mask.sum())

        if inlier_count > best_count:
            best_count = inlier_count
            best_point = candidate_point.copy()
            best_inlier_mask = inlier_mask

    if best_point is None or best_inlier_mask is None:
        return None, 0.0, np.empty((0, 2))

    inlier_fraction = best_count / len(point_origins)
    if inlier_fraction < moving_camera_threshold:
        return None, inlier_fraction, np.empty((0, 2))

    # After RANSAC chooses a robust inlier set, use least squares over all
    # inliers to refine the FOE instead of trusting one sampled pair.
    inlier_lines = line_coefficients[best_inlier_mask]
    matrix_a = inlier_lines[:, :2]
    vector_b = -inlier_lines[:, 2]
    refined_point, _, _, _ = np.linalg.lstsq(matrix_a, vector_b, rcond=None)

    return refined_point, inlier_fraction, point_origins[best_inlier_mask]


# ---------------------------------------------------------------------------
# Independent object motion
# ---------------------------------------------------------------------------


def compute_angle_degrees(vector_first: np.ndarray, vector_second: np.ndarray) -> float:
    """
    Compute the angle between two 2D vectors in degrees.

    Args:
        vector_first:
            First vector.
        vector_second:
            Second vector.

    Returns:
        Angle in degrees in the range [0, 180].

    Analysis:
        The dot product is clipped into [-1, 1] before arccos to avoid tiny
        floating-point roundoff errors producing invalid values.

        A small epsilon is added to norms so a zero vector does not cause a
        division-by-zero exception. In this workflow, near-zero vectors are
        usually filtered before angle comparisons, but the helper is defensive.
    """

    unit_first = vector_first / (np.linalg.norm(vector_first) + 1e-8)
    unit_second = vector_second / (np.linalg.norm(vector_second) + 1e-8)
    dot_value = float(np.clip(np.dot(unit_first, unit_second), -1.0, 1.0))
    return float(np.degrees(np.arccos(dot_value)))


def compute_point_to_line_distance(
    point_xy: np.ndarray,
    line_origin_xy: np.ndarray,
    line_direction_xy: np.ndarray,
) -> float:
    """
    Compute perpendicular distance from a point to an infinite 2D line.

    Args:
        point_xy:
            Point being measured.
        line_origin_xy:
            A point on the line.
        line_direction_xy:
            Direction vector for the line.

    Returns:
        Perpendicular distance in pixels.

    Analysis:
        The point-to-line distance complements the angular check. An object can
        have a similar direction but still lie far from the expected FOE ray,
        so both angle and distance are useful for robust motion reasoning.
    """

    direction = np.asarray(line_direction_xy, dtype=float)
    direction = direction / (np.linalg.norm(direction) + 1e-8)
    difference = np.asarray(point_xy, dtype=float) - np.asarray(line_origin_xy, dtype=float)
    projection = np.dot(difference, direction) * direction
    perpendicular_component = difference - projection
    return float(np.linalg.norm(perpendicular_component))


def analyze_independent_motion(
    objects_first_frame: list[dict],
    objects_second_frame: list[dict],
    matched_object_indices: Iterable[tuple[int, int]],
    flow_field: np.ndarray,
    focus_of_expansion: np.ndarray | None,
    thresholds: MotionThresholds = DEFAULT_THRESHOLDS,
) -> list[dict]:
    """
    Decide whether tracked objects are moving independently of the camera.

    Args:
        objects_first_frame:
            List of object dictionaries from the first frame. Each object is
            expected to include "centroid", "mask", and optionally "object_id"
            and "label".
        objects_second_frame:
            List of object dictionaries from the second frame.
        matched_object_indices:
            Pairs (index_in_first_frame, index_in_second_frame).
        flow_field:
            Dense optical-flow array from either Farneback or RAFT.
        focus_of_expansion:
            Estimated FOE point (x, y), or None if the camera is stationary.
        thresholds:
            Decision thresholds.

    Returns:
        A list of dictionaries containing one independent-motion decision per
        matched object.

    Analysis:
        The function uses two complementary checks:
        1. Centroid displacement: if the object's center moves away from the
           expected FOE ray, it may be independently moving.
        2. In-mask optical flow: if the object's average internal flow does
           not agree with camera-induced flow, it may be independently moving.

        Combining both checks makes the decision more robust than relying on
        a single point or a single noisy flow vector.

        The input object dictionaries are deliberately simple. A segmentation
        or tracking model only needs to provide a centroid and mask; this keeps
        the motion-analysis layer independent of the specific detector used.
    """

    result_rows: list[dict] = []
    camera_stationary = focus_of_expansion is None

    for index_first, index_second in matched_object_indices:
        object_first = objects_first_frame[index_first]
        object_second = objects_second_frame[index_second]

        point_centroid_first = np.asarray(object_first["centroid"], dtype=float)
        point_centroid_second = np.asarray(object_second["centroid"], dtype=float)
        vector_centroid_displacement = point_centroid_second - point_centroid_first
        centroid_displacement_pixels = float(np.linalg.norm(vector_centroid_displacement))

        centroid_result = _evaluate_centroid_motion(
            point_centroid_first,
            vector_centroid_displacement,
            centroid_displacement_pixels,
            focus_of_expansion,
            camera_stationary,
            thresholds,
        )
        flow_result = _evaluate_mask_flow(
            object_first["mask"],
            point_centroid_first,
            flow_field,
            focus_of_expansion,
            camera_stationary,
            thresholds,
        )

        result_rows.append(
            {
                "object_id": object_first.get("object_id", index_first),
                "label": object_first.get("label", object_first.get("prompt", "object")),
                "centroid_first": point_centroid_first,
                "centroid_second": point_centroid_second,
                "centroid_displacement_pixels": centroid_displacement_pixels,
                "centroid_angle_degrees": centroid_result["angle_degrees"],
                "centroid_distance_to_foe": centroid_result["distance_to_foe"],
                "independent_by_centroid": centroid_result["is_independent"],
                "mean_mask_flow": flow_result["mean_flow"],
                "flow_angle_degrees": flow_result["angle_degrees"],
                "flow_distance_to_foe": flow_result["distance_to_foe"],
                "independent_by_flow": flow_result["is_independent"],
                "independent_combined": (
                    centroid_result["is_independent"] or flow_result["is_independent"]
                ),
            }
        )

    return result_rows


def _evaluate_centroid_motion(
    point_centroid: np.ndarray,
    vector_displacement: np.ndarray,
    displacement_pixels: float,
    focus_of_expansion: np.ndarray | None,
    camera_stationary: bool,
    thresholds: MotionThresholds,
) -> dict:
    """
    Evaluate independent motion using the object's centroid displacement.

    Args:
        point_centroid:
            Object centroid in the first frame as (x, y).
        vector_displacement:
            Difference between second-frame and first-frame centroids.
        displacement_pixels:
            Magnitude of vector_displacement.
        focus_of_expansion:
            Estimated camera-motion FOE, or None.
        camera_stationary:
            True when no reliable FOE is available.
        thresholds:
            Decision thresholds.

    Returns:
        Dictionary with the boolean decision and diagnostic geometry values.

    Analysis:
        If the camera is stationary, any sufficiently large centroid movement
        is treated as object motion. If the camera is moving, the centroid
        motion should be consistent with the ray from the FOE; large angular
        or distance disagreement suggests independent motion.
    """

    if camera_stationary:
        return {
            "is_independent": displacement_pixels > thresholds.minimum_centroid_displacement,
            "angle_degrees": float("nan"),
            "distance_to_foe": float("nan"),
        }

    if displacement_pixels < thresholds.minimum_centroid_displacement:
        return {
            "is_independent": False,
            "angle_degrees": float("nan"),
            "distance_to_foe": float("nan"),
        }

    point_foe = np.asarray(focus_of_expansion, dtype=float)
    vector_to_foe = point_foe - point_centroid
    angle_degrees = compute_angle_degrees(vector_displacement, vector_to_foe)
    distance_to_foe = compute_point_to_line_distance(
        point_foe,
        point_centroid,
        vector_displacement,
    )
    is_independent = (
        angle_degrees > thresholds.angle_degrees
        or distance_to_foe > thresholds.distance_pixels
    )

    return {
        "is_independent": is_independent,
        "angle_degrees": angle_degrees,
        "distance_to_foe": distance_to_foe,
    }


def _evaluate_mask_flow(
    object_mask: np.ndarray,
    point_centroid: np.ndarray,
    flow_field: np.ndarray,
    focus_of_expansion: np.ndarray | None,
    camera_stationary: bool,
    thresholds: MotionThresholds,
) -> dict:
    """
    Evaluate independent motion using mean optical flow inside an object mask.

    Args:
        object_mask:
            Binary or numeric object mask from the first frame.
        point_centroid:
            Object centroid in the first frame as (x, y).
        flow_field:
            Dense optical flow for the full frame.
        focus_of_expansion:
            Estimated camera-motion FOE, or None.
        camera_stationary:
            True when no reliable FOE is available.
        thresholds:
            Decision thresholds.

    Returns:
        Dictionary with the boolean decision, mean mask flow, and diagnostics.

    Analysis:
        A centroid can be noisy if segmentation changes slightly between
        frames. Looking at the average flow inside the object's mask provides
        a second source of evidence based on pixel-level motion.
    """

    mask_boolean = object_mask > 0
    mask_y, mask_x = np.where(mask_boolean)
    flow_height, flow_width = flow_field.shape[:2]
    mask_y_clipped = np.clip(mask_y, 0, flow_height - 1)
    mask_x_clipped = np.clip(mask_x, 0, flow_width - 1)

    # Use only flow vectors inside the object's mask so the decision is about
    # object motion rather than the surrounding background.
    mask_flow_vectors = flow_field[mask_y_clipped, mask_x_clipped, :]
    mask_flow_magnitudes = np.linalg.norm(mask_flow_vectors, axis=1)
    valid_flow_vectors = mask_flow_vectors[
        mask_flow_magnitudes >= thresholds.minimum_flow_magnitude
    ]

    if len(valid_flow_vectors) < thresholds.minimum_flow_vectors:
        return {
            "is_independent": False,
            "mean_flow": np.array([0.0, 0.0]),
            "angle_degrees": float("nan"),
            "distance_to_foe": float("nan"),
        }

    mean_flow = valid_flow_vectors.mean(axis=0)
    mean_flow_magnitude = float(np.linalg.norm(mean_flow))

    if camera_stationary:
        return {
            "is_independent": mean_flow_magnitude > thresholds.minimum_flow_magnitude,
            "mean_flow": mean_flow,
            "angle_degrees": float("nan"),
            "distance_to_foe": float("nan"),
        }

    if mean_flow_magnitude < thresholds.minimum_flow_magnitude:
        return {
            "is_independent": False,
            "mean_flow": mean_flow,
            "angle_degrees": float("nan"),
            "distance_to_foe": float("nan"),
        }

    point_foe = np.asarray(focus_of_expansion, dtype=float)
    vector_to_foe = point_foe - point_centroid
    angle_degrees = compute_angle_degrees(mean_flow, vector_to_foe)
    distance_to_foe = compute_point_to_line_distance(point_foe, point_centroid, mean_flow)
    is_independent = (
        angle_degrees > thresholds.flow_angle_degrees
        or distance_to_foe > thresholds.distance_pixels
    )

    return {
        "is_independent": is_independent,
        "mean_flow": mean_flow,
        "angle_degrees": angle_degrees,
        "distance_to_foe": distance_to_foe,
    }


# ---------------------------------------------------------------------------
# Flow comparison
# ---------------------------------------------------------------------------


def summarize_flow_magnitude(flow_field: np.ndarray) -> dict[str, float]:
    """
    Summarize the magnitude distribution of a dense optical-flow field.

    Args:
        flow_field:
            Dense optical-flow array of shape (height, width, 2).

    Returns:
        Dictionary containing mean, median, maximum, and 95th-percentile flow
        magnitude in pixels.

    Analysis:
        Flow statistics are a quick sanity check before using a flow field in
        geometric reasoning. For example, very low magnitudes may indicate a
        mostly static pair, while extreme maxima may suggest outlier flow.
    """

    magnitude = np.sqrt(flow_field[..., 0] ** 2 + flow_field[..., 1] ** 2)
    return {
        "mean_pixels": float(magnitude.mean()),
        "median_pixels": float(np.median(magnitude)),
        "maximum_pixels": float(magnitude.max()),
        "percentile_95_pixels": float(np.percentile(magnitude, 95)),
    }


def compare_farneback_and_raft(
    image_first_bgr: np.ndarray,
    image_second_bgr: np.ndarray,
    device_name: str | None = None,
) -> dict[str, dict[str, float]]:
    """
    Compute both optical-flow methods and compare their magnitude statistics.

    Args:
        image_first_bgr:
            First frame.
        image_second_bgr:
            Second frame.
        device_name:
            Optional PyTorch device string.

    Returns:
        Dictionary with summary statistics for Farneback and RAFT.

    Analysis:
        This comparison was used to inspect how a classical method and a
        learned PyTorch model behave on the same image pair before using the
        flow fields in the downstream FOE and object-motion logic.
    """

    flow_farneback = compute_farneback_flow(image_first_bgr, image_second_bgr)
    flow_raft = compute_raft_flow(image_first_bgr, image_second_bgr, device_name)
    return {
        "farneback": summarize_flow_magnitude(flow_farneback),
        "raft": summarize_flow_magnitude(flow_raft),
    }
