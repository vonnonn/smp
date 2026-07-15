import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter, laplace
from skimage.measure import regionprops


def filter_conifers_by_shape_curvature(
    shrub_labels,
    canopy_height,
    min_pixels=12,
    circularity_min=0.40,
    eccentricity_max=0.88,
    convex_curvature_min=0.03,
    smoothing_sigma=1.0,
):
    """
    Remove conifer-like segments from shrub labels using shape and curvature.

    Parameters
    ----------
    shrub_labels : np.ndarray
        Integer-labeled shrub segments (0 is background).
    canopy_height : np.ndarray
        CHM-like height raster aligned with shrub_labels.
    min_pixels : int
        Ignore very small segments below this area.
    circularity_min : float
        Lower bound on compactness $4*pi*A / P^2$.
    eccentricity_max : float
        Upper bound on elongation. More circular shapes are lower.
    convex_curvature_min : float
        Lower bound on mean convex curvature proxy for conifer-like crowns.
    smoothing_sigma : float
        Gaussian sigma used before curvature estimation.

    Returns
    -------
    shrub_labels_no_conifers : np.ndarray
        Re-labeled shrub map after removing conifer-like segments.
    conifer_mask : np.ndarray
        Boolean mask of segments classified as conifer-like.
    segment_stats : list[dict]
        Per-segment metrics with conifer flag.
    """
    if shrub_labels.shape != canopy_height.shape:
        raise ValueError("shrub_labels and canopy_height must have the same shape")

    labels = np.asarray(shrub_labels)
    height = np.nan_to_num(np.asarray(canopy_height), nan=0.0)

    # Convex canopy peaks produce stronger positive response in -Laplacian.
    smoothed = gaussian_filter(height, sigma=smoothing_sigma)
    convex_curvature = -laplace(smoothed)

    conifer_mask = np.zeros_like(labels, dtype=bool)
    keep_mask = np.zeros_like(labels, dtype=bool)
    segment_stats = []

    for region in regionprops(labels):
        label_id = int(region.label)
        segment_mask = labels == label_id

        area = int(region.area)
        perimeter = max(float(region.perimeter), 1e-6)
        circularity = float(4.0 * np.pi * area / (perimeter * perimeter))
        eccentricity = float(region.eccentricity)
        mean_curvature = float(np.mean(convex_curvature[segment_mask]))

        is_conifer = (
            (area >= min_pixels)
            and (circularity >= circularity_min)
            and (eccentricity <= eccentricity_max)
            and (mean_curvature >= convex_curvature_min)
        )

        if is_conifer:
            conifer_mask |= segment_mask
        else:
            keep_mask |= segment_mask

        segment_stats.append(
            {
                "label": label_id,
                "area": area,
                "circularity": circularity,
                "eccentricity": eccentricity,
                "mean_convex_curvature": mean_curvature,
                "is_conifer": bool(is_conifer),
            }
        )

    shrub_labels_no_conifers = ndi.label(keep_mask)[0].astype(np.int32)
    return shrub_labels_no_conifers, conifer_mask, segment_stats
