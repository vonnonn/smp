"""
Combined utility functions for meadow assessment workflows.

This module contains functions from both alignment_functions.py and lidar_products.py,
organized by their usage in the notebook workflow.

Author: Joshua W. von Nonn
Organization: U.S. Geological Survey, Western Geographic Science Center
"""

# Standard library
from pathlib import Path
from datetime import datetime
import os
import json

# Numerical and spatial processing
import numpy as np
import pandas as pd

# Geospatial libraries
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.mask import mask
from rasterio.io import MemoryFile

# Shapely geometry operations
from shapely import BufferCapStyle, BufferJoinStyle, buffer
from shapely.geometry import shape, Point, Polygon
from shapely.ops import transform

# Additional dependencies
from scipy.spatial import cKDTree
import pyproj
import requests


# =============================================================================
# LIDAR DATA DISCOVERY AND PROCESSING FUNCTIONS
# Used in: 1_3DEP_DEMs.ipynb
# =============================================================================

def proj_to_3857(poly, orig_crs):
    """
    Reproject a polygon from any CRS to Web Mercator (EPSG:3857) and WGS84 (EPSG:4326).
    
    Used in: 1_3DEP_DEMs.ipynb (for 3DEP dataset discovery)
    
    Parameters:
    -----------
    poly : shapely.geometry.Polygon
        Polygon in original CRS
    orig_crs : pyproj.CRS or str
        Original coordinate reference system
        
    Returns:
    --------
    tuple : (polygon_4326, polygon_3857)
        Polygon in WGS84 and Web Mercator projections
    """
    wgs84 = pyproj.CRS("EPSG:4326")
    web_mercator = pyproj.CRS("EPSG:3857")
    project_gcs = pyproj.Transformer.from_crs(orig_crs, wgs84, always_xy=True).transform
    project_wm = pyproj.Transformer.from_crs(orig_crs, web_mercator, always_xy=True).transform
    user_poly_proj4326 = transform(project_gcs, poly)
    user_poly_proj3857 = transform(project_wm, poly)
    return (user_poly_proj4326, user_poly_proj3857)


def gcs_to_proj(poly):
    """
    Reproject polygon from WGS84 (EPSG:4326) to Web Mercator (EPSG:3857).
    
    Used in: 1_3DEP_DEMs.ipynb (for 3DEP dataset discovery)
    
    Parameters:
    -----------
    poly : shapely.geometry.Polygon
        Polygon in WGS84 coordinates
        
    Returns:
    --------
    shapely.geometry.Polygon
        Polygon in Web Mercator projection
    """
    wgs84 = pyproj.CRS("EPSG:4326")
    web_mercator = pyproj.CRS("EPSG:3857")
    project = pyproj.Transformer.from_crs(wgs84, web_mercator, always_xy=True).transform
    user_poly_proj3857 = transform(project, poly)
    return user_poly_proj3857


def import_shapefile_to_shapely(path):
    """
    Load shapefile and convert to shapely polygon objects in multiple projections.
    
    Used in: 1_3DEP_DEMs.ipynb (for loading meadow boundary)
    
    Parameters:
    -----------
    path : str
        Path to shapefile or GeoJSON
        
    Returns:
    --------
    list : [[polygon_4326, polygon_3857]]
        List containing polygon in WGS84 and Web Mercator
    """
    gdf = gpd.read_file(path)
    orig_crs = gdf.crs
    user_shp = gdf.loc[0, 'geometry']
    user_shp_epsg4326, user_shp_epsg3857 = proj_to_3857(user_shp, orig_crs)
    user_AOI = [[user_shp_epsg4326, user_shp_epsg3857]]
    return user_AOI


def usgs_3dep_datasets(shapefile_path):
    """
    Discover USGS 3DEP LiDAR datasets that intersect with area of interest.
    
    Used in: 1_3DEP_DEMs.ipynb (for finding available LiDAR data)
    
    Downloads 3DEP dataset catalog if needed, buffers AOI by 10m, and finds
    all intersecting LiDAR datasets available on AWS.
    
    Parameters:
    -----------
    shapefile_path : str
        Path to meadow boundary file
        
    Returns:
    --------
    tuple : (intersecting_polys, AOI_EPSG3857_wkt)
        - intersecting_polys: List of tuples (name, geom_4326, geom_3857, url, point_count)
        - AOI_EPSG3857_wkt: Well-Known Text of buffered AOI in Web Mercator
    """
    if os.path.exists(shapefile_path):
        user_AOI = import_shapefile_to_shapely(shapefile_path)
        print('Vector file loaded.')
    else:
        print(f"Vector file not found at {shapefile_path}, please check the path and try again.")
        user_AOI = None    

    # Check if resources.geojson exists, if not download it
    if not Path('../resources.geojson').exists():
        print("resources.geojson not found.")
        print("Requesting 3DEP dataset polygons...")

        # Request the boundaries from the Github repo and save locally
        url = 'https://raw.githubusercontent.com/hobuinc/usgs-lidar/master/boundaries/resources.geojson'
        r = requests.get(url)
        with open('../resources.geojson', 'w') as f:
            f.write(r.content.decode("utf-8"))
        print("resources.geojson downloaded and saved to data folder.")
    else:
        print("resources.geojson exists in the data folder.")
    
    # Make pandas dataframe and create pandas.Series objects
    with open('../resources.geojson', 'r') as f:
        df = gpd.read_file(f)
        names = df['name']
        urls = df['url']
        num_points = df['count']

    # Project the boundaries to EPSG 3857 (necessary for API call to AWS for 3DEP data)
    projected_geoms = []
    for geometry in df['geometry']:
        projected_geoms.append(gcs_to_proj(geometry))

    geometries_GCS = df['geometry']
    geometries_EPSG3857 = gpd.GeoSeries(projected_geoms)

    print('3DEP polygons loaded and projected to Web Mercator (EPSG:3857)')

    # Buffer AOI by 10 meters to ensure uncompromised DTM
    buffed = buffer(user_AOI, 10, quad_segs=8, cap_style='round', join_style='round')
    print('AOI buffered by 10 meters')

    AOI_GCS = buffed[-1][0]
    AOI_EPSG3857 = buffed[-1][1]

    # Find intersecting datasets
    intersecting_polys = []
    for i, geom in enumerate(geometries_EPSG3857):
        if geom.intersects(AOI_EPSG3857):
            intersecting_polys.append((names[i], geometries_GCS[i], geometries_EPSG3857[i], urls[i], num_points[i]))

    if len(intersecting_polys) == 0:
        print("No intersecting 3DEP polygons found for the provided AOI.")
    else:     
        print(intersecting_polys)

    return intersecting_polys, AOI_EPSG3857.wkt


def pdal_pipeline(extent, usgs_3dep_dataset_names):
    """
    Create PDAL pipeline configuration for processing 3DEP LiDAR data.
    
    Used in: 1_3DEP_DEMs.ipynb (for LiDAR point cloud processing)
    
    Builds a comprehensive pipeline that:
    - Downloads LiDAR from AWS S3
    - Filters noise and outliers
    - Classifies ground points
    - Generates DTM and DSM at 0.6m resolution
    
    Parameters:
    -----------
    extent : str
        Well-Known Text polygon defining processing extent
    usgs_3dep_dataset_names : list
        Names of 3DEP datasets to process
        
    Returns:
    --------
    dict : PDAL pipeline JSON configuration
    """
    # Create readers for each dataset
    readers = []
    for name in usgs_3dep_dataset_names:
        url = f"https://s3-us-west-2.amazonaws.com/usgs-lidar-public/{name}/ept.json"
        reader = {
            "type": "readers.ept",
            "filename": str(url),
            "polygon": str(extent),
            "requests": 3,
            "resolution": 1
        }
        readers.append(reader)
        
    pointcloud_pipeline = {"pipeline": readers}

    # Filter low outliers
    filter_low_outliers_stage = {
        "type": "filters.elm",
        "cell": 20.0,
        "class": 18
    }

    # Radius outlier removal
    filter_noise = {
        "type": "filters.outlier",
        "method": "radius",
        "radius": 2,
        "min_k": 3,
    }
    # Radius outlier removal
    #filter_noise = {
    #    "type": "filters.outlier",
    #    "method": "statistical",
    #    "mean_k": 12,
    #    "multiplier": 2.2,
    #}

    # Keep only valid classification codes
    filter_stage = {
        "type": "filters.range",
        "limits": "Classification[1:6],Classification[8:17],Classification[20:20]"
    }
    
    # Interquartile range filter for Z dimension
    filter_interquartile_stage = {
        "type": "filters.iqr",
        "dimension": "Z",
        "k": 3.5
    }

    # Reproject to California Albers
    reprojection_stage = {
        "type": "filters.reprojection",
        "out_srs": "EPSG:{}".format(3310)
    }

    pointcloud_pipeline['pipeline'].append(filter_low_outliers_stage)
    pointcloud_pipeline['pipeline'].append(filter_noise)
    pointcloud_pipeline['pipeline'].append(filter_stage)
    pointcloud_pipeline['pipeline'].append(reprojection_stage)

    # DSM writer
    dsm_stage = {
        "type": "writers.gdal",
        "filename": 'dsm_temp.tif',
        "gdaldriver": "GTiff",
        "output_type": 'max', #was 'idw' but max produces better DSM for vegetation height analysis
        "resolution": float(0.6),
        "gdalopts": "COMPRESS=LZW,TILED=YES,blockxsize=256,blockysize=256,COPY_SRC_OVERVIEWS=YES"
    }

    #pointcloud_pipeline['pipeline'].append(dsm_stage)
    pointcloud_pipeline['pipeline'].append(filter_noise)
    pointcloud_pipeline['pipeline'].append(filter_interquartile_stage)

    # Reset classification for ground classification
    remove_classes_stage = {
        "type": "filters.assign",
        "value": ["Classification = 0", "ReturnNumber = 1", "NumberOfReturns = 1"]
    }

    # Progressive Morphological Filter for ground classification
    classify_ground_stage = {
        "type": "filters.pmf",
        "cell_size": 1,
        "max_window_size": 33,
        "slope": 0.05,
        "initial_distance": 0.05,
        "max_distance": 2
    }

    # Keep only ground points
    reclass_stage = {
        "type": "filters.range",
        "limits": "Classification[2:2]"
    }

    pointcloud_pipeline['pipeline'].append(remove_classes_stage)
    pointcloud_pipeline['pipeline'].append(classify_ground_stage)
    #pointcloud_pipeline['pipeline'].append(reclass_stage)

    # DTM writer
    dem_stage = {
        "type": "writers.gdal",
        "filename": 'dtm_temp.tif',
        "gdaldriver": "GTiff",
        "output_type": 'min', #was 'idw' but min produces better DTM for vegetation height analysis
        "resolution": float(0.6),
        "gdalopts": "COMPRESS=LZW,TILED=YES,blockxsize=256,blockysize=256,COPY_SRC_OVERVIEWS=YES"
    }

    # hag_nn
    hag_stage = {
        "type": "filters.hag_nn"
    }

    # woody veg filter to keep only points between 0.5 and 5 meters above ground
    wood_veg_stage = {
        "type": "filters.range",
        "limits": "HeightAboveGround[0.5:5]"
    }

    # write out veg mask
    veg_raster_stage = {
        "type": "writers.gdal",
        "filename": 'veg_mask_temp.tif',
        "gdaldriver": "GTiff",
        "output_type": 'idw',
        "resolution": float(0.6),
        "dimension": "HeightAboveGround",
        "gdalopts": "COMPRESS=LZW,TILED=YES,blockxsize=256,blockysize=256,COPY_SRC_OVERVIEWS=YES"
    }

    # write out laz file
    laz_stage = {
        "type": "writers.las",
        "filename": 'output.laz',
        "extra_dims": "HeightAboveGround=float32",
        "compression": "laszip"
    }

    #pointcloud_pipeline['pipeline'].append(dem_stage)
    pointcloud_pipeline['pipeline'].append(hag_stage)
    #pointcloud_pipeline['pipeline'].append(wood_veg_stage)
    pointcloud_pipeline['pipeline'].append(veg_raster_stage)
    #pointcloud_pipeline['pipeline'].append(laz_stage)

    return pointcloud_pipeline


def fill_nodata(raster_path, boundary_path):
    """
    Fill NoData gaps in raster using Inverse Distance Weighting (IDW) within boundary.
    
    Used in: 1_3DEP_DEMs.ipynb (for gap-filling DTM and DSM)
    
    Only interpolates NoData pixels that fall within the meadow boundary polygon.
    Uses k=8 nearest neighbors with power=2 for IDW interpolation.
    
    Parameters:
    -----------
    raster_path : str
        Path to input raster with gaps
    boundary_path : str
        Path to boundary polygon (limits interpolation extent)
        
    Returns:
    --------
    str : Status message with output filename
    """
    gdf = gpd.read_file(boundary_path)

    # Read the full raster
    with rasterio.open(raster_path) as src:
        data = src.read(1)
        profile = src.profile
        transform = src.transform
        nodata = src.nodata
        data_min = np.nanmin(data)
        data_max = np.nanmax(data)

    # Ensure CRS match
    if gdf.crs.srs.split(':')[1] != str(src.crs.to_epsg()):
        gdf = gdf.to_crs(src.crs.to_epsg())
    
    assert gdf.crs.srs.split(':')[1] == str(src.crs.to_epsg())

    # Create mask from boundary
    mask_array = geometry_mask(
        geometries=gdf.geometry,
        transform=transform,
        invert=True,
        out_shape=data.shape
    )

    # Identify valid and nodata pixels
    valid_mask = (data != nodata)
    nodata_mask = ~valid_mask

    # Limit interpolation to nodata pixels inside the mask
    interpolate_mask = nodata_mask & mask_array

    # Prepare coordinates
    rows, cols = np.indices(data.shape)
    coords_valid = np.column_stack((rows[valid_mask], cols[valid_mask]))
    values_valid = data[valid_mask]
    coords_interp = np.column_stack((rows[interpolate_mask], cols[interpolate_mask]))

    # IDW interpolation
    tree = cKDTree(coords_valid)

    def idw(tree, known_coords, known_values, unknown_coords, k=8, power=2):
        dists, idxs = tree.query(unknown_coords, k=k)
        weights = 1 / (dists ** power + 1e-12)
        weighted_vals = np.sum(weights * known_values[idxs], axis=1)
        return weighted_vals / np.sum(weights, axis=1)

    interpolated_values = idw(tree, coords_valid, values_valid, coords_interp)

    # Fill interpolated values
    data_filled = data.copy()
    data_filled[interpolate_mask] = interpolated_values
    data_filled = np.clip(data_filled, data_min, data_max) # Ensure filled values are within original data range

    # Write output raster
    profile.update(dtype=rasterio.float32)
    outfile = raster_path.split('.')[0] + '_filled.tif'

    with rasterio.open(outfile, "w", **profile) as dst:
        dst.write(data_filled.astype(rasterio.float32), 1)

    return f"Filled {raster_path} and saved to {outfile}"


def clip_and_rename_raster(input_raster, gdf):
    """
    Clip raster to geodataframe boundary and save with standardized naming.
    
    Used in: 1_3DEP_DEMs.ipynb (for clipping DTM/DSM to meadow extent)
    
    Parameters:
    -----------
    input_raster : str
        Path to input raster file
    gdf : geopandas.GeoDataFrame
        Boundary for clipping
        
    Returns:
    --------
    str : Status message with output filename
    """
    # Read and clip raster
    with rasterio.open(input_raster) as src:

        out_image, out_transform = mask(src, gdf.geometry, crop=True)
        out_profile = src.profile.copy()
    
    # Update metadata
    out_profile.update({
        #"driver": "GTiff", 
        "height": out_image.shape[1],
        "width": out_image.shape[2],
        "transform": out_transform
    })
    
    # Create output filename
    out_filename = f"{input_raster[:3]}_clipped.tif"
    
    # Write clipped raster
    with rasterio.open(out_filename, "w", **out_profile) as dest:
        dest.write(out_image)

    return f"Saved as: {out_filename}"


def chm(dsm_path, dtm_path, gdf):
    """
    Calculate Canopy Height Model (CHM) from DSM and DTM.
    
    Used in: 1_3DEP_DEMs.ipynb (for vegetation height analysis)
    
    CHM = DSM - DTM, with outlier filtering:
    - Negative values set to 0
    - Values >70m set to 0 (assumed max tree height)
    
    Parameters:
    -----------
    dsm_path : str
        Path to Digital Surface Model
    dtm_path : str
        Path to Digital Terrain Model
    gdf : geopandas.GeoDataFrame
        Boundary for clipping output
        
    Returns:
    --------
    str : Status message with output filename
    """
    with rasterio.open(dsm_path) as src:
        dsm = src.read(1)
    with rasterio.open(dtm_path) as src:
        dtm = src.read(1)
        out_profile = src.profile.copy()
    
    # Calculate CHM
    chm_array = dsm - dtm
    chm_array[chm_array < 0] = 0
    chm_array[chm_array > 50] = 0  # Remove unrealistic heights
    #chm_array[chm_array > 35] = 35  # Cap maximum height at 35m for viz

    # Write CHM to memory and clip
    with MemoryFile() as memfile:
        with memfile.open(**out_profile) as dataset:
            dataset.write(chm_array.astype(rasterio.float32), 1)
            
            # Clip CHM with boundary
            out_image, out_transform = mask(dataset, gdf.geometry, crop=True, nodata=np.nan)
            out_profile_clipped = dataset.profile.copy()
            out_profile_clipped.update({
                "driver": "GTiff",
                "height": out_image.shape[1],
                "width": out_image.shape[2],
                "transform": out_transform,
                "nodata": np.nan
            })

    # Write clipped CHM to disk
    with rasterio.open("chm_clipped.tif", "w", **out_profile_clipped) as dest:
        dest.write(out_image)
    
    return "Saved as: chm_clipped.tif"


# =============================================================================
# RASTER ALIGNMENT FUNCTIONS
# Used in: 3_Alignment.ipynb
# =============================================================================

def get_overlap_bounds(bounds1, bounds2):
    """
    Calculate overlapping bounding box between two rasters.
    
    Used in: 3_Alignment.ipynb (for aligning LiDAR and imagery)
    
    Parameters:
    -----------
    bounds1, bounds2 : rasterio.coords.BoundingBox
        Bounding boxes from two raster datasets
        
    Returns:
    --------
    tuple : (left, bottom, right, top) of overlapping area
    
    Raises:
    -------
    ValueError : If no overlapping area exists
    """
    left = max(bounds1.left, bounds2.left)
    bottom = max(bounds1.bottom, bounds2.bottom)
    right = min(bounds1.right, bounds2.right)
    top = min(bounds1.top, bounds2.top)

    if left < right and bottom < top:
        return (left, bottom, right, top)
    else:
        raise ValueError("No overlapping area between rasters.")


def get_resolution(transform):
    """
    Extract pixel size from raster affine transform.
    
    Used in: 3_Alignment.ipynb (for resolution compatibility checks)
    
    Parameters:
    -----------
    transform : rasterio.Affine
        Affine transformation matrix from raster
        
    Returns:
    --------
    tuple : (x_resolution, y_resolution) in map units
    """
    return abs(transform.a), abs(transform.e)


def read_and_clip_resample(path, overlap_bounds, target_res):
    """
    Read, clip, and resample raster to specified bounds and resolution.
    
    Used in: 3_Alignment.ipynb (for preparing rasters for co-registration)
    
    Performs windowed read of overlapping area, then resamples to target
    resolution using bilinear interpolation.
    
    Parameters:
    -----------
    path : str
        Path to input raster file
    overlap_bounds : tuple  
        (left, bottom, right, top) bounding box
    target_res : tuple
        (x_res, y_res) target pixel size
        
    Returns:
    --------
    tuple : (data_array, raster_profile)
        - data_array: numpy array with resampled data
        - raster_profile: updated rasterio profile
    """
    with rasterio.open(path) as src:
        # Create window for the overlap area
        window = from_bounds(*overlap_bounds, transform=src.transform)
        
        # Read original data to get min/max values
        original_data = src.read(window=window)
        original_min = np.nanmin(original_data)
        original_max = np.nanmax(original_data)

        # Calculate new dimensions based on target resolution
        width = int((overlap_bounds[2] - overlap_bounds[0]) / target_res[0])
        height = int((overlap_bounds[3] - overlap_bounds[1]) / target_res[1])

        # Read and resample data using bilinear interpolation
        data = src.read(
            window=window,
            out_shape=(src.count, height, width),
            resampling=Resampling.cubic
        )

        # Clip resampled values to original data range
        data = np.clip(data, original_min, original_max)

        # Create new transform for the resampled data
        new_transform = rasterio.transform.from_origin(
            overlap_bounds[0], overlap_bounds[3], target_res[0], target_res[1]
        )

        # Update profile with new dimensions and transform
        profile = src.profile
        profile.update({
            "height": height,
            "width": width,
            "transform": new_transform
        })

    return data, profile
