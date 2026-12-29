import argparse
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import SimpleITK as sitk
import skimage
import tifffile as tiff
from natsort import natsorted
from oic_toolkit import register, segment
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.ndimage import shift as ndi_shift
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import MeanShift
from tqdm import tqdm

# Pixel size of the stitched images in microns
PIXEL_SIZE_UM = 0.1726

# Channel names of the two imaging rounds, in the order of their channel images
ROUND1_CHANNELS = ["pSyn", "DAPI1", "pTau", "CHMP2B"]
ROUND2_CHANNELS = ["LAMP1", "DAPI2", "pMARK", "CK1delta"]

# Channels in which spots are detected
SPOT_CHANNELS = ["pTau", "CHMP2B", "pMARK", "CK1delta"]


# Define classes
class ImageManager:
    """
    Define ImageManager class.

    The ImageManager class is used to manage the images in this project.

    Parameters
    ----------
    image_dict : dict
        Keys are the channel names and values are the file paths to the images.

    Examples
    --------
    >>> data = {"LAMP1" : "../data/lamp1.tif", "DAPI" : "../data/dapi.tif"}
    >>> manager = ImageManager(data)
    >>> img = manager.get_image("LAMP1")
    """

    def __init__(self, image_dict):
        self.images = image_dict

    def get_image(self, label):
        if label in self.images:
            return skimage.io.imread(self.images[label])
        else:
            raise KeyError(f"Channel '{label}' not found in image list.")


def correct_all(data_dir, output_dir):
    """
    Apply shading correction to every channel of a directory of raw tiles.

    Each channel is corrected separately and written to its own subfolder of
    output_dir, named "<base>_channel<N>", with tiles named img_<NN>.tif for stitching
    in Fiji.

    Parameters
    ----------
    data_dir : str or Path
        Directory of raw tiles named "<base>_s<tile>_w<channel>.TIF".
    output_dir : str or Path
        Directory for the corrected channel folders.
    """

    # Read all files in
    if isinstance(data_dir, str):
        data_dir = Path(data_dir)
    elif isinstance(data_dir, Path):
        pass
    else:
        raise TypeError(
            f"Expected data directory to be a str or Path. Instead it has type {type(data_dir)}."
        )

    if not data_dir.exists():
        raise FileNotFoundError(f"The directory {data_dir} does not exist.")

    # Read all files in
    if isinstance(output_dir, str):
        output_dir = Path(output_dir)
    elif isinstance(output_dir, Path):
        pass
    else:
        raise TypeError(
            f"Expected output directory to be a str or Path. Instead it has type {type(output_dir)}."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    image_list = list(data_dir.glob("*.TIF"))

    pattern = re.compile(r"(?P<base>.*)_s(?P<tile>\d+)_w(?P<channel>\d+)\.TIF")

    base = set()
    tiles = set()
    channels = set()

    for f in image_list:
        match = pattern.search(f.name)

        if match:
            base.add(match.group("base"))
            tiles.add(int(match.group("tile")))
            channels.add(int(match.group("channel")))

    tiles = sorted(tiles)
    channels = sorted(channels)

    print(f"Number of tiles: {len(tiles)}.")
    print(f"Number of channels: {len(channels)}.")

    if len(base) > 1:
        raise ValueError(f"Expected only 1 base filename but found {len(base)}.")

    base = list(base)

    # Obtain the shading for each channel
    for iC in range(len(channels)):
        correct_shading(
            data_dir,
            output_dir / (base[0] + f"_channel{iC + 1}"),
            file_pattern=f"*_w{iC + 1}.TIF",
        )


def calculate_shading(data_dir, file_pattern="*_w2.TIF", return_image_stack=True):
    """
    Calculate shading for each tile.

    The tiles are stacked on each other, and the median intensity is used to estimate
    the shading pattern. The median intensity is Gaussian filtered with a sigma of 50 to
    obtain the final shading pattern.

    Parameters
    ----------
    data_dir : str or Path
        Directory to images
    file_pattern : str, optional
        Filename pattern to search for, by default "*_w2.TIF"
    return_image_stack : bool, optional
        If True, returns the images as an 3D ndarray, by default True

    Returns
    -------
    shading : ndarray of float64
        Estimated shading pattern, retaining the original intensity scale
    image_data : ndarray
        3D ndarray with images stacked along the third dimension, with the same data
        type as the original images

    Raises
    ------
    FileNotFoundError
        The input data_dir does not exist
    ValueError
        The input data_dir is not a valid directory
    FileNotFoundError
        No files matching file_pattern was found in data_dir
    """

    # Validate the inputs
    data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"The directory {data_dir.resolve()} does not exist.")
    elif not data_dir.is_dir():
        raise ValueError(
            f"The input {data_dir} does not appear to be a valid directory."
        )

    # Find images and sort using natural sorting (this order is important otherwise "10"
    # get sorted before "1" and "2").
    image_list = list(data_dir.glob(file_pattern))

    if len(image_list) == 0:
        raise FileNotFoundError(
            f"No files matching the pattern '{file_pattern}' was found in {data_dir}."
        )

    image_list = natsorted(image_list)

    # Read an image to get its size and shape
    image = skimage.io.imread(image_list[0])

    # Create a matrix to hold the images
    image_data = np.zeros(
        (image.shape[0], image.shape[1], len(image_list)),
        dtype=image.dtype,
    )

    # Load in the images
    for idx, file in enumerate(tqdm(image_list, desc="Reading images")):
        image_data[:, :, idx] = skimage.io.imread(file)

    # Compute the median to get the shading
    shading = np.median(image_data, axis=-1)

    # Blur the resulting data
    shading = skimage.filters.gaussian(shading, sigma=50)

    if return_image_stack:
        return shading, image_data

    else:
        return shading


def correct_shading(data_dir, output_dir, shading=None, **kwargs):
    """
    Corrects shading.

    This function estimates the shading from a series of tiles, then writes the shading
    corrected tiles to a folder. The images will be named correctly to be stitched using
    Fiji/ImageJ's Image Stitching package.

    Parameters
    ----------
    data_dir : str or Path
        Path to directory containing image tiles
    output_dir : str or Path
        Path to directory to output corrected images
    shading : ndarray, optional
        Array of estimated or measured shading, by default None. If None, the shading
        will be estimated from the tiles.
    """

    # Validate the inputs
    if shading is None:
        shading, image_data = calculate_shading(data_dir, **kwargs)

    output_dir = Path(output_dir)

    if not output_dir.exists():
        output_dir.mkdir(parents=True)

    # Get the original data type and maximum integer value
    original_dtype = image_data.dtype
    max_val = (np.iinfo(original_dtype)).max

    # Convert the images from integer to float32 for division
    image_data = image_data.astype(np.float32)

    # Calculate the mean shading to restore values
    shading_mean = np.mean(shading)

    for ii in tqdm(range(image_data.shape[-1]), desc="Saving corrected images"):
        curr_image = image_data[:, :, ii]
        curr_image = (curr_image / shading) * shading_mean

        # Return image back to uint16
        curr_image = np.clip(curr_image, 0, max_val)

        skimage.io.imsave(
            output_dir / f"img_{(ii + 1):02}.tif",
            curr_image.astype(original_dtype),
            check_contrast=False,
        )

    # Save the shading information
    skimage.io.imsave(output_dir / "shading.tiff", shading)


def merge_tiffs(image_dir_list, output_dir, channel_names=None):

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_list = []

    for d in image_dir_list:
        image_list.extend(Path(d).glob("*.tif"))

    images = [skimage.io.imread(f) for f in image_list]

    try:
        stack = np.stack(images, axis=0)
    except Exception:
        print("Images are not the same sizes.")
        for f, img in zip(image_list, images):
            print(f"{f}: shape = {img.shape}, dtype = {img.dtype}")
        exit()

    if channel_names is None:
        channel_names = [f"Channel {i + 1}" for i in range(stack.shape[0])]

    write_ome_tiff(stack, output_dir / "combined.ome.tif", channel_names)


def register_rounds_global(target_paths, moving_paths, output_dir, dapi_index=1):
    """
    Align two imaging rounds by a global shift measured on their DAPI images.

    The shift is found with phase cross-correlation on the DAPI images, then all
    channels of both rounds are cropped to the region they have in common.

    Parameters
    ----------
    target_paths : list of str or Path
        Stitched single-channel images of the target round, one per channel.
    moving_paths : list of str or Path
        Stitched single-channel images of the moving round, in the same channel
        order as target_paths.
    output_dir : str or Path
        Directory for the output. The cropped images are written, with their original
        file names, to the subfolders "target_cropped" and "moving_cropped", and the
        shift to "global_shift.txt".
    dapi_index : int, optional
        Position of the DAPI channel in the path lists, by default 1.

    Returns
    -------
    target_cropped_paths, moving_cropped_paths : list of Path
        Paths of the cropped images, in channel order.
    """
    output_dir = Path(output_dir)
    target_dir = output_dir / "target_cropped"
    moving_dir = output_dir / "moving_cropped"
    target_dir.mkdir(parents=True, exist_ok=True)
    moving_dir.mkdir(parents=True, exist_ok=True)

    target_dapi = skimage.io.imread(target_paths[dapi_index])
    moving_dapi = skimage.io.imread(moving_paths[dapi_index])

    results, _, _ = register.phasexcorr(target_dapi, moving_dapi)
    shift = results["shift"]

    with open(output_dir / "global_shift.txt", "w") as file:
        file.write(", ".join(map(str, shift)))

    target_stack = np.stack([skimage.io.imread(p) for p in target_paths], axis=-1)
    moving_stack = np.stack([skimage.io.imread(p) for p in moving_paths], axis=-1)

    target_cropped, moving_cropped = register.crop_overlap(
        target_stack, moving_stack, shift
    )

    target_out = []
    moving_out = []
    for iC in range(target_cropped.shape[-1]):
        target_out.append(target_dir / Path(target_paths[iC]).name)
        skimage.io.imsave(target_out[-1], target_cropped[..., iC], check_contrast=False)

        moving_out.append(moving_dir / Path(moving_paths[iC]).name)
        skimage.io.imsave(moving_out[-1], moving_cropped[..., iC], check_contrast=False)

    return target_out, moving_out


def warp_moving_images(
    fixed_dapi_path, moving_dapi_path, moving_paths, output_dir, grid_size=(64, 64)
):
    """
    Locally warp the moving round onto the target round with a B-spline transform.

    The transform is estimated from the DAPI images (mean squares metric on a random
    15 % of pixels) and then applied to every channel of the moving round.

    Parameters
    ----------
    fixed_dapi_path : str or Path
        Target-round DAPI image, after register_rounds_global.
    moving_dapi_path : str or Path
        Moving-round DAPI image, after register_rounds_global.
    moving_paths : list of str or Path
        All moving-round channel images to warp, after register_rounds_global.
    output_dir : str or Path
        Directory for the warped images (written as float32 with their original file
        names) and the transform "dapi_warp.tfm".
    grid_size : tuple of int, optional
        B-spline mesh size, by default (64, 64).

    Returns
    -------
    warped_paths : list of Path
        Paths of the warped images, in the order of moving_paths.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    fixed_image = sitk.ReadImage(str(fixed_dapi_path), sitk.sitkFloat32)
    moving_image = sitk.ReadImage(str(moving_dapi_path), sitk.sitkFloat32)

    bspline_transform = sitk.BSplineTransformInitializer(
        fixed_image, transformDomainMeshSize=list(grid_size)
    )

    registration = sitk.ImageRegistrationMethod()
    registration.SetInitialTransform(bspline_transform, inPlace=False)
    registration.SetMetricAsMeanSquares()
    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.15, 1)  # Fixed seed for repeatability
    registration.SetOptimizerAsLBFGSB(
        gradientConvergenceTolerance=1e-5, numberOfIterations=100
    )
    registration.SetInterpolator(sitk.sitkLinear)

    transform = registration.Execute(fixed_image, moving_image)
    sitk.WriteTransform(transform, str(output_dir / "dapi_warp.tfm"))

    warped_paths = []
    for path in moving_paths:
        image = sitk.ReadImage(str(path), sitk.sitkFloat32)

        warped = sitk.Resample(
            image, fixed_image, transform, sitk.sitkLinear, 0.0, image.GetPixelID()
        )

        warped_paths.append(output_dir / Path(path).name)
        sitk.WriteImage(warped, str(warped_paths[-1]))

    return warped_paths


def write_ome_tiff(stack, output_path, channel_names, tile_size=256, subresolutions=2):
    """
    Write a CYX stack as a tiled, pyramidal OME-TIFF.

    Parameters
    ----------
    stack : ndarray
        Image stack with axes (C, Y, X).
    output_path : str or Path
        Path of the .ome.tif file to write.
    channel_names : list of str
        One name per channel.
    tile_size : int, optional
        Tile size in pixels, by default 256.
    subresolutions : int, optional
        Number of reduced-resolution levels, by default 2.
    """
    with tiff.TiffWriter(output_path, bigtiff=True) as tif:
        options = {
            "photometric": "minisblack",
            "tile": (tile_size, tile_size),
            "compression": "lzw",
            "resolutionunit": "CENTIMETER",
        }

        tif.write(
            stack,
            subifds=subresolutions,
            metadata={"axes": "CYX", "Channel": {"Name": channel_names}},
            **options,
        )

        for level in range(subresolutions):
            mag = 2 ** (level + 1)
            tif.write(
                stack[:, ::mag, ::mag],
                subfiletype=1,  # FILETYPE.REDUCEDIMAGE
                **options,
            )


def segment_nuclei_cellpose(
    dapi_image, flow_threshold=0.8, cellprob_threshold=-1.0, gpu=False
):
    """
    Segment nuclei in a DAPI image with Cellpose.

    The image is contrast-stretched between its 2nd and 98th percentiles and
    converted to 8 bit before segmentation.

    Parameters
    ----------
    dapi_image : ndarray
        2D DAPI image.
    flow_threshold : float, optional
        Cellpose flow error threshold, by default 0.8.
    cellprob_threshold : float, optional
        Cellpose cell probability threshold, by default -1.0.
    gpu : bool, optional
        Run Cellpose on the GPU, by default False.

    Returns
    -------
    masks : ndarray of int
        Label image of nuclei (0 is background).
    """
    # Imported here so that importing gvb_analyzer does not load torch
    from cellpose.models import CellposeModel

    p_low, p_high = np.percentile(dapi_image, (2, 98))
    dapi_uint8 = skimage.exposure.rescale_intensity(
        dapi_image, in_range=(p_low, p_high), out_range=(0, 255)
    ).astype(np.uint8)

    model = CellposeModel(gpu=gpu)
    masks, _, _ = model.eval(
        dapi_uint8,
        flow_threshold=flow_threshold,
        cellprob_threshold=cellprob_threshold,
    )

    return masks


def filter_cells_by_roi(label_mask, roi_mask):
    """
    Remove labelled cells whose centroid lies outside a region of interest.

    Parameters
    ----------
    label_mask : ndarray of int
        Label image of nuclei or cells (0 is background).
    roi_mask : ndarray
        Image of the same shape as label_mask, > 0 inside the region of interest
        (e.g. the label TIFF exported by analysis/qupath/export_roi_mask.groovy).

    Returns
    -------
    filtered_mask : ndarray of int
        Copy of label_mask with the labels outside the region of interest set to 0.
    """
    props = skimage.measure.regionprops_table(
        label_mask, properties=("label", "centroid")
    )

    rows = np.round(props["centroid-0"]).astype(int)
    cols = np.round(props["centroid-1"]).astype(int)
    outside = props["label"][roi_mask[rows, cols] == 0]

    filtered_mask = label_mask.copy()
    filtered_mask[np.isin(label_mask, outside)] = 0

    return filtered_mask


def make_positive_cell_mask(
    nuclear_mask, marker_image, expand_distance=12.5, min_mean_intensity=450
):
    """
    Expand nuclear labels to cells and keep cells positive for a marker.

    Parameters
    ----------
    nuclear_mask : ndarray of int
        Label image of nuclei.
    marker_image : ndarray
        Image of the marker used to call cells positive (e.g. pSyn).
    expand_distance : float, optional
        Distance in pixels to expand the nuclear labels, by default 12.5.
    min_mean_intensity : float, optional
        Minimum mean marker intensity in the expanded cell for it to be kept, by
        default 450.

    Returns
    -------
    positive_mask : ndarray of int
        Label image of positive cells. Each kept cell is labelled with its 0-based
        position in the sorted list of cell labels (as in the original script), so
        the first cell cannot be kept.
    """
    cell_mask = skimage.segmentation.expand_labels(nuclear_mask, distance=expand_distance)

    props = skimage.measure.regionprops_table(
        cell_mask,
        marker_image,
        properties=("intensity_mean", "label", "coords"),
    )

    positive_mask = np.zeros_like(cell_mask)

    for idx in range(len(props["label"])):
        if props["intensity_mean"][idx] >= min_mean_intensity:
            coords = props["coords"][idx]
            positive_mask[coords[:, 0], coords[:, 1]] = idx

    return positive_mask


def _padded_bbox(bbox, shape, padding):
    """Expand a (min_row, min_col, max_row, max_col) bbox by padding, within shape."""
    r0, c0, r1, c1 = bbox
    return (
        max(0, r0 - padding),
        max(0, c0 - padding),
        min(shape[0], r1 + padding),
        min(shape[1], c1 + padding),
    )


def register_cells(dapi_ref, dapi_moving, cell_mask, padding=20, upsample_factor=10):
    """
    Estimate a local shift for each cell from the DAPI images of two rounds.

    The padded bounding box of each labelled cell is cropped from both DAPI images
    and registered with phase cross-correlation.

    Parameters
    ----------
    dapi_ref : ndarray
        DAPI image in the reference frame (the frame of cell_mask).
    dapi_moving : ndarray
        DAPI image of the round to be aligned to the reference.
    cell_mask : ndarray of int
        Label image of the cells to register (0 is background).
    padding : int, optional
        Pixels added around each cell's bounding box, by default 20.
    upsample_factor : int, optional
        Sub-pixel precision of 1 / upsample_factor, by default 10.

    Returns
    -------
    shifts : DataFrame
        Columns "cell_id", "shift_row", "shift_col" (shift to apply to the moving
        round) and "error" (from phase_cross_correlation).
    """
    props = skimage.measure.regionprops_table(cell_mask, properties=("label", "bbox"))

    rows = []
    for i, label in enumerate(props["label"]):
        bbox = [props[f"bbox-{k}"][i] for k in range(4)]
        r0, c0, r1, c1 = _padded_bbox(bbox, cell_mask.shape, padding)

        shift, error, _ = skimage.registration.phase_cross_correlation(
            dapi_ref[r0:r1, c0:c1],
            dapi_moving[r0:r1, c0:c1],
            upsample_factor=upsample_factor,
        )
        rows.append(
            {
                "cell_id": label,
                "shift_row": shift[0],
                "shift_col": shift[1],
                "error": error,
            }
        )

    return pd.DataFrame(rows)


def apply_cell_shifts(image, cell_mask, shifts, padding=20):
    """
    Shift the neighbourhood of each cell by its own shift.

    Each cell's padded bounding box is shifted and written back where the cell mask
    is the cell itself or background, so neighbouring cells are not overwritten.
    Pixels outside every cell's box keep their original values.

    Parameters
    ----------
    image : ndarray
        2D image of a channel from the moving round.
    cell_mask : ndarray of int
        Label image of the cells (0 is background).
    shifts : DataFrame
        Output of register_cells.
    padding : int, optional
        Must match the padding used in register_cells, by default 20.

    Returns
    -------
    registered : ndarray
        Copy of image with the per-cell shifts applied.
    """
    registered = image.copy()
    shifts = shifts.set_index("cell_id")
    props = skimage.measure.regionprops_table(cell_mask, properties=("label", "bbox"))

    for i, label in enumerate(props["label"]):
        bbox = [props[f"bbox-{k}"][i] for k in range(4)]
        r0, c0, r1, c1 = _padded_bbox(bbox, cell_mask.shape, padding)

        shifted = ndi_shift(
            image[r0:r1, c0:c1],
            (shifts.at[label, "shift_row"], shifts.at[label, "shift_col"]),
            order=1,
            mode="nearest",
        )

        mask_crop = cell_mask[r0:r1, c0:c1]
        write = (mask_crop == 0) | (mask_crop == label)
        registered[r0:r1, c0:c1][write] = shifted[write]

    return registered


def export_cell_images(
    channel_images,
    channel_names,
    shifted_channels,
    cell_mask,
    shifts,
    output_dir,
    padding=20,
):
    """
    Write one multichannel OME-TIFF per positive cell.

    Each file is the padded bounding box of the cell cropped from every channel
    image, in the same channel order as the full combined OME-TIFF. Channels named in
    shifted_channels are shifted by the cell's own shift before cropping, so that
    all channels in a file are registered.

    Parameters
    ----------
    channel_images : list of ndarray
        Full-size 2D images, one per channel (including mask and overlay channels).
    channel_names : list of str
        One name per entry of channel_images.
    shifted_channels : list of str
        Names of the channels from the moving round, which are shifted.
    cell_mask : ndarray of int
        Label image of the positive cells (0 is background).
    shifts : DataFrame
        Output of register_cells.
    output_dir : str or Path
        Directory for the files, named "cell_<id>.ome.tif".
    padding : int, optional
        Must match the padding used in register_cells, by default 20.

    Returns
    -------
    crops : DataFrame
        Columns "cell_id", "row_offset" and "col_offset" giving the position of each
        file's top-left pixel in the full image.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    shifts = shifts.set_index("cell_id")
    props = skimage.measure.regionprops_table(cell_mask, properties=("label", "bbox"))

    rows = []
    for i, label in enumerate(props["label"]):
        bbox = [props[f"bbox-{k}"][i] for k in range(4)]
        r0, c0, r1, c1 = _padded_bbox(bbox, cell_mask.shape, padding)

        crops = []
        for name, image in zip(channel_names, channel_images):
            crop = image[r0:r1, c0:c1]

            if name in shifted_channels:
                crop = ndi_shift(
                    crop,
                    (shifts.at[label, "shift_row"], shifts.at[label, "shift_col"]),
                    order=1,
                    mode="nearest",
                )

            crops.append(crop)

        write_ome_tiff(
            np.stack(crops, axis=0), output_dir / f"cell_{label:04d}.ome.tif", channel_names
        )
        rows.append({"cell_id": label, "row_offset": r0, "col_offset": c0})

    return pd.DataFrame(rows)


def filter_close_regions_from_table(
    props_table, min_distance, intensity_key="max_intensity"
):
    """
    Remove close centroids from a regionprops table, keeping the brightest.

    Parameters
    ----------
    props_table : dict or DataFrame
        Table from skimage.measure.regionprops_table with "centroid-#" columns.
    min_distance : float
        Minimum allowed distance between centroids.
    intensity_key : str, optional
        Column used to rank regions, by default "max_intensity".

    Returns
    -------
    filtered_df : DataFrame
        Table without the lower-ranked member of each close pair.
    """
    df = pd.DataFrame(props_table)

    if len(df) == 0:
        return df

    coord_cols = [col for col in df.columns if col.startswith("centroid-")]
    centroids = df[coord_cols].to_numpy()

    sorted_indices = np.argsort(df[intensity_key].to_numpy())[::-1]
    tree = cKDTree(centroids[sorted_indices])
    pairs = tree.query_pairs(min_distance)

    # Greedily discard the lower-priority (later in sorted list) neighbour
    to_remove_sorted_idx = set()
    for i, j in pairs:
        if i not in to_remove_sorted_idx and j not in to_remove_sorted_idx:
            to_remove_sorted_idx.add(j)

    to_remove_original_idx = [sorted_indices[j] for j in to_remove_sorted_idx]

    return df.drop(index=to_remove_original_idx).reset_index(drop=True)


def detect_spots_dog(image, channel, d_min=3, d_max=15, n_std=5, min_distance=10):
    """
    Detect spots by thresholding a difference-of-Gaussians image.

    Parameters
    ----------
    image : ndarray
        2D image.
    channel : str
        Marker name stored in the "marker" column.
    d_min, d_max : float, optional
        Diameters passed to oic_toolkit.segment.difference_of_gaussians.
    n_std : float, optional
        Threshold, in standard deviations above the median of the DoG image.
    min_distance : float, optional
        Minimum distance between spot centroids, in pixels.

    Returns
    -------
    df : DataFrame
        Columns "centroid-0", "centroid-1", "max_intensity" and "marker".
    """
    diff_img = segment.difference_of_gaussians(image, d_min=d_min, d_max=d_max)
    spot_thresh = np.median(diff_img) + (n_std * np.std(diff_img))

    labels = skimage.measure.label(diff_img > spot_thresh)
    props = skimage.measure.regionprops_table(
        labels, image, properties=("centroid", "max_intensity")
    )

    df = filter_close_regions_from_table(props, min_distance)
    df["marker"] = channel

    return df


def gaussian_2d(coords, amplitude, xo, yo, sigma, offset):
    """
    Single 2D isotropic Gaussian model.

    Parameters
    ----------
    coords : tuple of ndarray
        (x, y) coordinate grids.
    amplitude, xo, yo, sigma, offset : float
        Gaussian parameters.

    Returns
    -------
    ndarray
        Flattened model values.
    """
    x, y = coords
    return (
        offset
        + amplitude
        * np.exp(-(((x - float(xo)) ** 2 + (y - float(yo)) ** 2) / (2 * sigma**2)))
    ).ravel()


def non_max_suppression(df_channel, min_dist=4.0, score_col="intensity"):
    """
    Suppress duplicate spots within min_dist pixels, keeping the highest score.

    Parameters
    ----------
    df_channel : DataFrame
        Spots of one channel with "centroid-0", "centroid-1" and score_col columns.
    min_dist : float, optional
        Minimum distance between spots in pixels, by default 4.0.
    score_col : str, optional
        Column used to rank spots, by default "intensity".

    Returns
    -------
    DataFrame
        Retained spots, sorted by descending score.
    """
    if len(df_channel) <= 1:
        return df_channel

    df_sorted = df_channel.sort_values(by=score_col, ascending=False).copy()
    coords = df_sorted[["centroid-0", "centroid-1"]].to_numpy()

    keep = np.ones(len(df_sorted), dtype=bool)

    for i in range(len(df_sorted)):
        if not keep[i]:
            continue
        dists = np.linalg.norm(coords[i + 1 :] - coords[i], axis=1)
        keep[np.where(dists < min_dist)[0] + (i + 1)] = False

    return df_sorted[keep]


def detect_spots_gaussian_fit(
    image,
    cell_mask,
    channel,
    d_min=1.0,
    d_max=4.0,
    n_std=3.0,
    patch_radius=3,
    r2_threshold=0.70,
    min_distance=4.0,
):
    """
    Detect spots inside cells and refine each with a 2D Gaussian fit.

    Candidates are local maxima of a difference-of-Gaussians image within
    cell_mask. Each is fitted in a (2 * patch_radius + 1) square patch, fits with
    R^2 below r2_threshold are rejected, and duplicates within min_distance are
    removed by non-maximum suppression.

    Parameters
    ----------
    image : ndarray
        2D image of the channel.
    cell_mask : ndarray of int
        Label image; spots are only sought where it is > 0.
    channel : str
        Marker name stored in the "channel" column.
    d_min, d_max : float, optional
        Diameters passed to oic_toolkit.segment.difference_of_gaussians.
    n_std : float, optional
        Peak threshold, in standard deviations above the median of the DoG image.
    patch_radius : int, optional
        Half-width of the fitting patch in pixels.
    r2_threshold : float, optional
        Minimum R^2 of the fit.
    min_distance : float, optional
        Minimum distance between spots in pixels.

    Returns
    -------
    spot_df : DataFrame
        Columns "centroid-0", "centroid-1", "intensity", "sigma", "r2_score",
        "feret_diameter_max" (FWHM in microns), "cell_id" and "channel".
    """
    diff_img = segment.difference_of_gaussians(image, d_min=d_min, d_max=d_max)
    spot_thresh = np.median(diff_img) + (n_std * np.std(diff_img))

    mask_spot = (diff_img > spot_thresh) & (cell_mask > 0)

    local_max_coords = skimage.feature.peak_local_max(
        diff_img,
        min_distance=int(min_distance),
        threshold_abs=spot_thresh,
        labels=mask_spot,
    )

    refined_spots = []

    for r_peak, c_peak in local_max_coords:
        r_min = max(0, r_peak - patch_radius)
        r_max = min(image.shape[0], r_peak + patch_radius + 1)
        c_min = max(0, c_peak - patch_radius)
        c_max = min(image.shape[1], c_peak + patch_radius + 1)

        sub_img = image[r_min:r_max, c_min:c_max]
        if sub_img.size == 0:
            continue

        grid_y, grid_x = np.mgrid[r_min:r_max, c_min:c_max]
        coords_grid = (grid_x, grid_y)

        init_amp = float(image[r_peak, c_peak] - np.min(sub_img))
        init_offset = float(np.min(sub_img))
        p0 = [init_amp, float(c_peak), float(r_peak), 1.2, init_offset]
        bounds = ([0, c_min, r_min, 0.5, 0], [np.inf, c_max, r_max, 3.0, np.inf])

        try:
            popt, _ = curve_fit(
                gaussian_2d,
                coords_grid,
                sub_img.ravel(),
                p0=p0,
                bounds=bounds,
                maxfev=600,
            )
        except (RuntimeError, ValueError):
            continue  # Ignore non-converged fits

        amp_fit, xo_fit, yo_fit, sigma_fit, _ = popt

        y_true = sub_img.ravel().astype(float)
        y_pred = gaussian_2d(coords_grid, *popt)

        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        r2_score = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        if r2_score < r2_threshold:
            continue

        refined_spots.append(
            {
                "centroid-0": yo_fit,
                "centroid-1": xo_fit,
                "intensity": amp_fit,
                "sigma": sigma_fit,
                "r2_score": r2_score,
                "feret_diameter_max": 2.355 * sigma_fit * PIXEL_SIZE_UM,
                "cell_id": int(cell_mask[int(round(yo_fit)), int(round(xo_fit))]),
                "channel": channel,
            }
        )

    spot_df = pd.DataFrame(refined_spots)

    if not spot_df.empty:
        spot_df = non_max_suppression(
            spot_df, min_dist=min_distance, score_col="intensity"
        )

    return spot_df


def cluster_spots_complete_linkage(spot_df, max_diameter):
    """
    Cluster spots from different channels into GVBs.

    Complete-linkage hierarchical clustering in which spots of the same channel are
    never joined, so no cluster has a pairwise distance above max_diameter.

    Parameters
    ----------
    spot_df : DataFrame
        Spots with "centroid-0", "centroid-1" and "channel" columns.
    max_diameter : float
        Maximum pairwise distance within a cluster, in pixels.

    Returns
    -------
    spot_df : DataFrame
        Copy of the input with an added "cluster_id" column.
    """
    spot_df = spot_df.copy()
    coords = spot_df[["centroid-0", "centroid-1"]].to_numpy()
    channels = spot_df["channel"].to_numpy()

    dist_matrix = squareform(pdist(coords, metric="euclidean"))

    # Forbid joining spots of the same channel
    same_channel = channels[:, None] == channels[None, :]
    dist_matrix[same_channel] = 1e9
    np.fill_diagonal(dist_matrix, 0)

    Z = linkage(squareform(dist_matrix), method="complete")
    spot_df["cluster_id"] = fcluster(Z, t=max_diameter, criterion="distance")

    return spot_df


def cluster_spots_meanshift(spot_df, bandwidth):
    """
    Cluster spot centroids with mean shift.

    Parameters
    ----------
    spot_df : DataFrame
        Spots with "centroid-0" and "centroid-1" columns.
    bandwidth : float
        Mean shift bandwidth in pixels.

    Returns
    -------
    labels : ndarray of int
        Cluster label of each spot.
    cluster_centers : ndarray
        (n_clusters, 2) array of (row, col) centres.
    """
    coords = spot_df[["centroid-0", "centroid-1"]].to_numpy()

    ms = MeanShift(bandwidth=bandwidth, bin_seeding=True)
    ms.fit(coords)

    return ms.labels_, ms.cluster_centers_


def get_cluster_centers(spot_df):
    """
    Mean position of each cluster.

    Parameters
    ----------
    spot_df : DataFrame
        Spots with "cluster_id", "centroid-0" and "centroid-1" columns.

    Returns
    -------
    ndarray
        (n_clusters, 2) array of (row, col) centres.
    """
    return spot_df.groupby("cluster_id")[["centroid-0", "centroid-1"]].mean().to_numpy()


def draw_dotted_circles(centers, shape, radius, n_dots=12):
    """
    Draw dotted circles on a blank uint16 image.

    Parameters
    ----------
    centers : ndarray
        (n, 2) array of (row, col) centres.
    shape : tuple of int
        (rows, cols) of the output image.
    radius : int
        Circle radius in pixels.
    n_dots : int, optional
        Number of dots around each circle, by default 12.

    Returns
    -------
    image : ndarray of uint16
        Image with the circles set to 65535.
    """
    image = np.zeros(shape, dtype=np.uint16)

    for cy, cx in centers:
        r_center, c_center = int(round(cy)), int(round(cx))

        rr, cc = skimage.draw.circle_perimeter(r_center, c_center, radius, shape=shape)

        angles = np.arctan2(rr - r_center, cc - c_center)
        dotted_mask = np.sin(n_dots * angles) > 0

        image[rr[dotted_mask], cc[dotted_mask]] = 65535

    return image


def draw_cell_labels(cell_mask, font_scale=0.5):
    """
    Burn each cell's ID into its position on an 8-bit copy of a cell mask.

    Parameters
    ----------
    cell_mask : ndarray of int
        Label image of cells (0 is background).
    font_scale : float, optional
        OpenCV font scale, by default 0.5.

    Returns
    -------
    image : ndarray of uint8
        The mask with each label (the cell ID used in the spot table and in the
        exported file names) written as white text at the cell's centroid. As the
        mask is 8 bit, labels above 255 wrap around.
    """
    image = cell_mask.astype(np.uint8)

    props = skimage.measure.regionprops_table(
        cell_mask, properties=("label", "centroid")
    )

    for label, cy, cx in zip(props["label"], props["centroid-0"], props["centroid-1"]):
        cv2.putText(
            image,
            text=str(label),
            org=(int(cx), int(cy)),  # OpenCV expects (x, y) = (col, row)
            fontFace=cv2.FONT_HERSHEY_SIMPLEX,
            fontScale=font_scale,
            color=255,
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    return image


def draw_spots(coords, shape, radius=1):
    """
    Draw each spot as a filled disk on a blank uint16 image.

    Parameters
    ----------
    coords : ndarray
        (n, 2) array of (row, col) positions.
    shape : tuple of int
        (rows, cols) of the output image.
    radius : float, optional
        Disk radius in pixels, by default 1.

    Returns
    -------
    image : ndarray of uint16
        Image with the disks set to 65535.
    """
    image = np.zeros(shape, dtype=np.uint16)

    for r, c in coords:
        rr, cc = skimage.draw.disk((r, c), radius, shape=shape)
        image[rr, cc] = 65535

    return image


def analyze_registered_images(
    image_dict,
    output_dir,
    nuclear_mask_path=None,
    roi_mask_path=None,
    segment_nuclei=False,
    cell_registration=True,
    export_cells=True,
    gvb_size=6,
    cell_padding=20,
    min_psyn_intensity=450,
):
    """
    Detect spots and cluster GVBs in registered images of two rounds.

    This is everything downstream of the registration of the two rounds: nuclei are
    segmented (or read), optionally restricted to a region of interest, cells
    positive for pSyn are selected, the round 1 channels are optionally re-registered
    to round 2 cell by cell using the DAPI channels, spots are fitted in each spot
    channel, and spots of different channels are clustered into GVBs.

    Parameters
    ----------
    image_dict : dict
        Maps every name in ROUND1_CHANNELS and ROUND2_CHANNELS to an image path, as
        for ImageManager.
    output_dir : str or Path
        Output directory. Written there: spot_data.csv, combined_2.ome.tif and, as
        applicable, cell_masks.tif, cell_shifts.csv and the "cells" folder.
    nuclear_mask_path : str or Path, optional
        Label image of nuclei to read. Not used if segment_nuclei is True.
    roi_mask_path : str or Path, optional
        Region-of-interest mask (e.g. from analysis/qupath/export_roi_mask.groovy).
        Used only if the file exists.
    segment_nuclei : bool, optional
        If True, segment the nuclei with Cellpose on DAPI2 and save cell_masks.tif.
    cell_registration : bool, optional
        If True, re-register the round 1 channels to DAPI2 for each cell.
    export_cells : bool, optional
        If True, write one OME-TIFF per positive cell. Requires cell_registration.
    gvb_size : float, optional
        Maximum diameter of a GVB in pixels, by default 6.
    cell_padding : int, optional
        Pixels around each cell's bounding box for registration and export.
    min_psyn_intensity : float, optional
        Minimum mean pSyn intensity of a cell to be called positive, by default 450.

    Returns
    -------
    df_all_spots : DataFrame
        All spots with their cell and GVB cluster ("cluster_id").
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    manager = ImageManager(image_dict)
    dapi_round2 = manager.get_image("DAPI2")

    # Nuclei, restricted to the region of interest if one was drawn
    if segment_nuclei:
        nuclear_mask = segment_nuclei_cellpose(dapi_round2)
        skimage.io.imsave(output_dir / "cell_masks.tif", nuclear_mask, check_contrast=False)
    else:
        nuclear_mask = skimage.io.imread(nuclear_mask_path)

    if roi_mask_path is not None and Path(roi_mask_path).exists():
        roi_mask = skimage.io.imread(roi_mask_path)
        n_before = len(np.unique(nuclear_mask)) - 1
        nuclear_mask = filter_cells_by_roi(nuclear_mask, roi_mask)
        n_after = len(np.unique(nuclear_mask)) - 1
        print(f"ROI applied: kept {n_after} of {n_before} nuclei")
    else:
        print("No ROI mask found; using the whole image")

    final_cell_mask = make_positive_cell_mask(
        nuclear_mask,
        manager.get_image("pSyn"),
        expand_distance=12.5,
        min_mean_intensity=min_psyn_intensity,
    )

    # Re-register the round 1 channels to round 2, cell by cell. The nuclear mask is
    # in the frame of DAPI2, so round 2 is the reference.
    if cell_registration:
        cell_shifts = register_cells(
            dapi_round2, manager.get_image("DAPI1"), final_cell_mask, padding=cell_padding
        )
        cell_shifts.to_csv(output_dir / "cell_shifts.csv", index=False)

    # Spots in each channel, then GVB clusters
    all_spot_df = []
    for marker in SPOT_CHANNELS:
        image = manager.get_image(marker)

        if cell_registration and marker in ROUND1_CHANNELS:
            image = apply_cell_shifts(
                image, final_cell_mask, cell_shifts, padding=cell_padding
            )

        all_spot_df.append(detect_spots_gaussian_fit(image, final_cell_mask, marker))

    df_all_spots = pd.concat(all_spot_df, ignore_index=True)
    df_all_spots = cluster_spots_complete_linkage(df_all_spots, gvb_size)

    print(f"Number of spots: {len(df_all_spots)}")
    print(f"Number of estimated clusters: {df_all_spots['cluster_id'].nunique()}")

    df_all_spots.to_csv(output_dir / "spot_data.csv", index=False)

    # Combined image: all channels + cell mask + GVB + spots
    cluster_centers = get_cluster_centers(df_all_spots)
    gvb_image = draw_dotted_circles(cluster_centers, dapi_round2.shape, gvb_size)
    spots_image = draw_spots(
        df_all_spots[["centroid-0", "centroid-1"]].to_numpy(), dapi_round2.shape
    )

    channel_names = ROUND1_CHANNELS + ROUND2_CHANNELS + ["Cell mask", "GVB", "Spots"]
    images = [manager.get_image(name) for name in ROUND1_CHANNELS + ROUND2_CHANNELS]
    images += [draw_cell_labels(final_cell_mask), gvb_image, spots_image]

    write_ome_tiff(
        np.stack(images, axis=0), output_dir / "combined_2.ome.tif", channel_names
    )

    if export_cells:
        cell_crops = export_cell_images(
            images,
            channel_names,
            shifted_channels=ROUND1_CHANNELS,
            cell_mask=final_cell_mask,
            shifts=cell_shifts,
            output_dir=output_dir / "cells",
            padding=cell_padding,
        )
        cell_crops.to_csv(output_dir / "cells" / "cell_crops.csv", index=False)
        print(f"Exported {len(cell_crops)} cell images")

    return df_all_spots


def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(
        description="Estimate and correct shading across a directory of image tiles."
    )

    # Required arguments
    parser.add_argument(
        "-i",
        "--input-dir",
        type=Path,
        required=True,
        help="Path to the directory containing raw input images.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        required=True,
        help="Path to save corrected output images and shading map.",
    )

    # Optional arguments
    parser.add_argument(
        "-p",
        "--pattern",
        type=str,
        default=None,
        help="File pattern of a single channel to correct, e.g. '*_w1.TIF'. If not "
        "given, every channel in the input directory is corrected.",
    )

    args = parser.parse_args()

    # Execute main workflow
    if args.pattern is None:
        correct_all(args.input_dir, args.output_dir)
    else:
        correct_shading(
            data_dir=args.input_dir,
            file_pattern=args.pattern,
            output_dir=args.output_dir,
        )


if __name__ == "__main__":
    main()
