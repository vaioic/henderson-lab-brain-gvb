# GVB particle analysis (Henderson Lab)

This project is to build an image analysis pipeline to analyze images of granulovacuolar
degeneration bodies (GVB), acquired using serial staining and imaging.

## Overview

The analysis takes the raw image tiles from two rounds of staining and imaging and
produces a table of spots and GVBs for each positive cell:

1. **Shading correction** of every tile, separately for each channel (Python).
2. **Stitching** of the corrected tiles in Fiji. Stitching is done on the DAPI channel;
   the *same* stitching parameters are then applied to the other channels.
3. Each channel of each round is stitched separately, giving one large image per
   channel.
4. **Registration** of the two rounds using their DAPI images (Python).
5. **Nuclei detection** with Cellpose on the DAPI image (Python).
6. **Spot detection and GVB clustering** (Python).

See [Running the pipeline](#running-the-pipeline) for the commands.

## Usage

To process the images, this project utilizes several different tools:

* Fiji/ImageJ with the **Image Stitching** package (Version 3.1.9)
* Python (Version 3.14)
* Optional: [QuPath](https://qupath.github.io/) (0.5 or later) to draw a region of
  interest

### Image acquisition

Sequentially stained samples must typically be registered (aligned) to account for
translational shifts. To do this, each image round must have a DAPI channel that can be
used for registration.

The original dataset was acquired using an ImageXpress Confocal HT.ai (Molecular
Devices). For this project, the individual image for each tile is required - do not tile
the final image.

It is also expected that the filename for each tile has the following pattern:

``<filename>_s<tile>_w<channel>.TIF``

For example: ``AM1c-s11-r002_A01_s1_w2.TIF``

### Setup and installation

#### Using uv (Recommended)

This project uses [uv](https://docs.astral.sh/uv/) to manage virtual environments and dependencies. 

1. Install ``uv``
    * **macOS or Linux:** ``curl -LsSf https://astral.sh/uv/install.sh | sh``
    * **Windows:** ``powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"``
    
    To check if you have ``uv`` installed, open a terminal and run ``uv --version``.

2. Clone the repository
   ```bash
   git clone git@github.com:vaioic/henderson-lab-brain-gvb.git
   cd henderson-lab-brain-gvb
   ```

3. Sync the environment (this will setup the correct virtual environment and dependencies)
   ```bash
   uv sync
   ```

4. Run the pipeline (see [Running the pipeline](#running-the-pipeline)).

   Note: ``oic-toolkit`` is installed from a local path (see ``pyproject.toml``), so
   that toolbox must be present at the path listed there.

#### Using venv and pip

1. Clone the repository
   ```bash
   git clone git@github.com:vaioic/henderson-lab-brain-gvb.git
   cd henderson-lab-brain-gvb
   ```

2. Create a virtual environment
   ```bash
   python -m venv venv
   ```

3. Activate the environment
   ```bash
   # macOS/Linux
   source ./venv/bin/activate

   # Windows (PowerShell)
   .\venv\Scripts\Activate.ps1
   ```

4. Install the repository as an editable module
   ```bash
   python -m pip install -e .
   ```

5. Run the pipeline (see [Running the pipeline](#running-the-pipeline)), replacing
   ``uv run python`` with ``python``.

## Running the pipeline

The scripts in ``analysis/`` use paths relative to the ``analysis`` folder, so run them
from there. Edit the paths at the top of each script for your dataset.

### 1. Shading correction

The original dataset exhibited strong vignetting along the edge of each tile. The
pipeline corrects this by stacking the tiles to estimate the shading, then applying a
correction to each tile. The shading is different for each channel, so every channel is
corrected separately. Run this once for each round:

```bash
uv run python -m shared.gvb_analyzer -i "..\data\Dataset 1\raw\AM1c-s11-r002_Plate_4555\TimePoint_1" -o "../processed/shading_corrected/AM1c-s11-r002_Plate_4555"
```

This writes one folder per channel, named ``<filename>_channel<N>`` (for example
``AM1c-s11-r002_A01_channel2``), containing the corrected tiles ``img_01.tif``,
``img_02.tif``, ... and the estimated ``shading.tiff``. To correct a single channel, add
``-p "*_w1.TIF"`` (changing the channel number). For help:

```bash
uv run python -m shared.gvb_analyzer --help
```

### 2. Stitching in Fiji

Follow [Stitching the large image](#stitching-the-large-image) below for each round.
Save each stitched channel as its own single-channel TIFF, for example
``AM1c-s11-r002_A01_channel2.tif``.

### 3. Registration of the two rounds

Edit the image paths in ``analysis/run_register_dataset01.py`` (the stitched images of
each round, in channel order; the DAPI channel is selected with ``DAPI_INDEX``), then:

```bash
cd analysis
uv run python run_register_dataset01.py
```

This calls two functions from ``shared.gvb_analyzer``:

* ``register_rounds_global`` measures the shift between the DAPI images and crops all
  channels of both rounds to their common region (``target_cropped`` and
  ``moving_cropped`` folders, plus ``global_shift.txt``).
* ``warp_moving_images`` estimates a local B-spline warp from the DAPI images and applies
  it to every channel of the second round (``moving_warped`` folder).

### 4. Region of interest (optional)

If part of the tissue should be excluded, draw the region in QuPath and export it:

1. Open one of the registered images (they all share the same pixel grid) in QuPath and
   draw one or more annotations around the region to keep.
2. Open ``analysis/qupath/export_roi_mask.groovy`` in the QuPath script editor and run
   it. The mask is saved as ``<image name>_roi_mask.tif`` in a ``roi_masks`` folder next
   to the image (change ``OUTPUT_DIR`` in the script to save elsewhere).
3. Set ``roi_mask_path`` in ``analysis/run_gvb_pipeline_dataset01.py`` to that file.

Nuclei whose centre is outside the annotations are excluded. If the file does not
exist, the whole image is used.

### 5. Nuclei detection and GVB analysis

Edit the image paths in ``analysis/run_gvb_pipeline_dataset01.py``. The first time,
set ``SEGMENT_NUCLEI = True`` so that Cellpose segments the nuclei on the round 2 DAPI
image (this can take a while on CPU) and writes ``cell_masks.tif`` to the output folder.
For later runs, point ``cell_masks_path`` at that file and set ``SEGMENT_NUCLEI = False``.
Then:

```bash
cd analysis
uv run python run_gvb_pipeline_dataset01.py
```

The script calls ``shared.gvb_analyzer.analyze_registered_images``, which:

1. Segments the nuclei (or reads an existing mask) and removes those outside the region
   of interest.
2. Expands the nuclei to cells and keeps those positive for pSyn (mean intensity of at
   least 450).
3. Re-registers the round 1 channels to the round 2 DAPI separately for each positive
   cell, correcting local shifts left after step 3 (``register_cells`` and
   ``apply_cell_shifts``).
4. Detects spots in the pTau, CHMP2B, pMARK and CK1delta channels by a Gaussian fit
   within each cell.
5. Clusters spots from different channels into GVBs (complete linkage, maximum diameter
   ``gvb_size`` pixels), never joining two spots of the same channel.

It can also be used directly:

```python
from shared import gvb_analyzer

df_spots = gvb_analyzer.analyze_registered_images(
    image_dict,  # names in ROUND1_CHANNELS and ROUND2_CHANNELS -> image paths
    "../processed/my_output",
    nuclear_mask_path="../processed/cell_masks.tif",
)
```

Output files:

* ``spot_data.csv``: one row per spot, with its position, intensity, size, channel,
  cell (``cell_id``) and GVB (``cluster_id``).
* ``combined_2.ome.tif``: all channels plus the cell mask (with each cell's ID written on
  it), GVBs and spots.
* ``cells/cell_<id>.ome.tif``: the same channels cropped around each positive cell, with
  round 1 registered to round 2; ``cells/cell_crops.csv`` gives each crop's position.
* ``cell_shifts.csv``: the shift applied to each cell.
* ``cell_masks.tif``: nuclear mask, if segmented in this run.

Channel names are ``pSyn, DAPI1, pTau, CHMP2B`` for round 1 and
``LAMP1, DAPI2, pMARK, CK1delta`` for round 2.

## Stitching the large image

To obtain the final stitched large image, we stitch on the DAPI image. The resulting
stitching coordinates must be saved, then applied to the remaining channels of the
dataset.

For the DAPI channel:

1. In Fiji, open the Stitching plugin: **Plugins** > **Stitching** > **Grid/Collection
   stitching**

2. In the dialog box, set the following:
   - Type: **Grid: row-by-row**
   - Order: **Right & Down**
   - Click **Ok**

3. In the next dialog box, set the following:
  - Grid size x: **7** (See note below)
  - Grid size y: **9**
  - Tile overlap: **20%**
  - Directory: Click on **Browse** to select the directory with the shading corrected
    DAPI tiles
  - File names for files: **img_{ii}.tif**
  - Check **Compute overlap**
  - Image output: **Write to disk**
  - Leave all other settings as default/unchecked
  - Click **OK**

4. In the next dialog box, click **Browse** and select the directory to save the
   stitched large image. Click **OK** to start the stitching.

5. Open the stitched file and check the final result looks good without significant cell
   shearing.

6. Copy the ``TileConfiguration.txt`` and ``TileConfiguration.registered.txt`` to the
   other folders.

Note: The number of X and Y tiles can be obtained from the HTD-file supplied with the
images. HTD-file can be opened using a text editor. Search for XSites and YSites.

For the remaining channels:

1. In Fiji, open the Stitching plugin: **Plugins** > **Stitching** > **Grid/Collection
   stitching**

2. In the dialog box, set the following:
   - Type: **Positions from file**
   - Order: **Defined by TileConfiguration**
   - Click **Ok**

3. In the next dialog box, set the following:
  - Directory: Click on **Browse** to select the directory with the shading corrected tiles
  - Layout file: **TileConfiguration.txt**
  - Check **Compute overlap**
  - Image output: **Write to disk**
  - Leave all other settings as default/unchecked
  - Click **OK**. 

4. In the next dialog box, click **Browse** and select the directory to save the
   stitched large image. Click **OK** to start the stitching.

Repeat the whole procedure for the second round.


## Issues

If you encounter any issues with running the code or have any questions, please create an [Issue](https://github.com/vaioic/henderson-lab-brain-gvb/issues) or send an email to opticalimaging@vai.org. If you are reporting a bug, please include any error messages to aid with troubleshooting.

## License

This project is licensed under the GPLv3 License. See the [LICENSE](LICENSE) file for details.

## Citing & Acknowledgements

This repository is publicly available for open-source use, but it is developed and maintained by the Optical Imaging Core at the Van Andel Institute. If code from this repository contributed to data used in a publication, abstract, or presentation, please cite and acknowledge our work based on your affiliation:

### For External Users
Please cite this repository and acknowledge the author(s) in your publication's materials, methods, or acknowledgements section:
> "Image analysis pipelines were adapted from open-source tools developed by the Optical Imaging Core at the Van Andel Institute (GitHub:[henderson-lab-brain-gvb](https://github.com/vaioic/henderson-lab-brain-gvb))."

If you require custom adjustments or advanced analysis support, please contact us at opticalimaging@vai.org.

### For Internal Users & Close Collaborators
If you are an internal researcher or an external collaborator working directly with our staff, please include our Research Resource Identifier (RRID) in your materials and methods section:
> "Image analysis and data processing were performed in collaboration with the Optical Imaging Core at the Van Andel Institute (RRID:SCR_021968)."

Please review the Acknowledgement and Authorship Guidelines on [VAI's Core Technology and Services website](https://vanandelinstitute.sharepoint.com/sites/Cores/SitePages/Acknowledgements-and-Authorship.aspx)

### Contributors
<a href="https://github.com/vaioic/henderson-lab-brain-gvb/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=vaioic/henderson-lab-brain-gvb" />
</a>

## Changelog

### Unreleased
* Added registration (``register_rounds_global``, ``warp_moving_images``), Cellpose nuclei
  detection, region-of-interest filtering, per-cell re-registration, per-cell image export
  and ``analyze_registered_images`` to ``shared.gvb_analyzer``
* The shading correction CLI now corrects all channels unless ``-p`` is given

### v0.0.1 (2026-06-15)
* Initial commit with preliminary code ([OIC-320](https://varioic.atlassian.net/browse/OIC-320))