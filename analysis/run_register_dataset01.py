"""
Register the two imaging rounds of Dataset 1 using their stitched DAPI images.

1. A global shift is measured on the DAPI images and all channels are cropped to the
   region the two rounds share.
2. A local B-spline warp, also estimated on DAPI, is applied to every channel of
   round 2.

The outputs are the inputs of run_gvb_pipeline_dataset01.py. Run from the analysis
folder (paths are relative to it). Each list holds the stitched images of one round in
channel order, with the DAPI channel at DAPI_INDEX.
"""

from pathlib import Path

from shared import gvb_analyzer

DAPI_INDEX = 1

stitched_dir = Path(r"../processed/shading_corrected")
output_dir = Path(r"../processed/registered_images")

# Round 1 (target)
round1_dir = stitched_dir / "AW GVB AM1c-s11 010426_Plate_4536_tiled"
round1_images = [
    round1_dir / f"AW GVB AM1c-s11 010426_A01_channel{i}.tif" for i in range(1, 5)
]

# Round 2 (moving)
round2_dir = stitched_dir / "AM1c-s11-r002_Plate_4555_tiled"
round2_images = [round2_dir / f"AM1c-s11-r002_A01_channel{i}.tif" for i in range(1, 5)]

# 1. Global shift and crop to the common region
round1_cropped, round2_cropped = gvb_analyzer.register_rounds_global(
    round1_images, round2_images, output_dir, dapi_index=DAPI_INDEX
)

# 2. Local warp of round 2 onto round 1
gvb_analyzer.warp_moving_images(
    fixed_dapi_path=round1_cropped[DAPI_INDEX],
    moving_dapi_path=round2_cropped[DAPI_INDEX],
    moving_paths=round2_cropped,
    output_dir=output_dir / "moving_warped",
)
