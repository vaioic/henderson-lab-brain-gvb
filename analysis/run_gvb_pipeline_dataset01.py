"""
Run the downstream GVB analysis (shared.gvb_analyzer.analyze_registered_images) on
Dataset 1.

Run from the analysis folder (paths are relative to it).
"""

from pathlib import Path

from shared import gvb_analyzer

# Re-register round 1 to round 2 cell by cell using the DAPI channels
REGISTER_CELLS = True

# True: segment nuclei with Cellpose on DAPI2 and save cell_masks.tif.
# False: read the existing masks (cell_masks_path).
SEGMENT_NUCLEI = False
cell_masks_path = Path(r"../processed/2026-08-26 Dev/cell_masks.tif")

output_dir = Path(r"../processed/refactor_check_2")

# Region of interest exported from QuPath (analysis/qupath/export_roi_mask.groovy) for
# combined_2.ome.tif. Used only if the file exists.
roi_mask_path = output_dir / "roi_masks" / "combined_2_roi_mask.tif"

# Round 1 (plate 4536), registered
reg_dir = Path(
    r"../processed/20260814_registered_images/AW GVB AM1c-s11 010426_Plate_4536_registered"
)
# Round 2 (plate 4555), registered and warped onto round 1
warped_dir = Path(r"../test/warped_dataset_output_4555_2")

image_dict = {
    "pSyn": reg_dir / "AW GVB AM1c-s11 010426_A01_channel0.tif",
    "DAPI1": reg_dir / "AW GVB AM1c-s11 010426_A01_channel1.tif",
    "pTau": reg_dir / "AW GVB AM1c-s11 010426_A01_channel2.tif",
    "CHMP2B": reg_dir / "AW GVB AM1c-s11 010426_A01_channel3.tif",
    "LAMP1": warped_dir / "warped_AM1c-s11-r002_A01_channel0.tif",
    "DAPI2": warped_dir / "warped_AM1c-s11-r002_A01_channel1.tif",
    "pMARK": warped_dir / "warped_AM1c-s11-r002_A01_channel2.tif",
    "CK1delta": warped_dir / "warped_AM1c-s11-r002_A01_channel3.tif",
}

gvb_analyzer.analyze_registered_images(
    image_dict,
    output_dir,
    nuclear_mask_path=cell_masks_path,
    roi_mask_path=roi_mask_path,
    segment_nuclei=SEGMENT_NUCLEI,
    cell_registration=REGISTER_CELLS,
    export_cells=REGISTER_CELLS,
)
