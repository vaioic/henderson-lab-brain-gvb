/**
 * Export the annotations of the current image as a full-resolution label TIFF.
 *
 * Every annotation becomes a region in the mask: 0 is outside all annotations and
 * each annotation gets its own integer label (1, 2, ...), whatever its class. Use
 * "> 0" for "inside the region of interest".
 *
 * Open the image whose pixel grid the analysis uses (e.g. combined_2.ome.tif, which
 * shares the frame of the nuclear mask), draw the ROI annotation(s), then run this
 * script. The mask is written to <image folder>/roi_masks/<image name>_roi_mask.tif at
 * downsample 1, so it has the same width and height as the image. No QuPath project
 * is needed. To write elsewhere, set OUTPUT_DIR below.
 *
 * Written for QuPath 0.5 and later.
 */

import qupath.lib.common.ColorTools
import qupath.lib.images.servers.LabeledImageServer

// Folder for the mask. Leave as null to use a "roi_masks" folder next to the image file.
def OUTPUT_DIR = null

def imageData = getCurrentImageData()
def server = imageData.getServer()

if (getAnnotationObjects().isEmpty()) {
    throw new IllegalStateException("The current image has no annotations to export.")
}

// Output file: <output folder>/<image name>_roi_mask.tif
def imageName = GeneralTools.stripExtension(server.getMetadata().getName())
imageName = imageName.replace(".ome", "")

if (OUTPUT_DIR == null) {
    def imageFile = new File(server.getURIs().iterator().next())
    OUTPUT_DIR = buildFilePath(imageFile.getParent(), "roi_masks")
}
mkdirs(OUTPUT_DIR)
def outputPath = buildFilePath(OUTPUT_DIR, imageName + "_roi_mask.tif")

// Label image in which each annotation has its own integer label
def labelServer = new LabeledImageServer.Builder(imageData)
    .backgroundLabel(0, ColorTools.BLACK)
    .useInstanceLabels()
    .downsample(1.0)
    .multichannelOutput(false)
    .build()

writeImage(labelServer, outputPath)

print "Exported " + getAnnotationObjects().size() + " annotation(s) as a " +
    server.getWidth() + " x " + server.getHeight() + " mask to: " + outputPath
