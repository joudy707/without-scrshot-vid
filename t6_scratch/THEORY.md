# T6 — Short Theory Answers

**Why does NCC tolerate lighting changes better than SSD?**
SSD compares raw pixel intensities, so adding a constant brightness or changing contrast changes the distance even when the letter shape is the same. NCC subtracts the mean and divides by the standard deviation, so brightness shifts and contrast scaling cancel out.

**Why normalize points before DLT?**
Pixel coordinates are large and unevenly scaled, so the DLT matrix is poorly conditioned. Translating the centroid to the origin and scaling the mean distance to √2 balances the two coordinates and keeps the SVD solution stable.

**Why inverse warping with bilinear interpolation?**
Inverse warping loops over destination pixels and looks up the source, so every output pixel is filled (no holes). Bilinear interpolation blends the four nearest source pixels, avoiding the blocky aliasing of nearest-neighbor sampling.

**Why does RANSAC handle outliers?**
It fits a minimal 4-point model, counts inliers under a reprojection threshold, and repeats with random samples. A sample of clean points gives a good model; outlier samples are rejected, so a few bad matches do not break the estimate.

**Morphology and connected components.**
Erosion shrinks foreground (minimum filter), dilation grows it (maximum filter). Opening (erode then dilate) removes small objects; closing (dilate then erode) fills small holes. Connected components assigns one label per foreground blob; the two-pass union-find version records provisional labels, merges equivalent labels, then compacts the roots into 1..N labels and computes area, box, and centroid.
