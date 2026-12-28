import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# Image paths
base_path = Path(__file__).parent
image_path = base_path / "images" / "particles.png"
output_path = base_path / "outputs"
output_path.mkdir(exist_ok=True)

# Load original coloured image
image = cv2.imread(str(image_path))

if image is None:
    print("Image not found!")
    exit()

print("Original image loaded:", image.shape)

# Grayscale conversion
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# Binary thresholding (particles become white)
_, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV)

# Noise removal using Morphological Opening
kernel = np.ones((3, 3), np.uint8)
cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

# Distance Transform
distance = cv2.distanceTransform(cleaned, cv2.DIST_L2, 5)

# Sure Foreground: threshold each blob separately,
# so that small particles are not lost
local_max = cv2.dilate(distance, np.ones((9, 9), np.uint8))
peaks = (distance >= local_max - 0.001) & (distance > 4)
sure_fg = np.uint8(peaks) * 255
sure_fg = cv2.dilate(sure_fg, kernel)

# Sure Background and Unknown Region
sure_bg = cv2.dilate(cleaned, kernel, iterations=3)
unknown = cv2.subtract(sure_bg, sure_fg)

# Marker Generation
_, markers = cv2.connectedComponents(sure_fg)
markers = markers + 1
markers[unknown == 255] = 0

# Watershed Algorithm
markers = cv2.watershed(image, markers)
# Particle Size Measurement

particle_data = []

for label in np.unique(markers):

    if label <= 1:
        continue

    # Create mask for individual particle
    particle_mask = np.uint8(markers == label)

    # Calculate particle area in pixels
    area = np.sum(particle_mask)

    # Calculate equivalent circular diameter
    diameter = 2 * np.sqrt(area / np.pi)

    particle_data.append({
        "Particle ID": len(particle_data)+1,
        "Area (pixels)": area,
        "Diameter (pixels)": diameter
    })

print("Particle measurement completed!")
import pandas as pd

df = pd.DataFrame(particle_data)

df.to_csv(
    output_path / "particle_measurements.csv",
    index=False
)

print(df)
print("Particle measurements saved!")
# Pixel-to-Micron Calibration

microns_per_pixel = 0.5  # Initial sample calibration value

df["Diameter (microns)"] = (
    df["Diameter (pixels)"] * microns_per_pixel
)

df["Area (microns^2)"] = (
    df["Area (pixels)"] * (microns_per_pixel ** 2)
)

df.to_csv(
    output_path / "particle_measurements.csv",
    index=False
)

print("Calibration completed!")
print(df)
# Particle Size Statistics

diameters = df["Diameter (microns)"].values

# Average particle diameter
average_diameter = np.mean(diameters)

# D10, D50 and D90
D10 = np.percentile(diameters, 10)
D50 = np.percentile(diameters, 50)
D90 = np.percentile(diameters, 90)

print("\nParticle Size Statistics")
print("------------------------")

print("Average Diameter:", average_diameter, "microns")
print("D10:", D10, "microns")
print("D50:", D50, "microns")
print("D90:", D90, "microns")
# Particle Size Distribution Graph

plt.figure(figsize=(10, 6))

plt.hist(
    diameters,
    bins=10,
    edgecolor="black"
)
# D10, D50 and D90 reference lines

plt.axvline(D10, color="blue", linestyle="--", label="D10")
plt.axvline(D50, color="green", linestyle="--", label="D50")
plt.axvline(D90, color="red", linestyle="--", label="D90")

plt.legend()

plt.xlabel("Particle Diameter (microns)")
plt.ylabel("Number of Particles")
plt.title("Particle Size Distribution")

plt.grid(axis="y", alpha=0.3)

plt.savefig(
    output_path / "particle_size_distribution.png"
)

plt.show()

print("Particle Size Distribution Graph completed!")

# Draw a boundary around each separated particle on the original image
result = image.copy()
particle_count = 0

for label in np.unique(markers):
    if label <= 1:  # -1 = boundary lines, 1 = background
        continue

    particle_mask = np.uint8(markers == label) * 255
    contours, _ = cv2.findContours(
        particle_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    cv2.drawContours(result, contours, -1, (0, 0, 255), 2)
    particle_count += 1

print("Total particles detected:", particle_count)

# Save images
distance_display = cv2.normalize(
    distance, None, 0, 255, cv2.NORM_MINMAX
).astype(np.uint8)

images_to_save = {
    "original.png": image,
    "grayscale.png": gray,
    "binary.png": binary,
    "cleaned.png": cleaned,
    "distance_transform.png": distance_display,
    "sure_foreground.png": sure_fg,
    "sure_background.png": sure_bg,
    "unknown_region.png": unknown,
    "detected_particles.png": result,
}

for name, img in images_to_save.items():
    cv2.imwrite(str(output_path / name), img)

# Display all 9 images in one window
plt.figure(figsize=(15, 10))

for position, (name, img) in enumerate(images_to_save.items(), start=1):
    plt.subplot(3, 3, position)
    if img.ndim == 3:  # colour image: convert BGR to RGB
        plt.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    else:
        plt.imshow(img, cmap="gray", vmin=0, vmax=255)
    plt.title(name.replace(".png", ""))
    plt.axis("off")

plt.tight_layout()
plt.show()

print("Image processing completed!")
