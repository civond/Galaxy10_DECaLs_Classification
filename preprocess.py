import h5py
import numpy as np
import matplotlib.pyplot as plt

# Load the HDF5 file
file_path = "Galaxy10_DECals.h5"
with h5py.File(file_path, "r") as f:
    images = f['images'][:]        # Galaxy images
    labels = f['ans'][:]           # Class labels

# Find one image per class
num_classes = 10
fig, axes = plt.subplots(2, 5, figsize=(15, 6))  # 2 rows, 5 columns


names = ["Disturbed Galaxies", 
         "Merging Galaxies", 
         "Round Smooth Galaxies",
         "In-between Round Smooth Galaxies",
         "Cigar Shaped Smooth Galaxies",
         "Barred Spiral Galaxies",
         "Unbarred Tight Spiral Galaxies",
         "Unbarred Loose Spiral Galaxies",
         "Edge-on Galaxies without Bulge",
         "Edge-on Galaxies with Bulge"]

for c in range(num_classes):
    # Get first index of class c
    idx = np.where(labels == c)[0][0]
    img = images[idx]
    
    # Plot
    ax = axes[c // 5, c % 5]
    if img.shape[-1] == 1:
        ax.imshow(img.squeeze(), cmap='gray')  # grayscale
    else:
        ax.imshow(img)  # color
    ax.set_title(names[c])
    ax.axis('off')

plt.tight_layout()
plt.show()
