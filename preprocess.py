import h5py
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
import albumentations as A
from tensorflow.keras.applications.efficientnet import preprocess_input
#import tensorflow_model_optimization as tfmot

# Load the HDF5 file
file_path = "Galaxy10_DECals.h5"
with h5py.File(file_path, "r") as f:
    images = f['images'][:]        # Galaxy images
    labels = f['ans'][:]           # Class labels
    ra = f['ra'][:]                # Right Ascension
    dec = f['dec'][:]              # Declination
    redshift = f['redshift'][:]    # Redshift


# Split dataset (e.g., 80% train, 20% validation)
train_images, val_images, train_labels, val_labels = train_test_split(
    images, 
    labels, 
    test_size=0.2, 
    random_state=42, 
    stratify=labels
)

# Training augmentations
train_transform = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.RandomRotate90(p=0.5),
    A.ShiftScaleRotate(shift_limit=0.1, scale_limit=0.1, rotate_limit=30, p=0.5),
])

# Validation augmentations (only normalization)
val_transform = A.Compose([
])


print(train_images.shape)
print(train_labels.shape)

"""# Choose the class you want to visualize
target_class = 1  # for example, class 2

# Find indices of galaxies with the target class
indices = np.where(labels == target_class)[0]

# How many to show
num_to_show = min(5, len(indices))  # show up to 5

plt.figure(figsize=(15, 3))
for i in range(num_to_show):
    idx = indices[i]
    plt.subplot(1, num_to_show, i+1)
    plt.imshow(images[idx])
    plt.axis('off')
    plt.title(f"Class: {labels[idx]}\nRA:{ra[idx]:.2f}, DEC:{dec[idx]:.2f}\nz={redshift[idx]:.3f}")
plt.show()"""