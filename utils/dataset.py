import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.utils import to_categorical

class GalaxyDataset(tf.keras.utils.Sequence):
    def __init__(self, images, labels, transform=None, batch_size=32, shuffle=True):
        self.images = images
        self.labels = labels
        self.labels = to_categorical(self.labels, num_classes=10)

        self.transform = transform
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indices = np.arange(len(images))
        self.on_epoch_end()
    
    def __len__(self):
        return len(self.images) // self.batch_size
    
    def __getitem__(self, index):
        batch_indices = self.indices[index*self.batch_size:(index+1)*self.batch_size]
        batch_images = []
        batch_labels = []

        for i in batch_indices:
            img = self.images[i]
            label = self.labels[i]
            
            # Apply Albumentations (if any)
            if self.transform:
                img = self.transform(image=img)["image"]
            
            # EfficientNet preprocessing
            img = preprocess_input(img.astype("float32"))
            
            batch_images.append(img)
            batch_labels.append(label)
        
        return tf.convert_to_tensor(np.stack(batch_images)), tf.convert_to_tensor(batch_labels)
    
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indices)