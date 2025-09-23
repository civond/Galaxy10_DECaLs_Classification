import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.callbacks import Callback, EarlyStopping
import pandas as pd
from sklearn.model_selection import train_test_split
import h5py

from utils.get_transforms import get_transforms
from utils.dataset import GalaxyDataset



num_epochs = 50

def main():
    # Load the HDF5 file
    file_path = "Galaxy10_DECals.h5"
    with h5py.File(file_path, "r") as f:
        images = f['images'][:]        # Galaxy images
        labels = f['ans'][:]           # Class labels
        ra = f['ra'][:]                # Right Ascension
        dec = f['dec'][:]              # Declination
        redshift = f['redshift'][:]    # Redshift

    # Split dataset (80% train, 20% validation)
    train_images, val_images, train_labels, val_labels = train_test_split(
        images, 
        labels, 
        test_size=0.2, 
        random_state=42, 
        stratify=labels
    )

    [train_transform, val_transform] = get_transforms()

    train_ds = GalaxyDataset(
        images=train_images, 
        labels=train_labels,
        transform=train_transform
        )
    val_ds = GalaxyDataset(
        images=val_images, 
        labels=val_labels,
        transform=val_transform
        )

    training_loss = []
    training_acc = []
    validation_loss = []
    validation_acc = []

    class EpochMetricsLogger(Callback):
        def on_epoch_end(self, epoch, logs=None):
            # logs contains the metrics for this epoch
            training_loss.append(logs['loss'])
            training_acc.append(logs['accuracy'])
            validation_loss.append(logs['val_loss'])
            validation_acc.append(logs['val_accuracy'])
            
            # Optional: print
            print(f"Epoch {epoch+1}/{num_epochs}")
            print(f"  Train Loss: {logs['loss']:.4f}, Train Acc: {logs['accuracy']:.4f}")
            print(f"  Valid Loss: {logs['val_loss']:.4f}, Valid Acc: {logs['val_accuracy']:.4f}")

    early_stop = EarlyStopping(
        monitor='val_loss',     # metric to monitor
        patience=5,             # number of epochs with no improvement to wait
        restore_best_weights=True,  # revert to the best weights after stopping
        verbose=1
    )

    # Create model
    model = models.Sequential()
    print(model)

    base_model = EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(256, 256, 3)
    )
    base_model.trainable = False

    model.add(base_model)
    model.add(layers.GlobalMaxPooling2D())
    model.add(layers.Dense(512, activation="relu"))
    model.add(layers.Dense(10, activation="softmax"))
    model.summary()

    # Configure optimizer
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=1e-4,
        beta_1=0.9,
        beta_2=0.999,
        epsilon=1e-8
    )

    # Compile
    model.compile(
        optimizer=optimizer,
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=num_epochs,
        callbacks=[EpochMetricsLogger(), early_stop],
        verbose=1
    )

    model.export("efficientnet_galaxy")
    model.save_weights('./checkpoints/my_checkpoint')

    df = pd.DataFrame({
            "training_loss": training_loss,
            "training_acc": training_acc,
            "validation_loss": validation_loss,
            "validation_acc": validation_acc
        })
    df.to_csv("tf_training_metrics_normal.csv", index=False)


if __name__ == "__main__":
    main()