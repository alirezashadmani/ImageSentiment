import os
import tensorflow as tf
from pathlib import Path
from .dataset import EmotionDatasetGenerator
from .model import build_vgg16_classifier

def train_emotion_model(images_dir, labels_csv, yolo_csv, output_dir="checkpoints", 
                        batch_size=32, epochs=20, fine_tune=False):
    """
    Trains the VGG16 emotion classifier with proper early stopping and checkpointing.
    """
    # 1. Setup Data Pipeline
    print("Initializing Data Generator...")
    data_gen = EmotionDatasetGenerator(images_dir, labels_csv, yolo_csv)
    dataset = data_gen.get_dataset(batch_size=batch_size)
    
    # Optional: Split into train/validation manually (taking first 80% as train)
    # Note: A static split is usually better to prevent data leakage, 
    # but for simplicity we rely on the dataset's generator logic.
    dataset_size = len(data_gen.merged_data)
    train_size = int(0.8 * (dataset_size // batch_size))
    
    train_dataset = dataset.take(train_size)
    val_dataset = dataset.skip(train_size)
    
    # 2. Build Model
    print("Building Model...")
    model = build_vgg16_classifier(fine_tune=fine_tune)
    
    # 3. Setup Callbacks
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    checkpoint_path = os.path.join(output_dir, "best_emotion_vgg16.h5")
    
    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=checkpoint_path,
            save_best_only=True,
            monitor='val_loss',
            mode='min',
            verbose=1
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.TensorBoard(log_dir="./logs")
    ]
    
    # 4. Train
    print("Starting Training...")
    history = model.fit(
        train_dataset,
        validation_data=val_dataset,
        epochs=epochs,
        callbacks=callbacks
    )
    
    return model, history

if __name__ == "__main__":
    # Example usage for CLI based training
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--labels_csv", required=True)
    parser.add_argument("--yolo_csv", required=True)
    parser.add_argument("--fine_tune", action="store_true")
    
    args = parser.parse_args()
    
    train_emotion_model(
        images_dir=args.images_dir,
        labels_csv=args.labels_csv,
        yolo_csv=args.yolo_csv,
        fine_tune=args.fine_tune
    )
