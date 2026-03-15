import os
import cv2
import pandas as pd
import numpy as np
import tensorflow as tf
from pathlib import Path

def parse_ground_truth(txt_path, output_csv_path):
    """
    Parses the space-separated Emotion6 ground truth text file into a formatted CSV.
    """
    columns = [
        'Image_filename', 'Valence', 'Arousal', 'Anger_prob', 'Disgust_prob', 
        'Fear_prob', 'Joy_prob', 'Sadness_prob', 'Surprise_prob', 'Neutral_prob'
    ]
    df = pd.read_csv(txt_path, sep=' ', names=columns, skiprows=1)
    df.to_csv(output_csv_path, index=False)
    print(f"Ground truth saved to {output_csv_path}")
    return df

class EmotionDatasetGenerator:
    """
    Generates tf.data.Dataset on-the-fly from YOLO crops to prevent Out-Of-Memory errors.
    """
    def __init__(self, images_dir, labels_csv, yolo_csv, image_size=(224, 224)):
        self.images_dir = Path(images_dir)
        self.image_size = image_size
        
        # Load and merge dataframes
        self.labels = pd.read_csv(labels_csv)
        self.yolo = pd.read_csv(yolo_csv)
        
        # Merge on the shared image filename
        # Renaming for consistency: in yolo output it was 'im_name'
        if 'im_name' in self.yolo.columns:
            self.yolo = self.yolo.rename(columns={'im_name': 'Image_filename'})
            
        self.merged_data = pd.merge(self.labels, self.yolo, on='Image_filename')
        
        # Target classes to predict
        self.emotion_cols = [
            'Anger_prob', 'Disgust_prob', 'Fear_prob', 'Joy_prob', 
            'Sadness_prob', 'Surprise_prob', 'Neutral_prob'
        ]

    def _generator(self):
        """
        Python generator that yields (image_crop, emotion_labels) pair line-by-line.
        """
        for _, row in self.merged_data.iterrows():
            img_path = self.images_dir / row['Image_filename']
            if not img_path.exists():
                continue
                
            # Read and convert image
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            
            # Get YOLO bounding box
            x_min, y_min = int(row['xmin']), int(row['ymin'])
            x_max, y_max = int(row['xmax']), int(row['ymax'])
            
            # Crop image
            try:
                crop = img[y_min:y_max, x_min:x_max]
                # Fallback if crop is empty due to bad bounds
                if crop.size == 0:
                    crop = img
            except Exception:
                crop = img
                
            # Resize for VGG16
            crop = cv2.resize(crop, self.image_size, interpolation=cv2.INTER_CUBIC)
            # Normalize to [0, 1]
            crop = crop.astype(np.float32) / 255.0
            
            label = row[self.emotion_cols].values.astype(np.float32)
            
            yield crop, label

    def get_dataset(self, batch_size=32, shuffle=True):
        """
        Returns a batched tf.data.Dataset.
        """
        dataset = tf.data.Dataset.from_generator(
            self._generator,
            output_signature=(
                tf.TensorSpec(shape=(self.image_size[0], self.image_size[1], 3), dtype=tf.float32),
                tf.TensorSpec(shape=(7,), dtype=tf.float32)
            )
        )
        
        if shuffle:
            dataset = dataset.shuffle(buffer_size=1000)
            
        dataset = dataset.batch(batch_size).prefetch(tf.data.AUTOTUNE)
        return dataset
