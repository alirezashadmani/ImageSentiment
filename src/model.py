import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

def build_vgg16_classifier(input_shape=(224, 224, 3), num_classes=7, fine_tune=False):
    """
    Builds the VGG16-based emotion classifier.
    
    Args:
        input_shape: The shape of the input image crop.
        num_classes: Number of emotion probabilities.
        fine_tune: If True, unfreezes the VGG16 base for further training.
                   If False (default), freezes the base to train only the head.
    Returns:
        Compiled Keras Model.
    """
    # 1. Base Model (VGG16 without the top classification layers)
    base_model = tf.keras.applications.VGG16(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape,
        pooling='avg' # Global Average Pooling to flatten the features nicely
    )
    
    # Freeze or Unfreeze base
    base_model.trainable = fine_tune
    
    # 2. Add Data Augmentation and Classification Head
    inputs = keras.Input(shape=input_shape)
    
    # Data Augmentation (Only active during training)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    
    # Pass through VGG16 base
    x = base_model(x, training=fine_tune)
    
    # Custom Dense Head (matching the original notebook's dimensions)
    x = layers.Dense(4096, activation='relu', name='dense1')(x)
    x = layers.Dropout(0.3)(x) # Added dropout for regularization
    x = layers.Dense(256, activation='relu', name='dense2')(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='dense3')(x)
    
    model = keras.Model(inputs, outputs, name="Emotion16")
    
    # 3. Compile the model
    # Replacing MAE with Categorical Accuracy as we are predicting a soft probability distribution
    learning_rate = 1e-5 if fine_tune else 1e-3
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss='categorical_crossentropy',
        metrics=[keras.metrics.CategoricalAccuracy(name="accuracy"), keras.metrics.AUC(name='auc')]
    )
    
    return model
