# STEP 1: Import Libraries
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

# STEP 2: Set Image Size and Paths
IMG_SIZE = (128, 128)
BATCH_SIZE = 32
TRAIN_PATH = r"C:\Users\Sanjith\dataset\train"
TEST_PATH  = r"C:\Users\Sanjith\dataset\test"

# STEP 3: Load and Prepare Images
train_datagen = ImageDataGenerator(
    rescale=1./255,          # Normalize pixels
    rotation_range=10,       # Slight rotation for variety
    horizontal_flip=True     # Flip images randomly
)

test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(
    TRAIN_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'      # Real or Fake = binary
)

test_data = test_datagen.flow_from_directory(
    TEST_PATH,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode='binary'
)

# STEP 4: Build the CNN Model
model = Sequential([
    # Layer 1 - Detect basic edges
    Conv2D(32, (3,3), activation='relu', input_shape=(128,128,3)),
    MaxPooling2D(2,2),

    # Layer 2 - Detect patterns
    Conv2D(64, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    # Layer 3 - Detect complex features
    Conv2D(128, (3,3), activation='relu'),
    MaxPooling2D(2,2),

    # Flatten and Classify
    Flatten(),
    Dense(256, activation='relu'),
    Dropout(0.5),              # Prevent overfitting
    Dense(1, activation='sigmoid')  # Output: 0=Real, 1=AI
])

# STEP 5: Compile the Model
model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy']
)

# Print Model Summary
model.summary()
# STEP 6: Train the Model
print("Training started... please wait")

history = model.fit(
    train_data,
    epochs=10,               # 10 rounds of learning
    validation_data=test_data
)

# STEP 7: Save the Trained Model
model.save("ai_detector_model.h5")
print("Model saved successfully!")

# STEP 8: Plot Accuracy Graph
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(history.history['accuracy'], label='Train Accuracy')
plt.plot(history.history['val_accuracy'], label='Test Accuracy')
plt.title('Model Accuracy')
plt.legend()

plt.subplot(1,2,2)
plt.plot(history.history['loss'], label='Train Loss')
plt.plot(history.history['val_loss'], label='Test Loss')
plt.title('Model Loss')
plt.legend()

plt.savefig('training_results.png')
plt.show()
print("Training complete!")
