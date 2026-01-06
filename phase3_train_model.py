"""
PHASE 3: MODEL TRAINING - ENGINEER GROOMING DETECTION
======================================================
Training a multi-output CNN with 100 labeled images
Using MobileNetV2 + Transfer Learning
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout, Input
from tensorflow.keras.models import Model
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
import matplotlib.pyplot as plt

print(f"TensorFlow version: {tf.__version__}")
print(f"GPU available: {len(tf.config.list_physical_devices('GPU')) > 0}")

# ==========================================
# LOAD PREPARED DATA
# ==========================================

print("\n" + "="*50)
print("LOADING DATA")
print("="*50)

X_train = np.load('X_train.npy')
X_val = np.load('X_val.npy')
X_test = np.load('X_test.npy')

y_train = {
    'teal_blue_tshirt': np.load('y_train_tshirt.npy'),
    'clean_clothes': np.load('y_train_clothes.npy'),
    'beard_trimmed': np.load('y_train_beard.npy'),
    'proper_hair': np.load('y_train_hair.npy')
}

y_val = {
    'teal_blue_tshirt': np.load('y_val_tshirt.npy'),
    'clean_clothes': np.load('y_val_clothes.npy'),
    'beard_trimmed': np.load('y_val_beard.npy'),
    'proper_hair': np.load('y_val_hair.npy')
}

y_test = {
    'teal_blue_tshirt': np.load('y_test_tshirt.npy'),
    'clean_clothes': np.load('y_test_clothes.npy'),
    'beard_trimmed': np.load('y_test_beard.npy'),
    'proper_hair': np.load('y_test_hair.npy')
}

print(f"✓ Training: {X_train.shape[0]} images")
print(f"✓ Validation: {X_val.shape[0]} images")
print(f"✓ Test: {X_test.shape[0]} images")

# ==========================================
# BUILD MODEL
# ==========================================

print("\n" + "="*50)
print("BUILDING MODEL")
print("="*50)

# Input
inputs = Input(shape=(224, 224, 3), name='input_image')

# Base model: MobileNetV2 (pre-trained on ImageNet)
base_model = MobileNetV2(
    weights='imagenet',
    include_top=False,
    input_tensor=inputs
)

# Freeze base model (don't retrain ImageNet features)
base_model.trainable = False

print(f" Loaded MobileNetV2 ({len(base_model.layers)} layers)")
print(f" Frozen base model (won't retrain ImageNet weights)")

# Custom layers on top
x = base_model.output
x = GlobalAveragePooling2D(name='global_pool')(x)
x = Dense(256, activation='relu', name='dense_shared')(x)
x = Dropout(0.5, name='dropout')(x)  # Higher dropout for small dataset

# Four output heads
# Sigmoid used for binary classification (pass/fail)

output_tshirt = Dense(1, activation='sigmoid', name='teal_blue_tshirt')(x)
output_clothes = Dense(1, activation='sigmoid', name='clean_clothes')(x)
output_beard = Dense(1, activation='sigmoid', name='beard_trimmed')(x)
output_hair = Dense(1, activation='sigmoid', name='proper_hair')(x)

# Create model
model = Model(
    inputs=inputs,
    outputs=[output_tshirt, output_clothes, output_beard, output_hair],
    name='engineer_grooming_model'
)

print(f" Added custom layers")
print(f" 4 output heads created")

# Count parameters
total = model.count_params()
trainable = sum([tf.size(w).numpy() for w in model.trainable_weights])
print(f"\n Parameters:")
print(f"  Total: {total:,}")
print(f"  Trainable: {trainable:,}")
print(f"  Frozen: {total - trainable:,}")

# ==========================================
# COMPILE MODEL
# ==========================================

print("\n" + "="*50)
print("COMPILING MODEL")
print("="*50)

model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss={
        'teal_blue_tshirt': 'binary_crossentropy',
        'clean_clothes': 'binary_crossentropy',
        'beard_trimmed': 'binary_crossentropy',
        'proper_hair': 'binary_crossentropy'
    },
    loss_weights={
        'teal_blue_tshirt': 1.0,
        'clean_clothes': 1.0,
        'beard_trimmed': 1.0,
        'proper_hair': 1.0
    },
    metrics=['accuracy', 'accuracy', 'accuracy', 'accuracy']

)

print(" Optimizer: Adam (lr=0.001)")
print(" Loss: Binary Cross-Entropy (4 outputs)")
print(" Metrics: Accuracy per parameter")

# ==========================================
# SETUP CALLBACKS
# ==========================================

print("\n" + "="*50)
print("SETTING UP CALLBACKS")
print("="*50)

callbacks = [
    ModelCheckpoint(
        'best_model.h5',
        monitor='val_loss',
        save_best_only=True,
        mode='min',
        verbose=1
    ),
    EarlyStopping(
        monitor='val_loss',
        patience=15,  # Higher patience for small dataset
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=7,
        min_lr=1e-7,
        verbose=1
    )
]

print(" ModelCheckpoint: saves best model")
print(" EarlyStopping: patience=15 epochs")
print(" ReduceLROnPlateau: reduces LR if stuck")

# ==========================================
# TRAIN MODEL
# ==========================================

print("\n" + "="*50)
print("TRAINING MODEL")
print("="*50)
print(f"\n Starting training (max 100 epochs)...")
print(f"   Training on {X_train.shape[0]} images")
print(f"   Validating on {X_val.shape[0]} images")
print(f"   Batch size: 16\n")

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=100,
    batch_size=16,
    callbacks=callbacks,
    verbose=1
)

print(f"\n Training complete!")
print(f"   Trained for {len(history.history['loss'])} epochs")

# ==========================================
# PLOT TRAINING HISTORY
# ==========================================

print("\n" + "="*50)
print("PLOTTING RESULTS")
print("="*50)

fig, axes = plt.subplots(2, 3, figsize=(18, 10))
fig.suptitle('Training History - 100 Images', fontsize=16, fontweight='bold')

# Overall loss
axes[0, 0].plot(history.history['loss'], label='Train', linewidth=2)
axes[0, 0].plot(history.history['val_loss'], label='Val', linewidth=2)
axes[0, 0].set_title('Overall Loss', fontweight='bold')
axes[0, 0].set_xlabel('Epoch')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Individual accuracies
params = ['teal_blue_tshirt', 'clean_clothes', 'beard_trimmed', 'proper_hair']
positions = [(0, 1), (0, 2), (1, 0), (1, 1)]

for param, pos in zip(params, positions):
    train_key = f'{param}_accuracy'
    val_key = f'val_{param}_accuracy'
    
    axes[pos].plot(history.history[train_key], label='Train', linewidth=2)
    axes[pos].plot(history.history[val_key], label='Val', linewidth=2)
    axes[pos].set_title(param.replace('_', ' ').title(), fontweight='bold')
    axes[pos].set_xlabel('Epoch')
    axes[pos].set_ylabel('Accuracy')
    axes[pos].legend()
    axes[pos].grid(True, alpha=0.3)
    axes[pos].set_ylim([0, 1])

# Final stats
final_train_acc = np.mean([history.history[f'{p}_accuracy'][-1] for p in params])
final_val_acc = np.mean([history.history[f'val_{p}_accuracy'][-1] for p in params])

axes[1, 2].text(0.5, 0.6, f'Final Training Acc\n{final_train_acc:.1%}', 
                ha='center', va='center', fontsize=20, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))
axes[1, 2].text(0.5, 0.3, f'Final Validation Acc\n{final_val_acc:.1%}', 
                ha='center', va='center', fontsize=20, fontweight='bold',
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('training_history.png', dpi=150, bbox_inches='tight')
print("✓ Saved plot: training_history.png")

# ==========================================
# EVALUATE ON TEST SET
# ==========================================

print("\n" + "="*50)
print("TEST SET EVALUATION")
print("="*50)

# Load best model
best_model = tf.keras.models.load_model('best_model.h5')

# Evaluate
test_results = best_model.evaluate(X_test, y_test, verbose=0)

print(f"\n Test Results ({X_test.shape[0]} images):")
print(f"   Overall Loss: {test_results[0]:.4f}\n")

# Individual accuracies (indices 5-8 in results)
param_names = ['Teal Blue T-shirt', 'Clean Clothes', 'Beard Trimmed', 'Proper Hair']
accuracies = [test_results[5], test_results[6], test_results[7], test_results[8]]

for name, acc in zip(param_names, accuracies):
    print(f"   {name:20s}: {acc:.1%}")

avg_acc = np.mean(accuracies)
print(f"\n   Average Accuracy: {avg_acc:.1%}")

# ==========================================
# SAMPLE PREDICTIONS
# ==========================================

print("\n" + "="*50)
print("SAMPLE PREDICTIONS")
print("="*50)

predictions = best_model.predict(X_test[:5], verbose=0)

for i in range(5):
    print(f"\n Test Image {i+1}:")
    
    pred_vals = {
        'teal_blue_tshirt': predictions[0][i][0],
        'clean_clothes': predictions[1][i][0],
        'beard_trimmed': predictions[2][i][0],
        'proper_hair': predictions[3][i][0]
    }
    
    true_vals = {
        'teal_blue_tshirt': y_test['teal_blue_tshirt'][i],
        'clean_clothes': y_test['clean_clothes'][i],
        'beard_trimmed': y_test['beard_trimmed'][i],
        'proper_hair': y_test['proper_hair'][i]
    }
    
    print("   Predictions:")
    for param in ['teal_blue_tshirt', 'clean_clothes', 'beard_trimmed', 'proper_hair']:
        pred = pred_vals[param]
        true = true_vals[param]
        pred_class = "PASS" if pred > 0.5 else "FAIL"
        true_class = "PASS" if true == 1 else "FAIL"
        match = "✓" if (pred > 0.5) == (true == 1) else "✗"
        
        print(f"     {param:20s}: {pred:.3f} → {pred_class:4s} | True: {true_class:4s} {match}")
    
    # Overall decision
    all_pass = all(pred_vals[p] > 0.5 for p in pred_vals)
    true_all_pass = all(true_vals[p] == 1 for p in true_vals)
    
    print(f"   Overall: {'APPROVED' if all_pass else 'REJECTED':8s} | True: {'APPROVED' if true_all_pass else 'REJECTED':8s}")

# ==========================================
# SAVE MODEL
# ==========================================

print("\n" + "="*50)
print("SAVING MODEL")
print("="*50)

model.save('engineer_grooming_model_final.h5')
print("Saved: engineer_grooming_model_final.h5")


print("\n" + "="*50)
print("TRAINING COMPLETE!")
print("="*50)

