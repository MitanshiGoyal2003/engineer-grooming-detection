# Engineer Grooming Detection System

A deep learning-based system for automated engineer grooming compliance detection. The system validates whether engineers are wearing proper attire (teal blue t-shirt, clean clothes) and maintaining grooming standards (trimmed beard, proper hair).

## Overview

This project uses a multi-output CNN with MobileNetV2 transfer learning to detect:
- **Teal Blue T-shirt**: Whether the engineer is wearing the correct uniform
- **Clean Clothes**: Whether clothing is clean and presentable
- **Beard Trimmed**: Whether facial hair is properly groomed (N/A if helmet detected)
- **Hair Proper**: Whether hair is properly styled (N/A if helmet detected)

The system outputs **APPROVED** or **REJECTED** with detailed reasoning for each decision.

## Project Structure

```
engineer-grooming-detection/
├── phase2_data_prep.py          # Data preprocessing pipeline
├── phase3_model_training.py     # Model training script
├── phase4_batch_testing.py      # Batch testing & reporting
├── requirements.txt             # Python dependencies
├── README.md                    # This file
├── data1.xlsx                   # Training labels (you provide)
├── raw_images/                  # Raw training images (you provide)
├── test_images/                 # Images to test (you provide)
└── processed_data/              # Generated during preprocessing
    ├── X_train.npy
    ├── X_val.npy
    ├── X_test.npy
    └── y_*.npy files
```

## Quick Start

### Prerequisites

- Python 3.7 - 3.10
- CUDA-compatible GPU (recommended but optional)
- 4GB+ RAM
- Images of engineers with grooming labels

### Installation

1. **Clone the repository**
```bash
git clone <your-bitbucket-repo-url>
cd engineer-grooming-detection
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Prepare your data**
- Place training images in `raw_images/` folder
- Create `data1.xlsx` with the following columns:
  - `image_name`: Filename of the image
  - `teal_blue_tshirt`: 1 (yes), 0 (no), -1 (not visible)
  - `clean_clothes`: 1 (yes), 0 (no), -1 (not visible)
  - `beard_trimmed`: 1 (yes), 0 (no), -1 (not applicable/mask/no beard)
  - `proper_hair`: 1 (yes), 0 (no), -1 (not applicable/helmet/head covered/bald)
  - `overall_status`: "proper", "improper", "APPROVED", or "REJECTED"

### Usage

#### Step 1: Data Preparation
```bash
python phase2_data_prep.py --excel data1.xlsx --images raw_images/ --output processed_data/
```

**Options:**
- `--excel`: Path to Excel file with labels (default: `data1.xlsx`)
- `--images`: Directory with raw images (default: `raw_images/`)
- `--output`: Output directory (default: `./`)
- `--verbose`: Enable detailed logging
- `--skip-validation`: Skip validation checks (not recommended)

**What it does:**
- Validates data quality and image files
- Handles missing values intelligently
- Splits data into train/validation/test sets (70/15/15)
- Normalizes images to 224x224
- Saves processed data as `.npy` files
- Generates detailed log file

#### Step 2: Model Training
```bash
python phase3_model_training.py
```

**What it does:**
- Loads processed data from Step 1
- Builds MobileNetV2-based multi-output CNN
- Trains for up to 100 epochs with early stopping
- Saves best model as `best_model.h5`
- Generates training visualization (`training_history.png`)
- Evaluates on test set
- Saves final model as `engineer_grooming_model_final.h5`

**Training Features:**
- Transfer learning from ImageNet
- Early stopping (patience=15)
- Learning rate reduction on plateau
- Dropout regularization for small datasets

#### Step 3: Batch Testing
```bash
python phase4_batch_testing.py
```

**Before running:**
- Place test images in `test_images/` folder
- Ensure `engineer_grooming_model_final.h5` exists

**What it does:**
- Validates images (detects person, checks brightness/blur)
- Runs predictions on all images
- Generates timestamped Excel report
- Provides summary statistics

**Output:** `test_results_YYYYMMDD_HHMMSS.xlsx` with columns:
- Image name, status (APPROVED/REJECTED)
- Rejection reason (if any)
- Individual scores and statuses for each parameter

##  Model Architecture

```
Input (224x224x3)
    ↓
MobileNetV2 (pretrained, frozen)
    ↓
Global Average Pooling
    ↓
Dense (256, ReLU)
    ↓
Dropout (0.5)
    ↓
┌─────────────┬─────────────┬─────────────┬─────────────┐
│   T-shirt   │   Clothes   │    Beard    │    Hair     │
│  (Sigmoid)  │  (Sigmoid)  │  (Sigmoid)  │  (Sigmoid)  │
└─────────────┴─────────────┴─────────────┴─────────────┘
```

**Key Features:**
- Multi-output architecture for 4 parameters
- Binary classification per parameter
- Handles N/A cases (helmet detection)
- Lightweight and fast inference

## Training Details

- **Dataset Size**: Minimum 50-100 labeled images recommended
- **Image Size**: 224x224 pixels
- **Batch Size**: 16
- **Optimizer**: Adam (lr=0.001)
- **Loss**: Binary Cross-Entropy per output
- **Epochs**: Max 100 (early stopping enabled)
- **Data Split**: 70% train, 15% validation, 15% test

## Expected Results

With 500 properly labeled images:
- **Overall Accuracy**: 85-95% on test set
- **T-shirt Detection**: 90%+
- **Clothes Cleanliness**: 85%+
- **Beard/Hair**: 80-90% (when visible)

## Configuration

Edit these variables in the scripts:

**phase2_data_prep.py:**
```python
IMG_HEIGHT = 224
IMG_WIDTH = 224
TEST_SIZE = 0.3
VAL_SIZE = 0.5
```

**phase4_batch_testing.py:**
```python
TEST_FOLDER = "test_images/"
```

## 🐛 Troubleshooting

### Common Issues

**1. "Excel file not found"**
- Ensure `data1.xlsx` exists in the current directory
- Use `--excel` flag to specify path

**2. "No images found"**
- Check that images are in the correct folder
- Verify image extensions (.jpg, .jpeg, .png)

**3. "Image too dark/blurry"**
- Ensure good lighting in test images
- Use clear, focused photos

**4. GPU not detected**
- Install CUDA and cuDNN for GPU support
- CPU training works but is slower

**5. Low accuracy**
- Collect more training data (100+ images recommended)
- Ensure balanced dataset (similar counts of APPROVED/REJECTED)
- Verify label quality in Excel file

## Excel File Format Example

| image_name | teal_blue_tshirt | clean_clothes | beard_trimmed | proper_hair | overall_status |
|------------|------------------|---------------|---------------|-------------|----------------|
| img001.jpg | 1                | 1             | 1             | 1           | proper         |
| img002.jpg | 0                | 1             | 0             | 1           | improper       |
| img003.jpg | 1                | 1             | -1            | -1          | proper         |

**Value meanings:**
- `1`: Yes/Pass
- `0`: No/Fail
- `-1`: Not visible/applicable (e.g., wearing helmet)

## Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/improvement`)
3. Commit changes (`git commit -am 'Add new feature'`)
4. Push to branch (`git push origin feature/improvement`)
5. Create a Pull Request

## License

[Specify your license here]

## Authors

[Mitanshi]

## Contact

For questions or support, please contact [mitanshi.goyal@onsite.co.in]


---
