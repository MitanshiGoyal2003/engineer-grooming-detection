"""
Engineer Grooming Compliance - Data Preparation
================================================
Professional-grade data preprocessing pipeline with comprehensive validation.

Usage:
    python phase2_data_prep.py --excel data1.xlsx --images raw_images/ --output processed_data/
    
    Or with defaults:
    python phase2_data_prep.py
    
Author: [Your Name]
Date: [Date]
Version: 2.0
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing import image
from typing import Tuple, Dict

# ============================================================================
# CONFIGURATION - Define expected structure
# ============================================================================

class Config:
    """Configuration constants for the pipeline"""
    
    # Expected columns in Excel file
    REQUIRED_COLUMNS = [
        'image_name',
        'teal_blue_tshirt',
        'clean_clothes',
        'beard_trimmed',
        'proper_hair',
        'overall_status'
    ]
    
    # Valid values for status column
    VALID_STATUS_VALUES = ['proper', 'improper', 'APPROVED', 'REJECTED', 
                           'impoper', 'not proper']
    
    # Valid values for parameter columns (-1, 0, 1)
    VALID_PARAMETER_VALUES = [-1, 0, 1]
    
    # Image processing
    IMG_HEIGHT = 224
    IMG_WIDTH = 224
    
    # Data split ratios
    TEST_SIZE = 0.3
    VAL_SIZE = 0.5
    RANDOM_STATE = 42
    
    # Supported image formats
    SUPPORTED_FORMATS = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']

# ============================================================================
# LOGGING SETUP
# ============================================================================

def setup_logging(output_dir: str) -> logging.Logger:
    """
    Setup logging to both file and console.
    
    Args:
        output_dir: Directory to save log file
        
    Returns:
        Configured logger instance
    """
    log_file = os.path.join(output_dir, 'data_preparation.log')
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    return logging.getLogger(__name__)

# ============================================================================
# ARGUMENT PARSING
# ============================================================================

def parse_arguments() -> argparse.Namespace:
    """
    Parse command-line arguments.
    
    Returns:
        Parsed arguments namespace
    """
    parser = argparse.ArgumentParser(
        description='Prepare engineer grooming dataset for training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    # Use default paths
    python phase2_data_prep.py
    
    # Specify custom paths
    python phase2_data_prep.py --excel my_data.xlsx --images photos/ --output results/
    
    # Enable verbose logging
    python phase2_data_prep.py --verbose
        """
    )
    
    parser.add_argument(
        '--excel',
        type=str,
        default='data1.xlsx',
        help='Path to Excel file with labels (default: data1.xlsx)'
    )
    
    parser.add_argument(
        '--images',
        type=str,
        default='raw_images/',
        help='Directory containing raw images (default: raw_images/)'
    )
    
    parser.add_argument(
        '--output',
        type=str,
        default='./',
        help='Output directory for processed files (default: current directory)'
    )
    
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    parser.add_argument(
        '--skip-validation',
        action='store_true',
        help='Skip data validation checks (not recommended)'
    )
    
    return parser.parse_args()

# ============================================================================
# VALIDATION FUNCTIONS
# ============================================================================

def validate_paths(excel_path: str, images_dir: str, output_dir: str, 
                  logger: logging.Logger) -> bool:
    """
    Validate that all required paths exist and are accessible.
    
    Args:
        excel_path: Path to Excel file
        images_dir: Path to images directory
        output_dir: Path to output directory
        logger: Logger instance
        
    Returns:
        True if all validations pass, False otherwise
    """
    logger.info("=" * 70)
    logger.info("STEP 1: PATH VALIDATION")
    logger.info("=" * 70)
    
    # Check Excel file
    if not os.path.exists(excel_path):
        logger.error(f"Excel file not found: {excel_path}")
        logger.error(f" Please provide a valid path using --excel argument")
        return False
    logger.info(f"Excel file found: {excel_path}")
    
    # Check if Excel is readable
    try:
        pd.read_excel(excel_path, nrows=1)
        logger.info(f"Excel file is readable")
    except Exception as e:
        logger.error(f"Cannot read Excel file: {e}")
        logger.error(f"Make sure the file is not corrupted and is a valid Excel format")
        return False
    
    # Check images directory
    if not os.path.exists(images_dir):
        logger.error(f"Images directory not found: {images_dir}")
        logger.error(f" Please provide a valid path using --images argument")
        return False
    logger.info(f"Images directory found: {images_dir}")
    
    # Check if directory contains images
    image_files = [f for f in os.listdir(images_dir) 
                   if os.path.splitext(f)[1] in Config.SUPPORTED_FORMATS]
    if len(image_files) == 0:
        logger.error(f"No image files found in: {images_dir}")
        logger.error(f"Supported formats: {Config.SUPPORTED_FORMATS}")
        return False
    logger.info(f"Found {len(image_files)} image files")
    
    # Create output directory if doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    logger.info(f"Output directory ready: {output_dir}")
    
    return True

def validate_dataframe_structure(df: pd.DataFrame, logger: logging.Logger) -> bool:
    """
    Validate that DataFrame has all required columns.
    
    Args:
        df: DataFrame to validate
        logger: Logger instance
        
    Returns:
        True if validation passes, False otherwise
    """
    logger.info("\n" + "=" * 70)
    logger.info("STEP 2: DATAFRAME STRUCTURE VALIDATION")
    logger.info("=" * 70)
    
    # Check for required columns
    missing_columns = set(Config.REQUIRED_COLUMNS) - set(df.columns)
    
    if missing_columns:
        logger.error(f"Missing required columns: {missing_columns}")
        logger.error(f"Required columns: {Config.REQUIRED_COLUMNS}")
        logger.error(f" Found columns: {list(df.columns)}")
        return False
    
    logger.info(f"All required columns present")
    logger.info(f"Columns: {list(df.columns)}")
    
    return True

def validate_dataframe_values(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Validate and clean dataframe values, dropping invalid rows.
    
    Args:
        df: DataFrame to validate
        logger: Logger instance
        
    Returns:
        Cleaned DataFrame
    """
    logger.info("\n" + "=" * 70)
    logger.info("STEP 3: VALUE VALIDATION & CLEANING")
    logger.info("=" * 70)
    
    initial_count = len(df)
    dropped_rows = []
    
    # Check status column
    invalid_status = ~df['overall_status'].fillna('').astype(str).str.lower().isin(
        [v.lower() for v in Config.VALID_STATUS_VALUES]
    )
    if invalid_status.sum() > 0:
        logger.warning(f"Found {invalid_status.sum()} rows with invalid status values")
        invalid_rows = df[invalid_status]
        for idx, row in invalid_rows.iterrows():
            logger.warning(f"   Row {idx}: image={row['image_name']}, status='{row['overall_status']}'")
            dropped_rows.append(idx)
    
    # Check parameter columns
    param_columns = ['teal_blue_tshirt', 'clean_clothes', 'beard_trimmed', 'proper_hair']
    for col in param_columns:
        invalid_values = ~df[col].isin(Config.VALID_PARAMETER_VALUES)
        if invalid_values.sum() > 0:
            logger.warning(f"Found {invalid_values.sum()} rows with invalid {col} values")
            invalid_rows = df[invalid_values]
            for idx, row in invalid_rows.iterrows():
                logger.warning(f"   Row {idx}: image={row['image_name']}, {col}={row[col]}")
                if idx not in dropped_rows:
                    dropped_rows.append(idx)
    
    # Drop invalid rows
    if dropped_rows:
        df = df.drop(dropped_rows)
        logger.warning(f"Dropped {len(dropped_rows)} invalid rows")
        logger.info(f"Remaining valid rows: {len(df)}")
    else:
        logger.info(f"All {len(df)} rows have valid values")
    
    return df

def validate_image_file_matches(df: pd.DataFrame, images_dir: str, 
                                logger: logging.Logger) -> pd.DataFrame:
    """
    Validate that all images in DataFrame exist in images directory.
    
    Args:
        df: DataFrame with image_name column
        images_dir: Directory containing images
        logger: Logger instance
        
    Returns:
        DataFrame with only rows where images exist
    """
    logger.info("\n" + "=" * 70)
    logger.info("STEP 4: IMAGE FILE MATCHING")
    logger.info("=" * 70)
    
    missing_images = []
    valid_rows = []
    
    for idx, row in df.iterrows():
        img_name = row['image_name']
        
        # Try to find the image with different extensions
        found = False
        for ext in Config.SUPPORTED_FORMATS:
            img_path = os.path.join(images_dir, img_name)
            if not img_path.endswith(ext):
                img_path_with_ext = img_path + ext
            else:
                img_path_with_ext = img_path
            
            if os.path.exists(img_path_with_ext):
                # Try to open the image to verify it's readable
                try:
                    test_img = image.load_img(img_path_with_ext, target_size=(100, 100))
                    found = True
                    valid_rows.append(idx)
                    break
                except Exception as e:
                    logger.warning(f"Image exists but cannot be read: {img_name} - {e}")
                    missing_images.append((img_name, f"Unreadable: {e}"))
                    break
        
        if not found and idx not in [m[0] for m in missing_images]:
            missing_images.append((img_name, "File not found"))
    
    if missing_images:
        logger.warning(f"Found {len(missing_images)} missing/unreadable images:")
        for img_name, reason in missing_images[:10]:  # Show first 10
            logger.warning(f"   - {img_name}: {reason}")
        if len(missing_images) > 10:
            logger.warning(f"   ... and {len(missing_images) - 10} more")
        
        # Drop rows with missing images
        df = df.loc[valid_rows]
        logger.warning(f"Dropped {len(missing_images)} rows with missing images")
        logger.info(f"Remaining rows with valid images: {len(df)}")
    else:
        logger.info(f"All {len(df)} images found and readable")
    
    return df

# ============================================================================
# DATA PROCESSING FUNCTIONS
# ============================================================================

def clean_status_column(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Clean and standardize the overall_status column.
    
    Args:
        df: DataFrame with overall_status column
        logger: Logger instance
        
    Returns:
        DataFrame with cleaned status column
    """
    logger.info("\n" + "=" * 70)
    logger.info("STEP 5: STATUS COLUMN CLEANING")
    logger.info("=" * 70)
    
    # Fill missing values
    missing_count = df['overall_status'].isna().sum()
    if missing_count > 0:
        logger.warning(f"Filling {missing_count} missing status values with 'improper'")
        df['overall_status'] = df['overall_status'].fillna('improper')
    
    # Normalize
    df['overall_status'] = df['overall_status'].str.strip().str.lower()
    
    # Standardize
    df['overall_status'] = df['overall_status'].replace({
        'proper': 'APPROVED',
        'improper': 'REJECTED',
        'impoper': 'REJECTED',
        'not proper': 'REJECTED'
    })
    
    approved = (df['overall_status'] == 'APPROVED').sum()
    rejected = (df['overall_status'] == 'REJECTED').sum()
    
    logger.info(f"Status distribution:")
    logger.info(f"APPROVED: {approved} ({approved/len(df)*100:.1f}%)")
    logger.info(f"REJECTED: {rejected} ({rejected/len(df)*100:.1f}%)")
    
    # Check class balance
    if approved > 0 and rejected > 0:
        ratio = max(approved, rejected) / min(approved, rejected)
        if ratio > 2.0:
            logger.warning(f"Class imbalance detected ({ratio:.2f}:1)")
            logger.warning(f"Consider collecting more data for minority class")
        else:
            logger.info(f"Class balance is good ({ratio:.2f}:1)")
    
    return df

def handle_missing_values(df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """
    Handle -1 values in parameter columns with intelligent logic.
    
    Args:
        df: DataFrame with parameter columns
        logger: Logger instance
        
    Returns:
        DataFrame with processed labels
    """
    logger.info("\n" + "=" * 70)
    logger.info("STEP 6: HANDLING MISSING VALUES (-1)")
    logger.info("=" * 70)
    
    # Show original distribution
    logger.info("Original distribution:")
    logger.info(f"  T-shirt -1: {(df['teal_blue_tshirt'] == -1).sum()}")
    logger.info(f"  Clothes -1: {(df['clean_clothes'] == -1).sum()}")
    logger.info(f"  Beard -1: {(df['beard_trimmed'] == -1).sum()}")
    logger.info(f"  Hair -1: {(df['proper_hair'] == -1).sum()}")
    
    # CRITICAL: Remove images where t-shirt not visible
    before_count = len(df)
    df = df[
        (df['teal_blue_tshirt'] != -1) & 
        (df['clean_clothes'] != -1)
    ].copy()
    removed_count = before_count - len(df)
    
    if removed_count > 0:
        logger.warning(f"Removed {removed_count} images where t-shirt/clothes not visible")
        logger.info(f"Remaining valid images: {len(df)}")
    
    # Process labels
    df['teal_blue_tshirt_clean'] = df['teal_blue_tshirt'].astype(float)
    df['clean_clothes_clean'] = df['clean_clothes'].astype(float)
    
    # Map grooming -1 to 0.5 (N/A)
    def map_grooming_label(x):
        return 0.5 if x == -1 else float(x)
    
    df['beard_trimmed_clean'] = df['beard_trimmed'].apply(map_grooming_label)
    df['proper_hair_clean'] = df['proper_hair'].apply(map_grooming_label)
    
    logger.info(f"Label processing complete")
    logger.info(f"T-shirt/Clothes: Binary (0 or 1)")
    logger.info(f"Beard/Hair: Ternary (0, 0.5, or 1)")
    
    return df

def split_dataset(df: pd.DataFrame, logger: logging.Logger) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split dataset into train/validation/test sets.
    
    Args:
        df: DataFrame to split
        logger: Logger instance
        
    Returns:
        Tuple of (train_df, val_df, test_df)
    """
    logger.info("\n" + "=" * 70)
    logger.info("STEP 7: DATASET SPLITTING")
    logger.info("=" * 70)
    
    train_df, temp_df = train_test_split(
        df,
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE,
        stratify=df['overall_status']
    )
    
    val_df, test_df = train_test_split(
        temp_df,
        test_size=Config.VAL_SIZE,
        random_state=Config.RANDOM_STATE,
        stratify=temp_df['overall_status']
    )
    
    logger.info(f"Split complete:")
    logger.info(f"Train: {len(train_df)} images ({len(train_df)/len(df)*100:.1f}%)")
    logger.info(f"Validation: {len(val_df)} images ({len(val_df)/len(df)*100:.1f}%)")
    logger.info(f"Test: {len(test_df)} images ({len(test_df)/len(df)*100:.1f}%)")
    
    return train_df, val_df, test_df

def load_images_and_labels(dataframe: pd.DataFrame, images_dir: str, 
                          logger: logging.Logger) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """
    Load images and labels into memory.
    
    Args:
        dataframe: DataFrame with image names and labels
        images_dir: Directory containing images
        logger: Logger instance
        
    Returns:
        Tuple of (images_array, labels_dict)
    """
    images = []
    labels = {
        'teal_blue_tshirt': [],
        'clean_clothes': [],
        'beard_trimmed': [],
        'proper_hair': []
    }
    
    failed_images = []
    
    for idx, row in dataframe.iterrows():
        try:
            # Build image path
            img_path = os.path.join(images_dir, row['image_name'])
            
            # Try with different extensions
            if not os.path.exists(img_path):
                for ext in Config.SUPPORTED_FORMATS:
                    test_path = img_path + ext if not img_path.endswith(ext) else img_path
                    if os.path.exists(test_path):
                        img_path = test_path
                        break
            
            # Load and process image
            img = image.load_img(img_path, target_size=(Config.IMG_HEIGHT, Config.IMG_WIDTH))
            img_array = image.img_to_array(img) / 255.0
            images.append(img_array)
            
            # Append labels
            labels['teal_blue_tshirt'].append(row['teal_blue_tshirt_clean'])
            labels['clean_clothes'].append(row['clean_clothes_clean'])
            labels['beard_trimmed'].append(row['beard_trimmed_clean'])
            labels['proper_hair'].append(row['proper_hair_clean'])
            
        except Exception as e:
            failed_images.append((row['image_name'], str(e)))
            logger.warning(f"Failed to load: {row['image_name']} - {e}")
    
    if failed_images:
        logger.warning(f"Failed to load {len(failed_images)} images")
    
    # Convert to numpy arrays
    images_array = np.array(images)
    labels_dict = {key: np.array(val, dtype='float32') for key, val in labels.items()}
    
    return images_array, labels_dict

def save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test, 
                       output_dir: str, logger: logging.Logger):
    """
    Save processed data as .npy files.
    
    Args:
        X_train, X_val, X_test: Image arrays
        y_train, y_val, y_test: Label dictionaries
        output_dir: Directory to save files
        logger: Logger instance
    """
    logger.info("\n" + "=" * 70)
    logger.info("STEP 9: SAVING PROCESSED DATA")
    logger.info("=" * 70)
    
    # Save images
    np.save(os.path.join(output_dir, 'X_train.npy'), X_train)
    np.save(os.path.join(output_dir, 'X_val.npy'), X_val)
    np.save(os.path.join(output_dir, 'X_test.npy'), X_test)
    
    # Save labels
    for split_name, labels in [('train', y_train), ('val', y_val), ('test', y_test)]:
        for param_name, values in labels.items():
            filename = f'y_{split_name}_{param_name.split("_")[0]}.npy'
            np.save(os.path.join(output_dir, filename), values)
    
    logger.info(f"Saved all processed data to: {output_dir}")
    logger.info(f"Total files created: 15 (.npy files)")

# ============================================================================
# MAIN PIPELINE
# ============================================================================

def main():
    """Main execution pipeline."""
    
    # Parse arguments
    args = parse_arguments()
    
    # Setup logging
    logger = setup_logging(args.output)
    
    logger.info("=" * 70)
    logger.info("ENGINEER GROOMING DETECTION - DATA PREPARATION")
    logger.info("=" * 70)
    logger.info(f"Excel file: {args.excel}")
    logger.info(f"Images directory: {args.images}")
    logger.info(f"Output directory: {args.output}")
    logger.info("=" * 70)
    
    # Step 1: Validate paths
    if not validate_paths(args.excel, args.images, args.output, logger):
        logger.error("\nPath validation failed. Exiting.")
        sys.exit(1)
    
    # Step 2: Load data
    try:
        df = pd.read_excel(args.excel)
        logger.info(f"\nLoaded {len(df)} rows from Excel")
    except Exception as e:
        logger.error(f"\nFailed to load Excel file: {e}")
        sys.exit(1)
    
    # Step 3: Validate structure
    if not args.skip_validation:
        if not validate_dataframe_structure(df, logger):
            logger.error("\nStructure validation failed. Exiting.")
            sys.exit(1)
        
        # Step 4: Validate and clean values
        df = validate_dataframe_values(df, logger)
        
        if len(df) == 0:
            logger.error("\nNo valid rows remaining after validation. Exiting.")
            sys.exit(1)
        
        # Step 5: Validate image file matches
        df = validate_image_file_matches(df, args.images, logger)
        
        if len(df) == 0:
            logger.error("\nNo valid images found. Exiting.")
            sys.exit(1)
    else:
        logger.warning("Skipping validation (--skip-validation flag used)")
    
    # Step 6: Clean status column
    df = clean_status_column(df, logger)
    
    # Step 7: Handle missing values
    df = handle_missing_values(df, logger)
    
    if len(df) == 0:
        logger.error("\nNo valid rows remaining after processing. Exiting.")
        sys.exit(1)
    
    # Step 8: Split dataset
    train_df, val_df, test_df = split_dataset(df, logger)
    
    # Step 9: Load images
    logger.info("\n" + "=" * 70)
    logger.info("STEP 8: LOADING IMAGES INTO MEMORY")
    logger.info("=" * 70)
    
    logger.info("Loading training images...")
    X_train, y_train = load_images_and_labels(train_df, args.images, logger)
    logger.info(f"✓ Training set: {X_train.shape}")
    
    logger.info("Loading validation images...")
    X_val, y_val = load_images_and_labels(val_df, args.images, logger)
    logger.info(f"Validation set: {X_val.shape}")
    
    logger.info("Loading test images...")
    X_test, y_test = load_images_and_labels(test_df, args.images, logger)
    logger.info(f"Test set: {X_test.shape}")
    
    # Step 10: Save processed data
    save_processed_data(X_train, X_val, X_test, y_train, y_val, y_test, 
                       args.output, logger)
    
    # Final summary
    logger.info("\n" + "=" * 70)
    logger.info("DATA PREPARATION COMPLETE!")
    logger.info("=" * 70)
    logger.info(f"Total images processed: {len(df)}")
    logger.info(f"Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")
    logger.info(f"Output directory: {args.output}")
    logger.info(f"Log file: {os.path.join(args.output, 'data_preparation.log')}")
    logger.info("=" * 70)

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nProcess interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\nUnexpected error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)