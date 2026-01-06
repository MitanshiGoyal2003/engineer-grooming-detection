"""
Engineer Grooming Detection System
----------------------------------
Phase: Batch Testing
Description:
This script validates images, runs grooming compliance checks using
a trained deep learning model, and generates a detailed Excel report.
"""

import os
import numpy as np
import cv2
import pandas as pd
from tensorflow.keras.preprocessing import image
from tensorflow.keras.models import load_model
from datetime import datetime

IMG_HEIGHT = 224
IMG_WIDTH = 224

# Configuration
TEST_FOLDER = "test_images/"
OUTPUT_FILE = f"test_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"

# Load model
print("=" * 70)
print("BATCH TESTING - ENGINEER GROOMING DETECTION")
print("=" * 70)
print("\nLoading model...")
model = load_model("engineer_grooming_model_final.h5")
print("Model loaded successfully!")

# Load face detection
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
print("Face detection loaded!\n")


# Validation Functions
def is_valid_person_image(img_path):
    """Check if image contains a person"""
    try:
        img = cv2.imread(img_path)
        if img is None:
            return False, "Cannot read image file"
        
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Check darkness
        mean_brightness = np.mean(gray)
        if mean_brightness < 20:
            return False, "Image too dark"
        
        # Check blank
        std_brightness = np.std(gray)
        if std_brightness < 10:
            return False, "Image blank or no details"
        
        # Check blur
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 50:
            return False, "Image too blurry"
        
        # Face detection (relaxed)
        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.05,
            minNeighbors=3,
            minSize=(30, 30)
        )

        # Person detection fallback
        hog = cv2.HOGDescriptor()
        hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())
        rects, _ = hog.detectMultiScale(gray, winStride=(8, 8))

        if len(faces) == 0 and len(rects) == 0:
            return False, "No person-like features detected"

        
        return True, "Valid"
    
    except Exception as e:
        return False, f"Error: {str(e)}"


def predict_single_image(img_path):
    """Predict on single image - returns structured result"""
    # Step 1: Validation
    is_person, reason = is_valid_person_image(img_path)
    if not is_person:
        return {
            "image_name": os.path.basename(img_path),
            "status": "REJECTED",
            "rejection_reason": reason,
            "tshirt_score": None,
            "clothes_score": None,
            "beard_score": None,
            "hair_score": None,
            "tshirt_status": None,
            "clothes_status": None,
            "beard_status": None,
            "hair_status": None,
            "stage": "pre_validation"
        }
    
    # Step 2: Load and predict
    try:
        img = image.load_img(img_path, target_size=(IMG_HEIGHT, IMG_WIDTH))
        img_array = image.img_to_array(img) / 255.0
        img_array = np.expand_dims(img_array, axis=0)
        
        pred = model.predict(img_array, verbose=0)
        
        teal_blue_tshirt = float(pred[0][0])
        clean_clothes = float(pred[1][0])
        beard_trimmed = float(pred[2][0])
        proper_hair = float(pred[3][0])
        
        # Interpret predictions
        def get_status(score, param_type):
            if param_type == "tshirt":
                return "PASS" if score >= 0.65 else "FAIL"
            elif param_type == "grooming":
                if 0.4 <= score <= 0.5:
                    return "N/A"
                return "PASS" if score > 0.5 else "FAIL"
            else:
                return "PASS" if score >= 0.5 else "FAIL"
        
        tshirt_status = get_status(teal_blue_tshirt, "tshirt")
        clothes_status = get_status(clean_clothes, "clothes")
        beard_status = get_status(beard_trimmed, "grooming")
        hair_status = get_status(proper_hair, "grooming")
        
        # Final decision
        rejection_reasons = []
        if tshirt_status == "FAIL":
            rejection_reasons.append("Wrong t-shirt")
        if clothes_status == "FAIL":
            rejection_reasons.append("Clothes not clean")
        if beard_status == "FAIL":
            rejection_reasons.append("Beard issue")
        if hair_status == "FAIL":
            rejection_reasons.append("Hair issue")
        
        if len(rejection_reasons) == 0:
            final_status = "APPROVED"
            na_count = sum([beard_status == "N/A", hair_status == "N/A"])
            reason = "All passed" + (" (helmet detected)" if na_count > 0 else "")
        else:
            final_status = "REJECTED"
            reason = "; ".join(rejection_reasons)
        
        return {
            "image_name": os.path.basename(img_path),
            "status": final_status,
            "rejection_reason": reason,
            "tshirt_score": round(teal_blue_tshirt, 3),
            "clothes_score": round(clean_clothes, 3),
            "beard_score": round(beard_trimmed, 3),
            "hair_score": round(proper_hair, 3),
            "tshirt_status": tshirt_status,
            "clothes_status": clothes_status,
            "beard_status": beard_status,
            "hair_status": hair_status,
            "stage": "model_prediction"
        }
    
    except Exception as e:
        return {
            "image_name": os.path.basename(img_path),
            "status": "ERROR",
            "rejection_reason": f"Processing error: {str(e)}",
            "tshirt_score": None,
            "clothes_score": None,
            "beard_score": None,
            "hair_score": None,
            "tshirt_status": None,
            "clothes_status": None,
            "beard_status": None,
            "hair_status": None,
            "stage": "error"
        }


def test_folder(folder_path):
    """Test all images in a folder"""
    # Get all image files
    image_extensions = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']
    image_files = [
        os.path.join(folder_path, f) 
        for f in os.listdir(folder_path) 
        if os.path.splitext(f)[1] in image_extensions
    ]
    
    if len(image_files) == 0:
        print(f"No images found in {folder_path}")
        return None
    
    print(f"Found {len(image_files)} images to test\n")
    print("=" * 70)
    print("TESTING IN PROGRESS...")
    print("=" * 70)
    
    results = []
    for i, img_path in enumerate(image_files, 1):
        # Progress
        if i % 10 == 0:
            print(f"Processed {i}/{len(image_files)} images...")
        
        # Predict
        result = predict_single_image(img_path)
        results.append(result)
    
    print(f"\nCompleted! Processed {len(results)} images")
    return results


def save_results(results, output_file):
    """Save results to Excel"""
    # Convert to DataFrame
    df = pd.DataFrame(results)
    
    # Reorder columns for better readability
    column_order = [
        'image_name', 'status', 'rejection_reason',
        'tshirt_score', 'tshirt_status',
        'clothes_score', 'clothes_status',
        'beard_score', 'beard_status',
        'hair_score', 'hair_status',
        'stage'
    ]
    df = df[column_order]
    
    # Save to Excel
    df.to_excel(output_file, index=False)
    print(f"Results saved to: {output_file}")
    
    return df


def display_summary(df):
    """Display summary statistics"""
    print("\n" + "=" * 70)
    print("SUMMARY STATISTICS")
    print("=" * 70)
    
    total = len(df)
    
    # Overall status
    approved = (df['status'] == 'APPROVED').sum()
    rejected = (df['status'] == 'REJECTED').sum()
    errors = (df['status'] == 'ERROR').sum()
    
    print(f"\nOverall Results:")
    print(f"  Total images: {total}")
    print(f"  APPROVED: {approved} ({approved/total*100:.1f}%)")
    print(f"  REJECTED: {rejected} ({rejected/total*100:.1f}%)")
    if errors > 0:
        print(f"  ERRORS: {errors} ({errors/total*100:.1f}%)")
    
    # Rejection reasons breakdown
    if rejected > 0:
        print(f"\nRejection Breakdown:")
        rejected_df = df[df['status'] == 'REJECTED']
        
        # Count each type
        pre_validation = (rejected_df['stage'] == 'pre_validation').sum()
        tshirt_fail = rejected_df['tshirt_status'].eq('FAIL').sum()
        clothes_fail = rejected_df['clothes_status'].eq('FAIL').sum()
        beard_fail = rejected_df['beard_status'].eq('FAIL').sum()
        hair_fail = rejected_df['hair_status'].eq('FAIL').sum()
        
        print(f"  Invalid images (no person/dark/blur): {pre_validation}")
        print(f"  Wrong t-shirt: {tshirt_fail}")
        print(f"  Clothes not clean: {clothes_fail}")
        print(f"  Beard issue: {beard_fail}")
        print(f"  Hair issue: {hair_fail}")
    
    # Parameter accuracy (only for images that passed pre-validation)
    valid_predictions = df[df['stage'] == 'model_prediction']
    if len(valid_predictions) > 0:
        print(f"\nParameter Performance (on {len(valid_predictions)} valid images):")
        
        tshirt_pass = (valid_predictions['tshirt_status'] == 'PASS').sum()
        clothes_pass = (valid_predictions['clothes_status'] == 'PASS').sum()
        beard_pass = (valid_predictions['beard_status'] == 'PASS').sum()
        beard_na = (valid_predictions['beard_status'] == 'N/A').sum()
        hair_pass = (valid_predictions['hair_status'] == 'PASS').sum()
        hair_na = (valid_predictions['hair_status'] == 'N/A').sum()
        
        print(f"  T-shirt PASS: {tshirt_pass}/{len(valid_predictions)} ({tshirt_pass/len(valid_predictions)*100:.1f}%)")
        print(f"  Clothes PASS: {clothes_pass}/{len(valid_predictions)} ({clothes_pass/len(valid_predictions)*100:.1f}%)")
        print(f"  Beard PASS: {beard_pass}/{len(valid_predictions)} ({beard_pass/len(valid_predictions)*100:.1f}%) | N/A: {beard_na}")
        print(f"  Hair PASS: {hair_pass}/{len(valid_predictions)} ({hair_pass/len(valid_predictions)*100:.1f}%) | N/A: {hair_na}")
    
    print("\n" + "=" * 70)


# Main Execution
if __name__ == "__main__":
    # Check if test folder exists
    if not os.path.exists(TEST_FOLDER):
        print(f"Error: Folder '{TEST_FOLDER}' not found!")
        print(f"Please create the folder or change TEST_FOLDER variable in the script")
        exit()
    
    # Run batch testing
    results = test_folder(TEST_FOLDER)
    
    if results:
        # Save results
        df = save_results(results, OUTPUT_FILE)
        
        # Display summary
        display_summary(df)
        
        print(f"\nTesting complete!")
        print(f"Detailed results saved in: {OUTPUT_FILE}")
        print(f"Open in Excel to see all details")
        print("\n" + "=" * 70)
    else:
        print("No results to save")