# ============================================
# video_detector.py
# Detects if a video is AI-Generated or Real
# ============================================

# OpenCV → reads video and extracts frames
import cv2

# NumPy → handles image data as numbers
import numpy as np

# TensorFlow → loads our trained AI model
from tensorflow.keras.models import load_model

# OS → checks if files exist
import os

print("✅ All libraries loaded!")
# ============================================
# BLOCK 2: Load the AI Model
# ============================================

def load_ai_model():
    """
    Loads the trained model saved from Day 4
    """

    model_path = "ai_detector_model.h5"

    # Check if model file exists
    if not os.path.exists(model_path):
        print("❌ ERROR: ai_detector_model.h5 not found!")
        print("   Make sure Day 4 is complete")
        print("   and the .h5 file is in this folder")
        return None

    print("Loading AI model... please wait")
    model = load_model(model_path)
    print("✅ Model loaded successfully!")

    return model

# Load model when this file runs
model = load_ai_model()
# ============================================
# BLOCK 3: Predict ONE frame
# ============================================

def predict_single_frame(frame, model):
    """
    Takes one video frame
    Returns a score between 0 and 1

    Score meaning:
    0.0 to 0.5 → Real
    0.5 to 1.0 → AI-Generated
    """

    # STEP 1: Resize to 128x128
    # Model was trained on 128x128 images
    img_resized = cv2.resize(frame, (128, 128))

    # STEP 2: Convert color BGR → RGB
    # OpenCV reads colors as BGR (Blue Green Red)
    # Our model was trained on RGB (Red Green Blue)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)

    # STEP 3: Normalize pixels
    # Pixels are 0-255, model needs 0.0-1.0
    img_normalized = img_rgb / 255.0

    # STEP 4: Add batch dimension
    # Model expects shape: (1, 128, 128, 3)
    # img_normalized shape: (128, 128, 3)
    img_ready = np.expand_dims(img_normalized, axis=0)

    # STEP 5: Get prediction
    # verbose=0 means don't print progress bar
    score = model.predict(img_ready, verbose=0)[0][0]

    return float(score)
# ============================================
# BLOCK 4: Analyze full video
# ============================================

def analyze_video(video_path, frame_interval=10):
    """
    Analyzes a full video file

    Parameters:
    -----------
    video_path     : full path to video file
    frame_interval : analyze every Nth frame
                     10 = faster (recommended)
                     5  = more accurate but slower
                     1  = slowest, most accurate

    Returns:
    --------
    Dictionary with all results
    """

    print("\n" + "="*50)
    print("  STARTING VIDEO ANALYSIS")
    print("="*50)

    # ----------------------------
    # STEP 1: Check file exists
    # ----------------------------
    if not os.path.exists(video_path):
        print(f"❌ File not found: {video_path}")
        return {
            "verdict": "Error",
            "error" : f"File not found: {video_path}"
        }

    # ----------------------------
    # STEP 2: Open video
    # ----------------------------
    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("❌ Could not open video file")
        return {
            "verdict": "Error",
            "error" : "Could not open video"
        }

    # ----------------------------
    # STEP 3: Get video info
    # ----------------------------
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps          = cap.get(cv2.CAP_PROP_FPS)
    duration     = total_frames / fps if fps > 0 else 0

    print(f"  File         : {video_path}")
    print(f"  Duration     : {duration:.1f} seconds")
    print(f"  Total Frames : {total_frames}")
    print(f"  FPS          : {fps:.1f}")
    print(f"  Checking every {frame_interval}th frame")
    print("-"*50)

    # ----------------------------
    # STEP 4: Loop through frames
    # ----------------------------
    frame_number = 0
    ai_scores    = []      # stores score for each analyzed frame

    while True:

        # Read one frame
        ret, frame = cap.read()

        # Stop when video ends
        if not ret:
            break

        # Only analyze every Nth frame
        if frame_number % frame_interval == 0:

            # Get AI score for this frame
            score = predict_single_frame(frame, model)
            ai_scores.append(score)

            # Print result for this frame
            label = "🤖 AI-Generated" if score > 0.5 else "✅ Real"
            print(f"  Frame {frame_number:5d} → {label}"
                  f"  (score: {score:.3f})")

        frame_number += 1

    # Release video from memory
    cap.release()

    # ----------------------------
    # STEP 5: Calculate results
    # ----------------------------
    print("-"*50)

    if len(ai_scores) == 0:
        return {
            "verdict": "Error",
            "error" : "No frames were analyzed"
        }

    # Average score of all frames
    avg_score = sum(ai_scores) / len(ai_scores)

    # Count AI vs Real frames
    ai_frames   = sum(1 for s in ai_scores if s > 0.5)
    real_frames = len(ai_scores) - ai_frames

    # Final verdict
    final_verdict = "AI-Generated" if avg_score > 0.5 else "Real"

    # Confidence score
    if final_verdict == "AI-Generated":
        confidence = round(avg_score * 100, 2)
    else:
        confidence = round((1 - avg_score) * 100, 2)

    # ----------------------------
    # STEP 6: Build result
    # ----------------------------
    result = {
        "verdict"               : final_verdict,
        "confidence"            : confidence,
        "average_score"         : round(avg_score, 4),
        "total_frames_analyzed" : len(ai_scores),
        "ai_frames"             : ai_frames,
        "real_frames"           : real_frames,
        "video_duration"        : round(duration, 2),
        "fps"                   : round(fps, 1)
    }

    # Print summary
    print(f"\n  FINAL VERDICT    : {final_verdict}")
    print(f"  CONFIDENCE       : {confidence}%")
    print(f"  Frames Analyzed  : {len(ai_scores)}")
    print(f"  AI Frames        : {ai_frames}")
    print(f"  Real Frames      : {real_frames}")
    print("="*50)

    return result
# ============================================
# BLOCK 5: Test the detector
# Only runs when you run this file directly
# ============================================

if __name__ == "__main__":

    print("\n VIDEO DETECTOR - TEST MODE")
    print("="*50)

    # Get video path from user
    video_path = input("\n Enter video file path: ").strip()

    # Remove accidental quotes
    video_path = video_path.replace('"', '').replace("'", "")

    # Run analysis
    result = analyze_video(video_path, frame_interval=10)

    # Show final result
    print("\n" + "="*50)
    print("  ANALYSIS COMPLETE")
    print("="*50)

    if "error" in result:
        print(f"  ❌ Error: {result['error']}")
    else:
        emoji = "🤖" if result['verdict'] == "AI-Generated" else "✅"
        print(f"  {emoji} Verdict    : {result['verdict']}")
        print(f"  📊 Confidence : {result['confidence']}%")
        print(f"  ⏱️  Duration   : {result['video_duration']} sec")
        print(f"  🎞️  Frames     : {result['total_frames_analyzed']}")
    print("="*50)
    # ============================================
# video_detector.py — Complete File
# AI Video Detector using OpenCV + TensorFlow
# ============================================

import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# --- Load Model ---
def load_ai_model():
    model_path = "ai_detector_model.h5"
    if not os.path.exists(model_path):
        print("❌ ERROR: Model file not found!")
        return None
    print("Loading model...")
    model = load_model(model_path)
    print("✅ Model ready!")
    return model

model = load_ai_model()

# --- Predict Single Frame ---
def predict_single_frame(frame, model):
    img = cv2.resize(frame, (128, 128))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    score = model.predict(img, verbose=0)[0][0]
    return float(score)

# --- Analyze Full Video ---
def analyze_video(video_path, frame_interval=10):

    if not os.path.exists(video_path):
        return {"verdict": "Error",
                "error": "File not found"}

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        return {"verdict": "Error",
                "error": "Cannot open video"}

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = total_frames / fps if fps > 0 else 0

    print(f"\nAnalyzing: {duration:.1f}s video "
          f"({total_frames} frames)")

    frame_number = 0
    ai_scores = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_number % frame_interval == 0:
            score = predict_single_frame(frame, model)
            ai_scores.append(score)
            label = "AI" if score > 0.5 else "Real"
            print(f"Frame {frame_number:5d} → "
                  f"{label} ({score:.3f})")

        frame_number += 1

    cap.release()

    if not ai_scores:
        return {"verdict": "Error",
                "error": "No frames analyzed"}

    avg_score   = sum(ai_scores) / len(ai_scores)
    ai_frames   = sum(1 for s in ai_scores if s > 0.5)
    real_frames = len(ai_scores) - ai_frames
    verdict     = "AI-Generated" if avg_score > 0.5 else "Real"
    confidence  = round(avg_score * 100, 2) \
                  if verdict == "AI-Generated" \
                  else round((1 - avg_score) * 100, 2)

    return {
        "verdict"               : verdict,
        "confidence"            : confidence,
        "average_score"         : round(avg_score, 4),
        "total_frames_analyzed" : len(ai_scores),
        "ai_frames"             : ai_frames,
        "real_frames"           : real_frames,
        "video_duration"        : round(duration, 2),
        "fps"                   : round(fps, 1)
    }
analyze_video("video.mp4", frame_interval=5)
