"""
Universal Command-Line Food Image Predictor
Supports ANY food: Chaat, Main Course, Curries, Biryani, Sweets, and Global Cuisines.

Usage:
    # Predict any food image using the smart ensemble:
    python predict.py --image sample_images/pav_bhaji.jpg

    # Predict biryani or chaat:
    python predict.py --image sample_images/biryani_main_course.jpg

    # Test custom candidate verification:
    python predict.py --image sample_images/bhel_puri_chaat.jpg --custom "Bhel Puri, Pani Puri, Sev Puri"
"""

import os
import sys
import warnings

# Suppress PyTorch and OS warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from model import SmartEnsembleClassifier


def render_bar(percentage: float, width: int = 22) -> str:
    """Renders a visual ASCII progress bar."""
    filled = int(round(width * percentage / 100.0))
    bar = "█" * filled + "░" * (width - filled)
    return f"[{bar}]"


def main():
    parser = argparse.ArgumentParser(description="Universal Food Image Recognition (MobileNetV2 + Universal Vision)")
    parser.add_argument("--image", type=str, required=True, help="Path to the food image file")
    parser.add_argument("--top_k", type=int, default=5, help="Number of candidate classes to show (default: 5)")
    parser.add_argument("--engine", type=str, default="ensemble", choices=["ensemble", "universal", "mobilenet"],
                        help="Engine: ensemble, universal, or mobilenet (default: ensemble)")
    parser.add_argument("--custom", type=str, default="", help="Optional comma-separated custom candidate dishes")
    args = parser.parse_args()

    if not os.path.exists(args.image):
        print(f"❌ Error: Image file not found: {args.image}", file=sys.stderr)
        sys.exit(1)

    print("\n" + "=" * 70)
    print(" 🍽️  UNIVERSAL FOOD RECOGNITION (Chaat, Main Course, Curries & Global)")
    print("=" * 70)
    print("Loading Universal Deep Learning Engine...")

    classifier = SmartEnsembleClassifier()
    engine_name = {
        "ensemble": "Smart Ensemble (MobileNetV2 + Universal Vision)",
        "universal": "Universal Vision (All Foods & Chaats)",
        "mobilenet": "MobileNetV2 (121 Categories)"
    }[args.engine]

    custom_candidates = [c.strip() for c in args.custom.split(",") if c.strip()] if args.custom else None

    print(f"Hardware Device: {classifier.device} (Apple Silicon Metal)")
    print(f"Selected Engine: {engine_name}")
    print(f"Input Food File: {args.image}")
    print("-" * 70)

    results = classifier.predict(args.image, top_k=args.top_k, engine_mode=engine_name, custom_candidates=custom_candidates)
    top_pred = results[0]

    # Primary Prediction Card
    print(f"\n🎯 PRIMARY PREDICTION:")
    print(f"   Food Name   : {top_pred.get('emoji', '🍽️')} {top_pred['food_name']}")
    print(f"   Confidence  : {top_pred['confidence_percent']}%")
    print(f"   Course Type : {top_pred.get('course', 'Dish')}")
    print(f"   Cuisine     : {top_pred.get('cuisine', 'Global')}")
    print(f"   Diet Type   : {top_pred.get('diet', 'Standard')}")

    # Nutritional Breakdown
    print(f"\n🥗 NUTRITIONAL ESTIMATE:")
    print(f"   Calories : {top_pred.get('calories', 'N/A')}")
    print(f"   Protein  : {top_pred.get('protein', 'N/A')} | Carbs: {top_pred.get('carbs', 'N/A')} | Fat: {top_pred.get('fat', 'N/A')}")

    # Top Candidate Predictions
    print(f"\n📊 TOP {len(results)} CANDIDATE PREDICTIONS:")
    print(f"   {'Rank':<5} {'Food Category':<30} {'Confidence':<12} {'Visual Distribution'}")
    print(f"   {'-'*4:<5} {'-'*29:<30} {'-'*10:<12} {'-'*22}")
    for i, r in enumerate(results, 1):
        bar = render_bar(r['confidence_percent'], width=18)
        print(f"   {i:<5} {r.get('emoji', '')} {r['food_name']:<27} {r['confidence_percent']:>6.2f}%     {bar}")

    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
