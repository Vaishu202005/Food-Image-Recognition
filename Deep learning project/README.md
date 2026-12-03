# 🍽️ Universal Food Image Recognition (MobileNetV2 + Universal Vision)

An end-to-end Deep Learning system capable of recognizing **ANY food**:
- **🥟 Chaat & Street Food:** Pani Puri / Golgappa, Bhel Puri, Sev Puri, Dahi Puri, Papdi Chaat, Aloo Tikki, Samosa Chaat, Pav Bhaji, Misal Pav, Vada Pav, Dabeli...
- **🥘 Indian Main Courses & Curries:** Butter Chicken, Dal Makhani, Dal Tadka, Paneer Butter Masala, Shahi Paneer, Palak Paneer, Kadai Paneer, Chicken Tikka Masala, Rogan Josh, Chicken Curry, Malai Kofta, Aloo Gobi, Rajma Chawal, Chole Bhature...
- **🍚 Rice & Biryani:** Hyderabadi Chicken Biryani, Mutton Biryani, Veg Dum Biryani, Jeera Rice, Curd Rice...
- **🥞 Breads & Breakfast:** Masala Dosa, Plain Dosa, Idli, Medu Vada, Garlic Naan, Butter Roti, Aloo Paratha, Poori Bhaji, Poha...
- **🟤 Indian Sweets & Mithai:** Gulab Jamun, Rasgulla, Rasmalai, Jalebi, Kaju Katli, Kulfi, Mysore Pak...
- **🍕 Global Main Courses & Fast Food:** Pizza, Pastas, Lasagna, Burgers, Sandwiches, French Fries, Sushi, Ramen, Tacos, Waffles, Ice Cream...
- **✨ Open-Vocabulary Custom Mode:** Enter any custom food name to verify and identify literally ANY food item in the world!

---

## 🌟 Highlights

- **Lightweight & Fast Backbone:** Built with **MobileNetV2** (Inverted Residuals & Linear Bottlenecks), achieving real-time inference with minimal memory footprint (~9.6 MB).
- **Extensive Food Coverage:** Pre-trained & fine-tuned to classify **121 food categories**, ranging from global favorites (*Pizza, Hamburger, Sushi, Waffles, Tacos*) to traditional Indian dishes (*Samosa, Dosa, Biryani, Paneer Butter Masala, Momos*).
- **Hardware Acceleration:** Native Apple Silicon GPU (`mps`) acceleration on Mac, CUDA on NVIDIA GPUs, and automatic fallback to CPU.
- **Nutritional Intelligence:** Automatically provides calorie and macronutrient estimates (Protein, Carbs, Fats, Dietary tags: Veg/Vegan/Non-Veg).
- **Turnkey VS Code Integration:** Includes `.vscode/launch.json` and `.vscode/settings.json` for 1-click execution.

---

## 📁 Project Structure

```
Deep learning project/
├── .vscode/
│   ├── launch.json          # Pre-configured 1-click run buttons for VS Code
│   └── settings.json        # Python interpreter and workspace preferences
├── sample_images/           # High-resolution test food photos
│   ├── pizza.jpg            # (Predicted: Pizza ~90.4%)
│   ├── hamburger.jpg        # (Predicted: Hamburger ~98.0%)
│   ├── sushi.jpg            # (Predicted: Sushi ~93.2%)
│   ├── samosa.jpg           # (Predicted: Samosa ~95.1%)
│   ├── waffles.jpg          # (Predicted: Waffles ~99.6%)
│   ├── dosa.jpg             # (Predicted: Dosa ~89.3%)
│   └── french_fries.jpg     # (Predicted: French Fries)
├── app.py                   # Streamlit Web User Interface
├── model.py                 # Core MobileNetV2 inference engine & nutrition database
├── predict.py               # Fast command-line prediction utility
├── train.py                 # PyTorch model training and fine-tuning pipeline
├── requirements.txt         # Project dependencies
└── README.md                # Documentation and VS Code run instructions
```

---

## 🚀 How to Run in VS Code (Exact Steps)

### Step 1: Open the Project in VS Code
1. Open **Visual Studio Code**.
2. Click **File** > **Open Folder...** (or press `Cmd + O` on macOS).
3. Select this folder:
   ```
   /Users/vikramperumal/Desktop/Deep learning project
   ```

### Step 2: Select the Python Interpreter
1. Press `Cmd + Shift + P` (or `Ctrl + Shift + P`) to open the Command Palette.
2. Type and select: **Python: Select Interpreter**.
3. Choose the Anaconda Python environment:
   ```
   Python 3.13.5 ('base': conda) /opt/anaconda3/bin/python3
   ```
   *(This is already pre-configured in `.vscode/settings.json`)*.

---

### Step 3: Run the Web Interface (3 Options)

#### Option A: One-Click Run Button (Easiest)
1. In VS Code, click the **Run and Debug** icon on the left sidebar (or press `Cmd + Shift + D`).
2. In the dropdown at the top, select:
   **`🚀 Launch Food Recognition Web App (Streamlit)`**
3. Press the green **Play** button (or press `F5`).
4. The terminal will start and your browser will automatically open:
   👉 **`http://localhost:8501`**

#### Option B: From the VS Code Terminal
1. Open the integrated terminal in VS Code: `Ctrl + ~` (or **Terminal** > **New Terminal**).
2. Run:
   ```bash
   streamlit run app.py
   ```
3. Your browser will automatically open the interactive web app.

---

## 🖥️ Using the Web Interface

1. **Upload Food Image:** Click "Browse files" or drag-and-drop any food image (`.jpg`, `.png`, `.webp`).
2. **Webcam Mode:** Switch to "Use Web Camera" in the sidebar to snap a photo of real food right from your computer!
3. **Try Sample Images:** Test instantly with one click using the built-in samples (*Pizza, Samosa, Hamburger, Sushi, Dosa, Waffles*).
4. **View Instant Output:**
   - 🎯 **Accurate Food Name** with confidence score badge.
   - 🥗 **Nutritional Estimate:** Calories, Protein, Carbs, and Fats.
   - 📊 **Top-5 Probability Distribution** bars.

---

## ⚡ Running Predictions via CLI (`predict.py`)

You can also run quick predictions directly from the command line:

```bash
# Test with Pizza
python predict.py --image sample_images/pizza.jpg

# Test with Samosa
python predict.py --image sample_images/samosa.jpg

# Test with any custom image file
python predict.py --image /path/to/any/food.jpg --top_k 5
```

**Example Output:**
```
=================================================================
 🍽️  FOOD IMAGE RECOGNITION (MobileNetV2 Deep Learning)
=================================================================
Device: mps | Detectable Categories: 121
Input Image: sample_images/pizza.jpg
-----------------------------------------------------------------

🎯 PRIMARY PREDICTION:
   Food Name   : Pizza 🍕
   Confidence  : 90.42%
   Category    : Italian / Fast Food
   Diet Type   : Vegetarian / Non-Veg

🥗 NUTRITIONAL ESTIMATE:
   Calories : 266 kcal / 100g
   Protein  : 11.0 g | Carbs: 33.0 g | Fat: 10.0 g

📊 TOP 5 CANDIDATE PREDICTIONS:
   Rank  Food Category             Confidence   Visual Distribution
   ----  ------------------------  ----------   -------------------------
   1     Pizza                      90.42%     [██████████████████░░]
   2     Paneer Butter Masala        3.09%     [█░░░░░░░░░░░░░░░░░░░]
   3     Pancakes                    2.40%     [░░░░░░░░░░░░░░░░░░░░]
   4     Chicken Curry               0.85%     [░░░░░░░░░░░░░░░░░░░░]
   5     Ravioli                     0.84%     [░░░░░░░░░░░░░░░░░░░░]
=================================================================
```

---

## 🏋️ Training / Fine-Tuning the Model (`train.py`)

### 1. Test the Training Loop (Demo Mode)
Run a quick demo training session on synthetic food images to verify the complete PyTorch training and validation loop:
```bash
python train.py --demo --epochs 3
```
- Trains on Apple Silicon Metal GPU (`mps`).
- Logs epoch loss, train accuracy, validation accuracy.
- Automatically saves the best model checkpoint to `food_mobilenet_v2_best.pth`.

### 2. Train on Your Own Dataset
Organize your dataset in standard PyTorch `ImageFolder` structure:
```
my_food_dataset/
├── train/
│   ├── pizza/
│   │   ├── img01.jpg
│   │   └── ...
│   ├── burger/
│   │   └── ...
│   └── sushi/
└── val/
    ├── pizza/
    ├── burger/
    └── sushi/
```

Run training with custom hyperparameters:
```bash
python train.py \
  --data_dir my_food_dataset \
  --epochs 15 \
  --batch_size 32 \
  --lr 0.0003 \
  --output_model my_best_food_model.pth
```

---

## 🧠 MobileNetV2 Architecture Overview

MobileNetV2 is designed for high accuracy with low computational cost:
1. **Depthwise Separable Convolutions:** Splits standard convolution into a $3\times3$ depthwise convolution and a $1\times1$ pointwise convolution, drastically reducing multiply-accumulate operations.
2. **Inverted Residual Blocks:** Features are expanded to high dimensions internally, processed through non-linearities (ReLU6), and projected back to low-dimensional linear bottlenecks.
3. **Shortcut Residual Connections:** Additive skip connections bridge bottleneck layers of matching dimensions, promoting gradient flow during backpropagation.
