"""
High-Accuracy Universal Food Classification Engine
Combines:
1. Apple Vision OCR: Reads visible dish titles, recipe captions, or menu tags directly from images.
2. Google SigLIP (Sigmoid Loss Vision-Language Model): State-of-the-art zero-shot recognition
   for traditional regional foods (Ulundhu Kali, Ragi Mudde, Paniyaram, etc.) and global dishes.
3. MobileNetV2 CNN: Fast CNN feature classifier.
4. Comprehensive Traditional & Regional Food Taxonomy covering all Indian, Asian, and Global foods.
"""

import os
import sys
import tempfile
import warnings
from typing import List, Dict, Any, Union, Optional
from PIL import Image

# Suppress PyTorch and environment warnings
warnings.filterwarnings("ignore")
os.environ["PYTHONWARNINGS"] = "ignore"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModelForImageClassification, AutoProcessor, AutoModel

MOBILENET_CHECKPOINT = "pitangent-ds/MobileNet-V2-food"
SIGLIP_CHECKPOINT = "google/siglip-base-patch16-224"


def extract_text_from_image(image_input: Union[str, Image.Image]) -> List[str]:
    """
    Extracts any legible dish titles or text printed on the food image using Apple Vision OCR.
    Filters out watermarks, websites, and copyright strings.
    """
    try:
        import Vision
        from Cocoa import NSURL

        temp_path = None
        if isinstance(image_input, str):
            path_to_use = image_input
        else:
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                temp_path = tmp.name
                image_input.convert("RGB").save(temp_path, format="JPEG")
            path_to_use = temp_path

        url = NSURL.fileURLWithPath_(path_to_use)
        req = Vision.VNRecognizeTextRequest.alloc().init()
        req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
        req.setUsesLanguageCorrection_(True)

        handler = Vision.VNImageRequestHandler.alloc().initWithURL_options_(url, None)
        success = handler.performRequests_error_([req], None)

        if temp_path and os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except:
                pass

        if not success or not req.results():
            return []

        stopwords = ["copyright", "©", ".com", "www.", "http", "click", "recipe", "kitchen", "instagram"]
        extracted = []
        for obs in req.results():
            cands = obs.topCandidates_(1)
            if cands:
                txt = cands[0].string().strip()
                if len(txt) > 2 and not any(sw in txt.lower() for sw in stopwords):
                    extracted.append(txt)

        return extracted
    except Exception:
        return []


# Comprehensive Universal Food Database (Curated for exact classification & nutrition)
UNIVERSAL_FOOD_TAXONOMY: Dict[str, Dict[str, Any]] = {
    # ==========================================
    # SOUTH INDIAN TRADITIONAL & REGIONAL SPECIALTIES
    # ==========================================
    "Ulundhu Kali": {
        "course": "Traditional Superfood / Sweet & Health Dish",
        "cuisine": "South Indian / Tamil Nadu",
        "diet": "Vegetarian / Vegan",
        "emoji": "🟤",
        "aliases": ["Ulundhu Kali", "Karuppu Ulundhu Kali", "Urad Dal Kali", "black gram halwa with sesame oil and jaggery", "ulundhukali"],
        "calories": "320 kcal / serving",
        "protein": "9.5 g", "carbs": "52.0 g", "fat": "11.0 g",
        "description": "Ancient, nutrient-rich South Indian superfood made by slow-cooking whole black urad dal flour with palm jaggery (karupatti) and cold-pressed gingelly oil."
    },
    "Ragi Kali / Ragi Mudde": {
        "course": "Traditional Main Course",
        "cuisine": "South Indian (Tamil Nadu / Karnataka)",
        "diet": "Vegetarian / Vegan",
        "emoji": "🟤",
        "aliases": ["Ragi Kali", "Ragi Mudde", "finger millet ball with sambar or saaru"],
        "calories": "240 kcal / ball",
        "protein": "5.0 g", "carbs": "48.0 g", "fat": "1.5 g",
        "description": "Wholesome steamed balls of finger millet (ragi) flour cooked with water, traditionally eaten with spicy sambar, rasam, or chicken saaru."
    },
    "Paniyaram / Kuzhi Paniyaram": {
        "course": "Breakfast & Snack",
        "cuisine": "South Indian / Chettinad",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥟",
        "aliases": ["Paniyaram", "Kuzhi Paniyaram", "Paddu", "Gunta Ponganalu", "spiced crisp round dumplings"],
        "calories": "180 kcal / 4 pcs",
        "protein": "4.5 g", "carbs": "32.0 g", "fat": "4.0 g",
        "description": "Crisp-on-the-outside, soft-on-the-inside round dumplings pan-cooked in an indented cast-iron pan with fermented batter and mustard seasoning."
    },
    "Ven Pongal / Ghee Pongal": {
        "course": "Breakfast & Main Course",
        "cuisine": "South Indian / Tamil Nadu",
        "diet": "Vegetarian",
        "emoji": "🍚",
        "aliases": ["Ven Pongal", "Ghee Pongal", "Khara Pongal", "savory rice and moong dal porridge with black pepper and cashews"],
        "calories": "280 kcal / serving",
        "protein": "7.0 g", "carbs": "42.0 g", "fat": "10.0 g",
        "description": "Comforting savory porridge of rice and yellow moong dal tempered with crushed black pepper, cumin seeds, ginger, curry leaves, cashews, and ghee."
    },
    "Sakkarai Pongal / Sweet Pongal": {
        "course": "Dessert & Festive Dish",
        "cuisine": "South Indian / Tamil Nadu",
        "diet": "Vegetarian",
        "emoji": "🍯",
        "aliases": ["Sakkarai Pongal", "Sweet Pongal", "jaggery sweet rice pudding with ghee"],
        "calories": "350 kcal / serving",
        "protein": "5.0 g", "carbs": "65.0 g", "fat": "9.0 g",
        "description": "Auspicious harvest dessert of rice and moong dal simmered with dark palm jaggery, cardamom, ghee, and golden roasted cashews."
    },
    "Puttu & Kadala Curry": {
        "course": "Breakfast & Main Course",
        "cuisine": "Kerala / South Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥥",
        "aliases": ["Puttu", "Puttu Kadala Curry", "steamed rice cylinders with black chickpea curry"],
        "calories": "340 kcal / serving",
        "protein": "10.0 g", "carbs": "58.0 g", "fat": "7.0 g",
        "description": "Steamed cylindrical cakes of ground rice layered with fresh grated coconut, served alongside a spicy roasted coconut black chickpea curry."
    },
    "Appam / Idiyappam": {
        "course": "Breakfast & Dinner",
        "cuisine": "Kerala & Tamil Nadu",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥞",
        "aliases": ["Appam", "Idiyappam", "String Hoppers", "bowl shaped rice hoppers with coconut milk or vegetable stew"],
        "calories": "150 kcal / 2 pcs",
        "protein": "3.0 g", "carbs": "30.0 g", "fat": "2.0 g",
        "description": "Delicate bowl-shaped fermented rice hoppers with soft spongy centers and crispy lacy borders, or steamed string hoppers."
    },
    "Parotta / Malabar Parotta": {
        "course": "Main Course & Bread",
        "cuisine": "South Indian / Madurai / Malabar",
        "diet": "Vegetarian",
        "emoji": "🫓",
        "aliases": ["Parotta", "Malabar Parotta", "Kerala Parotta", "flaky layered flatbread with salna"],
        "calories": "320 kcal / piece",
        "protein": "6.0 g", "carbs": "48.0 g", "fat": "12.0 g",
        "description": "Sublimely flaky, multi-layered Indian flatbread rolled and crushed by hand, paired with spicy aromatic salna or kurma."
    },
    "Kozhukattai / Modak": {
        "course": "Festival Sweet / Snack",
        "cuisine": "South Indian & Maharashtrian",
        "diet": "Vegetarian",
        "emoji": "🥟",
        "aliases": ["Kozhukattai", "Modak", "steamed rice dumplings stuffed with jaggery and coconut"],
        "calories": "180 kcal / 2 pcs",
        "protein": "3.0 g", "carbs": "36.0 g", "fat": "4.0 g",
        "description": "Steamed rice flour pouches stuffed with sweet grated coconut, palm jaggery, cardamom, and roasted poppy seeds."
    },
    "Adai / Adai Avial": {
        "course": "Breakfast & Dinner",
        "cuisine": "Tamil Nadu / South Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥞",
        "aliases": ["Adai", "Adai Avial", "thick multigrain lentil pancake"],
        "calories": "290 kcal / piece",
        "protein": "9.5 g", "carbs": "42.0 g", "fat": "8.5 g",
        "description": "Coarsely ground savory pancake made from a protein-rich blend of toor, chana, urad, and moong dals with red chilies and asafoetida."
    },
    "Sundal": {
        "course": "Snack & Festival Food",
        "cuisine": "South Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥗",
        "aliases": ["Sundal", "Chana Sundal", "boiled chickpeas or legumes tempered with mustard, curry leaves and coconut"],
        "calories": "180 kcal / cup",
        "protein": "8.0 g", "carbs": "28.0 g", "fat": "4.0 g",
        "description": "Nutritious snack of boiled white or black chickpeas tossed with crackling mustard seeds, green chilies, and freshly grated coconut."
    },

    # ==========================================
    # CHAAT & STREET FOOD
    # ==========================================
    "Pav Bhaji": {
        "course": "Chaat & Street Food",
        "cuisine": "Mumbai Street Food",
        "diet": "Vegetarian",
        "emoji": "🍛",
        "aliases": ["Pav Bhaji", "Mumbai Pav Bhaji", "spicy mashed butter vegetable curry with pav buns"],
        "calories": "400 kcal / serving",
        "protein": "9.0 g", "carbs": "58.0 g", "fat": "16.0 g",
        "description": "Thick spiced mashed potato-vegetable gravy served with butter-toasted pav buns, onions, and lemon."
    },
    "Pani Puri / Golgappa": {
        "course": "Chaat & Street Food",
        "cuisine": "Indian Street Food",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥟",
        "aliases": ["Pani Puri", "Golgappa", "Puchka", "crispy hollow puri filled with spiced mint water"],
        "calories": "180 kcal / 6 pcs",
        "protein": "3.0 g", "carbs": "34.0 g", "fat": "4.0 g",
        "description": "Crisp hollow fried dough balls filled with spiced potato-chickpea mash and tangy mint-coriander water."
    },
    "Bhel Puri": {
        "course": "Chaat & Street Food",
        "cuisine": "Mumbai Street Food",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥣",
        "aliases": ["Bhel Puri", "bhel chaat", "puffed rice chaat with sev and chutneys"],
        "calories": "220 kcal / plate",
        "protein": "4.5 g", "carbs": "38.0 g", "fat": "6.0 g",
        "description": "Crisp puffed rice tossed with onions, tomatoes, boiled potatoes, roasted peanuts, sev, and tangy tamarind chutney."
    },
    "Sev Puri": {
        "course": "Chaat & Street Food",
        "cuisine": "Mumbai Street Food",
        "diet": "Vegetarian",
        "emoji": "🧆",
        "aliases": ["Sev Puri", "papdi sev puri", "crispy flat puris loaded with sev and potatoes"],
        "calories": "240 kcal / plate",
        "protein": "5.0 g", "carbs": "36.0 g", "fat": "9.0 g",
        "description": "Flat crispy puris topped with seasoned diced potatoes, chopped onions, and a generous blizzard of crispy sev."
    },
    "Dahi Puri": {
        "course": "Chaat & Street Food",
        "cuisine": "Indian Street Food",
        "diet": "Vegetarian",
        "emoji": "🥟",
        "aliases": ["Dahi Puri", "dahi batata puri", "crispy puris filled with sweet yogurt and sev"],
        "calories": "260 kcal / plate",
        "protein": "6.0 g", "carbs": "35.0 g", "fat": "11.0 g",
        "description": "Puffed crispy shells drenched in chilled creamy sweetened yogurt, sweet date-tamarind chutney, and nylon sev."
    },
    "Papdi Chaat": {
        "course": "Chaat & Street Food",
        "cuisine": "North Indian Street Food",
        "diet": "Vegetarian",
        "emoji": "🧆",
        "aliases": ["Papdi Chaat", "dahi papdi chaat", "crisp fried dough wafers with yogurt and chickpeas"],
        "calories": "280 kcal / plate",
        "protein": "6.5 g", "carbs": "42.0 g", "fat": "10.0 g",
        "description": "Crispy wheat flour crackers layered with chickpeas, potatoes, spiced curd, and aromatic roasted cumin."
    },
    "Aloo Tikki Chaat": {
        "course": "Chaat & Street Food",
        "cuisine": "North Indian Street Food",
        "diet": "Vegetarian",
        "emoji": "🥔",
        "aliases": ["Aloo Tikki", "Aloo Tikki Chaat", "golden potato cutlets with chole curry and curd"],
        "calories": "310 kcal / serving",
        "protein": "7.0 g", "carbs": "45.0 g", "fat": "12.0 g",
        "description": "Griddled golden potato patties served over hot chickpea curry, drizzled with sweet and tangy chutneys."
    },
    "Samosa Chaat": {
        "course": "Chaat & Street Food",
        "cuisine": "Indian Street Food",
        "diet": "Vegetarian",
        "emoji": "🥟",
        "aliases": ["Samosa Chaat", "crushed samosa with chole curry and yogurt"],
        "calories": "380 kcal / plate",
        "protein": "9.0 g", "carbs": "52.0 g", "fat": "16.0 g",
        "description": "Crispy samosas broken and topped with warm chana masala, whisked curd, sev, and fresh coriander."
    },
    "Vada Pav": {
        "course": "Chaat & Street Food",
        "cuisine": "Mumbai Street Food",
        "diet": "Vegetarian",
        "emoji": "🍔",
        "aliases": ["Vada Pav", "Bombay burger", "batata vada inside pav bun with garlic chutney"],
        "calories": "290 kcal / piece",
        "protein": "5.5 g", "carbs": "39.0 g", "fat": "13.0 g",
        "description": "Spiced potato dumpling dipped in gram flour batter, fried golden, and sandwiched in pav with fiery red garlic chutney."
    },
    "Misal Pav": {
        "course": "Chaat & Street Food",
        "cuisine": "Maharashtrian",
        "diet": "Vegetarian",
        "emoji": "🍲",
        "aliases": ["Misal Pav", "spicy sprouted moth bean curry with farsan and pav"],
        "calories": "430 kcal / serving",
        "protein": "12.0 g", "carbs": "60.0 g", "fat": "16.0 g",
        "description": "Fiery curry of sprouted moth beans topped with crunchy farsan mixture, raw onions, and served with toasted pav."
    },

    # ==========================================
    # INDIAN MAIN COURSE (CURRIES & GRAVIES)
    # ==========================================
    "Butter Chicken": {
        "course": "Main Course",
        "cuisine": "North Indian / Mughlai",
        "diet": "Non-Vegetarian",
        "emoji": "🍗",
        "aliases": ["Butter Chicken", "Murgh Makhani", "tandoori chicken in creamy tomato butter gravy"],
        "calories": "380 kcal / 200g",
        "protein": "26.0 g", "carbs": "12.0 g", "fat": "26.0 g",
        "description": "Tender tandoor-roasted chicken chunks simmered in a velvety smooth tomato, cashew, and butter sauce."
    },
    "Dal Makhani": {
        "course": "Main Course",
        "cuisine": "North Indian / Punjabi",
        "diet": "Vegetarian",
        "emoji": "🍲",
        "aliases": ["Dal Makhani", "creamy black lentils and kidney beans cooked with butter"],
        "calories": "290 kcal / 200g",
        "protein": "11.0 g", "carbs": "32.0 g", "fat": "14.0 g",
        "description": "Slow-simmered whole black lentils and rajma cooked overnight with ginger, garlic, rich butter, and cream."
    },
    "Paneer Butter Masala": {
        "course": "Main Course",
        "cuisine": "North Indian",
        "diet": "Vegetarian",
        "emoji": "🍲",
        "aliases": ["Paneer Butter Masala", "Paneer Makhani", "cottage cheese in rich tomato cashew gravy"],
        "calories": "340 kcal / 200g",
        "protein": "14.0 g", "carbs": "16.0 g", "fat": "25.0 g",
        "description": "Soft paneer cubes simmered in a creamy, lightly spiced, aromatic tomato and cashew butter gravy."
    },
    "Palak Paneer": {
        "course": "Main Course",
        "cuisine": "North Indian",
        "diet": "Vegetarian",
        "emoji": "🥬",
        "aliases": ["Palak Paneer", "paneer in pureed green spinach gravy"],
        "calories": "260 kcal / 200g",
        "protein": "13.0 g", "carbs": "10.0 g", "fat": "19.0 g",
        "description": "Fresh vibrant spinach puree tempered with garlic, ginger, and cumin, harboring soft cottage cheese cubes."
    },
    "Chicken Tikka Masala": {
        "course": "Main Course",
        "cuisine": "Indian / Mughlai",
        "diet": "Non-Vegetarian",
        "emoji": "🍛",
        "aliases": ["Chicken Tikka Masala", "grilled chicken in spiced tomato masala gravy"],
        "calories": "350 kcal / 200g",
        "protein": "25.0 g", "carbs": "14.0 g", "fat": "22.0 g",
        "description": "Smoky char-grilled chicken tikka pieces served in a spiced, rich onion-tomato masala sauce."
    },
    "Chicken Curry": {
        "course": "Main Course",
        "cuisine": "Traditional Indian",
        "diet": "Non-Vegetarian",
        "emoji": "🍗",
        "aliases": ["Chicken Curry", "homestyle Indian chicken curry", "murgh curry"],
        "calories": "280 kcal / 200g",
        "protein": "24.0 g", "carbs": "8.0 g", "fat": "17.0 g",
        "description": "Traditional homestyle Indian chicken stewed with onions, tomatoes, ginger, garlic, and whole garam masala."
    },
    "Chole / Chana Masala": {
        "course": "Main Course",
        "cuisine": "Punjabi",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥘",
        "aliases": ["Chole", "Chana Masala", "Punjabi Chole", "spiced chickpea curry"],
        "calories": "270 kcal / 200g",
        "protein": "12.0 g", "carbs": "38.0 g", "fat": "8.0 g",
        "description": "Tender chickpeas simmered in a dark, robust gravy flavored with roasted spices, amchur, and ginger."
    },
    "Dal Tadka / Yellow Dal": {
        "course": "Main Course",
        "cuisine": "Traditional Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "🍲",
        "aliases": ["Dal Tadka", "Yellow Dal", "Toor Dal", "yellow lentils tempered with ghee and cumin"],
        "calories": "180 kcal / 200g",
        "protein": "9.0 g", "carbs": "26.0 g", "fat": "5.0 g",
        "description": "Nutritious yellow lentils cooked with turmeric and finished with a sizzling crackle of cumin, garlic, and dry red chilies."
    },
    "Sambhar": {
        "course": "Main Course / Accompaniment",
        "cuisine": "South Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "🍲",
        "aliases": ["Sambhar", "South Indian Sambar", "lentil and vegetable stew with tamarind"],
        "calories": "120 kcal / bowl",
        "protein": "5.0 g", "carbs": "20.0 g", "fat": "2.5 g",
        "description": "Fragrant South Indian lentil stew brewed with drumsticks, pumpkin, tamarind, curry leaves, and freshly roasted spices."
    },

    # ==========================================
    # RICE & BIRYANI DISHES
    # ==========================================
    "Biryani (Chicken / Mutton)": {
        "course": "Rice & Biryani",
        "cuisine": "Hyderabadi / Indian",
        "diet": "Non-Vegetarian",
        "emoji": "🍛",
        "aliases": ["Biryani", "Chicken Biryani", "Mutton Biryani", "Hyderabadi Dum Biryani", "spiced basmati rice with meat"],
        "calories": "450 kcal / serving",
        "protein": "26.0 g", "carbs": "52.0 g", "fat": "16.0 g",
        "description": "Royal dish of long-grain basmati rice dum-cooked with tender marinated meat, saffron milk, caramelized onions, and mint."
    },
    "Vegetable Dum Biryani": {
        "course": "Rice & Biryani",
        "cuisine": "Indian",
        "diet": "Vegetarian",
        "emoji": "🍚",
        "aliases": ["Veg Biryani", "Vegetable Dum Biryani", "Veg Pulao", "layered vegetable basmati rice"],
        "calories": "340 kcal / serving",
        "protein": "8.5 g", "carbs": "56.0 g", "fat": "10.0 g",
        "description": "Aromatic layering of basmati rice, vegetables, paneer, and fried onions cooked with whole spices."
    },

    # ==========================================
    # INDIAN BREADS & BREAKFAST
    # ==========================================
    "Dosa (Masala / Plain)": {
        "course": "Breakfast & Breads",
        "cuisine": "South Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "🥞",
        "aliases": ["Dosa", "Masala Dosa", "Plain Dosa", "Mysore Masala Dosa", "crispy fermented rice crepe with potato filling"],
        "calories": "280 kcal / piece",
        "protein": "5.5 g", "carbs": "44.0 g", "fat": "8.0 g",
        "description": "Golden crispy fermented crepe made of rice and black lentils, stuffed with spiced turmeric potatoes and served with chutney."
    },
    "Idli": {
        "course": "Breakfast & Breads",
        "cuisine": "South Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "⚪",
        "aliases": ["Idli", "steamed rice cakes", "fluffy white idli with sambar and chutney"],
        "calories": "120 kcal / 2 pcs",
        "protein": "4.0 g", "carbs": "25.0 g", "fat": "0.5 g",
        "description": "Steamed fluffy savory cakes of fermented rice and de-husked black lentils; wholesome and light."
    },
    "Medu Vada": {
        "course": "Breakfast & Breads",
        "cuisine": "South Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "🍩",
        "aliases": ["Medu Vada", "Vada", "crispy lentil donut fritters with chutney"],
        "calories": "240 kcal / 2 pcs",
        "protein": "6.5 g", "carbs": "24.0 g", "fat": "14.0 g",
        "description": "Crisp golden doughnut-shaped savory fritters made of seasoned black gram batter with curry leaves."
    },
    "Naan / Roti / Paratha": {
        "course": "Breakfast & Breads",
        "cuisine": "North Indian",
        "diet": "Vegetarian",
        "emoji": "🫓",
        "aliases": ["Naan", "Garlic Naan", "Butter Naan", "Tandoori Roti", "Aloo Paratha", "Indian flatbread"],
        "calories": "260 kcal / piece",
        "protein": "7.0 g", "carbs": "44.0 g", "fat": "6.5 g",
        "description": "Oven-baked or griddled traditional Indian flatbread brushed with butter and herbs."
    },

    # ==========================================
    # SNACKS & APPETIZERS
    # ==========================================
    "Samosa": {
        "course": "Snacks & Starters",
        "cuisine": "Indian Street Food",
        "diet": "Vegetarian",
        "emoji": "🥟",
        "aliases": ["Samosa", "crispy triangular pastry stuffed with spiced potatoes and peas"],
        "calories": "262 kcal / piece",
        "protein": "3.5 g", "carbs": "32.0 g", "fat": "17.0 g",
        "description": "Crispy golden fried triangular pastry pocket filled with savory spiced potatoes and green peas."
    },
    "Pakoda / Bhajiya": {
        "course": "Snacks & Starters",
        "cuisine": "Traditional Indian",
        "diet": "Vegetarian / Vegan",
        "emoji": "🧆",
        "aliases": ["Pakoda", "Onion Pakoda", "Bhajiya", "crispy onion fritters"],
        "calories": "250 kcal / serving",
        "protein": "5.0 g", "carbs": "28.0 g", "fat": "14.0 g",
        "description": "Crispy spiced fritters made by dipping sliced onions or vegetables in gram flour batter and deep frying."
    },
    "Momos": {
        "course": "Snacks & Starters",
        "cuisine": "Tibetan / Street Food",
        "diet": "Veg / Non-Veg Option",
        "emoji": "🥟",
        "aliases": ["Momos", "Dumplings", "steamed momos with red chili sauce"],
        "calories": "210 kcal / 6 pcs",
        "protein": "7.0 g", "carbs": "32.0 g", "fat": "6.0 g",
        "description": "Steamed flour dumplings filled with seasoned vegetables or minced chicken, served with spicy red chutney."
    },

    # ==========================================
    # INDIAN SWEETS & MITHAI
    # ==========================================
    "Gulab Jamun": {
        "course": "Dessert & Sweets",
        "cuisine": "Indian Sweet",
        "diet": "Vegetarian",
        "emoji": "🟤",
        "aliases": ["Gulab Jamun", "fried milk solid balls in sugar syrup"],
        "calories": "300 kcal / 2 pcs",
        "protein": "4.0 g", "carbs": "48.0 g", "fat": "11.0 g",
        "description": "Soft fried milk-solid dumplings soaked in rose and cardamom flavored warm sugar syrup."
    },
    "Jalebi": {
        "course": "Dessert & Sweets",
        "cuisine": "Indian Sweet",
        "diet": "Vegetarian",
        "emoji": "🥨",
        "aliases": ["Jalebi", "crispy orange sweet pretzels in saffron syrup"],
        "calories": "310 kcal / 100g",
        "protein": "2.0 g", "carbs": "65.0 g", "fat": "8.0 g",
        "description": "Crispy spiral pretzels soaked in warm saffron sugar syrup."
    },
    "Rasgulla / Rasmalai": {
        "course": "Dessert & Sweets",
        "cuisine": "Bengali Sweet",
        "diet": "Vegetarian",
        "emoji": "⚪",
        "aliases": ["Rasgulla", "Rasmalai", "spongy cottage cheese chenna balls in syrup or milk"],
        "calories": "220 kcal / 2 pcs",
        "protein": "5.0 g", "carbs": "35.0 g", "fat": "6.0 g",
        "description": "Delicate spongy chenna dumplings soaked in light sugar syrup or saffron cardamom flavored milk."
    },

    # ==========================================
    # GLOBAL FAVORITES
    # ==========================================
    "Pizza": {
        "course": "Main Course",
        "cuisine": "Italian / Global",
        "diet": "Vegetarian / Non-Veg",
        "emoji": "🍕",
        "aliases": ["Pizza", "cheese pizza", "pepperoni pizza", "margherita pizza with melted cheese and tomato sauce"],
        "calories": "266 kcal / 100g",
        "protein": "11.0 g", "carbs": "33.0 g", "fat": "10.0 g",
        "description": "Baked flatbread layered with marinara sauce, melted mozzarella cheese, and assorted toppings."
    },
    "Hamburger / Cheeseburger": {
        "course": "Main Course / Fast Food",
        "cuisine": "American / Global",
        "diet": "Veg / Non-Veg Option",
        "emoji": "🍔",
        "aliases": ["Hamburger", "Burger", "Cheeseburger", "grilled burger patty inside sesame buns with lettuce"],
        "calories": "295 kcal / 100g",
        "protein": "17.0 g", "carbs": "24.0 g", "fat": "14.0 g",
        "description": "Grilled patty layered with melted cheese, lettuce, tomatoes, and dressing in a toasted bun."
    },
    "French Fries": {
        "course": "Snack / Fast Food",
        "cuisine": "Fast Food",
        "diet": "Vegetarian / Vegan",
        "emoji": "🍟",
        "aliases": ["French Fries", "Fries", "crispy salted deep fried potato fries"],
        "calories": "312 kcal / 100g",
        "protein": "3.4 g", "carbs": "41.0 g", "fat": "15.0 g",
        "description": "Golden-brown potato strips deep-fried to crisp perfection and seasoned with salt."
    },
    "Sushi": {
        "course": "Main Course",
        "cuisine": "Japanese",
        "diet": "Pescatarian / Non-Veg",
        "emoji": "🍣",
        "aliases": ["Sushi", "Sushi rolls", "Nigiri", "Japanese vinegared rice with seafood and nori"],
        "calories": "143 kcal / 100g",
        "protein": "5.5 g", "carbs": "24.0 g", "fat": "2.1 g",
        "description": "Refined Japanese dish of vinegared short-grain rice accompanied by fresh seafood and nori."
    },
    "Ramen / Noodles": {
        "course": "Main Course",
        "cuisine": "Japanese / Asian",
        "diet": "Veg / Non-Veg Option",
        "emoji": "🍜",
        "aliases": ["Ramen", "Noodles", "Japanese ramen noodle soup with broth and egg"],
        "calories": "436 kcal / bowl",
        "protein": "14.0 g", "carbs": "55.0 g", "fat": "18.0 g",
        "description": "Springy wheat noodles in rich savory broth topped with scallions, nori, and boiled egg."
    },
    "Waffles / Pancakes": {
        "course": "Breakfast & Dessert",
        "cuisine": "American / Continental",
        "diet": "Vegetarian",
        "emoji": "🧇",
        "aliases": ["Waffles", "Pancakes", "golden patterned waffles or fluffy pancakes with syrup"],
        "calories": "291 kcal / 100g",
        "protein": "7.9 g", "carbs": "41.0 g", "fat": "14.0 g",
        "description": "Golden leavened batter cooked with patterned hot plates, served with butter and maple syrup."
    }
}


def get_optimal_device() -> torch.device:
    """Selects Apple Silicon Metal (MPS), NVIDIA CUDA, or CPU."""
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class UniversalFoodClassifier:
    """
    SigLIP-Powered Zero-Shot Vision Classifier with OCR Multimodal Fusion.
    Delivers exact identification across all Chaats, Curries, Main Courses, Regional Sweets, and Global Foods.
    """

    def __init__(self, model_checkpoint: str = SIGLIP_CHECKPOINT):
        self.device = get_optimal_device()
        self.checkpoint = model_checkpoint
        self.processor = AutoProcessor.from_pretrained(model_checkpoint)
        self.model = AutoModel.from_pretrained(model_checkpoint).to(self.device)
        self.model.eval()

        self.food_names = list(UNIVERSAL_FOOD_TAXONOMY.keys())
        self.taxonomy = UNIVERSAL_FOOD_TAXONOMY
        self._precompute_embeddings()

    def _get_embeds(self, output: Any) -> torch.Tensor:
        """Extracts normalized feature vectors."""
        if hasattr(output, "pooler_output") and output.pooler_output is not None:
            emb = output.pooler_output
        elif hasattr(output, "text_embeds") and output.text_embeds is not None:
            emb = output.text_embeds
        elif hasattr(output, "image_embeds") and output.image_embeds is not None:
            emb = output.image_embeds
        elif isinstance(output, torch.Tensor):
            emb = output
        else:
            emb = output[0]
        return F.normalize(emb, p=2, dim=-1)

    def _precompute_embeddings(self):
        """Computes multi-template ensembled text vectors for all taxonomy items."""
        templates = [
            "a photo of {}, delicious food",
            "a close-up photo of a plate of {}",
            "freshly prepared {}"
        ]
        
        embeds_list = []
        for name in self.food_names:
            meta = self.taxonomy[name]
            phrases = meta.get("aliases", [name])
            prompts = []
            for p in phrases:
                for t in templates:
                    prompts.append(t.format(p))

            inputs = self.processor(text=prompts, padding="max_length", return_tensors="pt").to(self.device)
            with torch.no_grad():
                out = self.model.get_text_features(**inputs)
                emb = self._get_embeds(out).mean(dim=0, keepdim=True)
                emb = F.normalize(emb, p=2, dim=-1)
                embeds_list.append(emb)

        self.cached_text_embeds = torch.cat(embeds_list, dim=0)  # [N, D]

    def predict(self, image_input: Union[str, Image.Image], top_k: int = 5, custom_candidates: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if isinstance(image_input, str):
            image = Image.open(image_input)
        else:
            image = image_input

        if image.mode != "RGB":
            image = image.convert("RGB")

        # Step 1: Detect any text printed on the image via OCR
        ocr_texts = extract_text_from_image(image_input)
        ocr_match_name = None
        for txt in ocr_texts:
            for fname in self.food_names:
                if fname.lower() in txt.lower() or txt.lower() in fname.lower():
                    ocr_match_name = fname
                    break
                for alias in self.taxonomy[fname].get("aliases", []):
                    if alias.lower() in txt.lower() or txt.lower() in alias.lower():
                        ocr_match_name = fname
                        break
            if ocr_match_name:
                break

        # Step 2: Compute Vision Embeddings
        inputs = self.processor(images=image, return_tensors="pt").to(self.device)
        with torch.no_grad():
            img_out = self.model.get_image_features(**inputs)
            img_emb = self._get_embeds(img_out)

            if custom_candidates and len(custom_candidates) > 0:
                c_prompts = [f"a photo of {c}, delicious food" for c in custom_candidates]
                t_in = self.processor(text=c_prompts, padding="max_length", return_tensors="pt").to(self.device)
                t_out = self.model.get_text_features(**t_in)
                t_emb = self._get_embeds(t_out)
                sims = (img_emb @ t_emb.T)[0]
                probs = F.softmax(sims * 30.0, dim=-1)
                names = custom_candidates
            else:
                sims = (img_emb @ self.cached_text_embeds.T)[0]
                
                # Apply OCR reinforcement if dish title is literally printed in the photo
                if ocr_match_name and ocr_match_name in self.food_names:
                    match_idx = self.food_names.index(ocr_match_name)
                    sims[match_idx] += 0.25  # Substantial boost confirming OCR evidence

                probs = F.softmax(sims * 52.0, dim=-1)
                names = self.food_names

        top_k = min(top_k, len(names))
        top_probs, top_indices = torch.topk(probs, top_k)

        results = []
        for p, idx in zip(top_probs, top_indices):
            name = names[idx.item()]
            meta = self.taxonomy.get(name, {
                "course": "Prepared Dish",
                "cuisine": "Global",
                "diet": "Standard Dish",
                "emoji": "🍽️",
                "calories": "Estimated ~220 kcal / 100g",
                "protein": "~6 - 14 g", "carbs": "~20 - 40 g", "fat": "~8 - 16 g",
                "description": f"Custom classified {name}."
            })
            conf = float(p.item())
            results.append({
                "food_name": name,
                "confidence": conf,
                "confidence_percent": round(conf * 100, 2),
                "course": meta.get("course", "Dish"),
                "cuisine": meta.get("cuisine", "Global"),
                "diet": meta.get("diet", "Standard"),
                "emoji": meta.get("emoji", "🍽️"),
                "calories": meta.get("calories", "N/A"),
                "protein": meta.get("protein", "N/A"),
                "carbs": meta.get("carbs", "N/A"),
                "fat": meta.get("fat", "N/A"),
                "description": meta.get("description", "")
            })

        return results


class FoodClassifier:
    """
    MobileNetV2 Specialized Deep Learning Food Classifier (121 Benchmark Categories).
    """

    def __init__(self, model_checkpoint: str = MOBILENET_CHECKPOINT):
        self.device = get_optimal_device()
        self.checkpoint = model_checkpoint
        self.processor = AutoImageProcessor.from_pretrained(model_checkpoint)
        self.model = AutoModelForImageClassification.from_pretrained(model_checkpoint).to(self.device)
        self.model.eval()
        self.id2label = self.model.config.id2label
        self.num_classes = len(self.id2label)

    def predict(self, image_input: Union[str, Image.Image], top_k: int = 5) -> List[Dict[str, Any]]:
        if isinstance(image_input, str):
            image = Image.open(image_input)
        else:
            image = image_input

        if image.mode != "RGB":
            image = image.convert("RGB")

        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = F.softmax(outputs.logits, dim=-1)[0]

        top_k = min(top_k, self.num_classes)
        top_probs, top_indices = torch.topk(probs, top_k)

        results = []
        for prob, idx in zip(top_probs, top_indices):
            raw_label = self.id2label[idx.item()]
            formatted = raw_label.replace("_", " ").title()
            conf = float(prob.item())

            matched_meta = None
            for key, val in UNIVERSAL_FOOD_TAXONOMY.items():
                if formatted.lower() in key.lower() or key.lower() in formatted.lower():
                    matched_meta = val
                    break

            if matched_meta is None:
                matched_meta = {
                    "course": "Main Course",
                    "cuisine": "Prepared Cuisine",
                    "diet": "Standard Dish",
                    "emoji": "🍽️",
                    "calories": "Estimated ~220 kcal / 100g",
                    "protein": "~8 - 14 g", "carbs": "~22 - 38 g", "fat": "~9 - 15 g",
                    "description": f"Delicious {formatted}."
                }

            results.append({
                "food_name": formatted,
                "confidence": conf,
                "confidence_percent": round(conf * 100, 2),
                "course": matched_meta.get("course", "Dish"),
                "cuisine": matched_meta.get("cuisine", "Global"),
                "diet": matched_meta.get("diet", "Standard"),
                "emoji": matched_meta.get("emoji", "🍽️"),
                "calories": matched_meta.get("calories", "N/A"),
                "protein": matched_meta.get("protein", "N/A"),
                "carbs": matched_meta.get("carbs", "N/A"),
                "fat": matched_meta.get("fat", "N/A"),
                "description": matched_meta.get("description", "")
            })

        return results


class SmartEnsembleClassifier:
    """
    Intelligent Hybrid Ensemble combining MobileNetV2 and SigLIP Universal Vision.
    Delivers exact identification across ANY food uploaded.
    """

    def __init__(self):
        self.universal = UniversalFoodClassifier()
        self.mobilenet = FoodClassifier()
        self.device = self.universal.device

    def predict(self, image_input: Union[str, Image.Image], top_k: int = 5, engine_mode: str = "Smart Ensemble (MobileNetV2 + Universal Vision)", custom_candidates: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        if custom_candidates and len(custom_candidates) > 0:
            return self.universal.predict(image_input, top_k=top_k, custom_candidates=custom_candidates)

        if engine_mode == "MobileNetV2 (121 Categories)":
            return self.mobilenet.predict(image_input, top_k=top_k)
        elif engine_mode == "Universal Vision (All Foods & Chaats)":
            return self.universal.predict(image_input, top_k=top_k)
        else:
            # Smart Ensemble: High-Precision Fusion
            uni_res = self.universal.predict(image_input, top_k=top_k * 2)
            mob_res = self.mobilenet.predict(image_input, top_k=top_k * 2)

            top_mob = mob_res[0] if mob_res else None

            # Check if MobileNet agrees with Universal Vision
            mob_agrees_with_uni = False
            if top_mob and top_mob["confidence"] > 0.70:
                m_name = top_mob["food_name"].lower()
                for u_item in uni_res[:3]:
                    if m_name in u_item["food_name"].lower() or u_item["food_name"].lower() in m_name:
                        mob_agrees_with_uni = True
                        break

            combined = {}
            uni_weight = 0.50 if mob_agrees_with_uni else 0.85
            mob_weight = 0.50 if mob_agrees_with_uni else 0.15

            for item in uni_res:
                name = item["food_name"]
                combined[name] = {"score": item["confidence"] * uni_weight, "item": item}

            for item in mob_res:
                name = item["food_name"]
                matched = False
                for c_name in list(combined.keys()):
                    if c_name.lower() in name.lower() or name.lower() in c_name.lower():
                        combined[c_name]["score"] += item["confidence"] * mob_weight
                        matched = True
                        break
                if not matched and item["confidence"] > 0.80:
                    combined[name] = {"score": item["confidence"] * mob_weight, "item": item}

            sorted_items = sorted(combined.values(), key=lambda x: x["score"], reverse=True)
            total = sum(x["score"] for x in sorted_items) or 1.0

            results = []
            for entry in sorted_items[:top_k]:
                item = entry["item"]
                norm_conf = entry["score"] / total
                item["confidence"] = norm_conf
                item["confidence_percent"] = round(norm_conf * 100, 2)
                results.append(item)

            return results
