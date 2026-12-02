
import os
import time
import gc
import logging

# =====================================
# TENSORFLOW CPU CONFIGURATION
# =====================================

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import tensorflow as tf
import numpy as np

from flask import Flask, request, jsonify
from PIL import Image
from io import BytesIO


# =====================================
# LOGGING CONFIGURATION
# =====================================

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)


# =====================================
# TENSORFLOW THREAD CONFIGURATION
# =====================================

tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)


# =====================================
# FLASK APPLICATION
# =====================================

app = Flask(__name__)

# Maximum upload size: 10 MB
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024


# =====================================
# MODEL PATHS
# =====================================

BINARY_MODEL_PATH = "Waste_NonWaste_Binary_Portable.keras"

MODEL_PATH = "EfficientNetB0_Final.keras"


# =====================================
# LOAD BINARY MODEL
# =====================================

logger.info("Loading Binary Waste Model...")

load_start = time.time()

binary_model = tf.keras.models.load_model(
    BINARY_MODEL_PATH,
    compile=False
)

logger.info(
    "Binary Model Loaded in %.2f seconds",
    time.time() - load_start
)


# =====================================
# LOAD SIX-CLASS MODEL
# =====================================

logger.info("Loading EfficientNetB0 Model...")

load_start = time.time()

model = tf.keras.models.load_model(
    MODEL_PATH,
    compile=False
)

logger.info(
    "EfficientNetB0 Model Loaded in %.2f seconds",
    time.time() - load_start
)


# =====================================
# WASTE CATEGORIES
# =====================================

class_names = [
    "cardboard",
    "glass",
    "metal",
    "organic",
    "paper",
    "plastic"
]


# =====================================
# HOME ROUTE
# =====================================

@app.route("/", methods=["GET"])
def home():

    return "EcoSmart AI API is Running!"


# =====================================
# HEALTH CHECK ROUTE
# =====================================

@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "success": True,
        "message": "EcoSmart AI API is healthy"
    }), 200


# =====================================
# IMAGE PREDICTION ROUTE
# =====================================

@app.route("/predict", methods=["POST"])
def predict():

    start_time = time.time()

    logger.info("PREDICTION STARTED")

    if "image" not in request.files:

        return jsonify({
            "success": False,
            "error": "No image uploaded"
        }), 400

    file = request.files["image"]

    if file.filename == "":

        return jsonify({
            "success": False,
            "error": "No image selected"
        }), 400

    image = None
    image_array = None
    binary_prediction = None
    predictions = None

    try:

        # =====================================
        # STEP 1: READ AND PROCESS IMAGE
        # =====================================

        image = Image.open(
            BytesIO(file.read())
        ).convert("RGB")

        image = image.resize(
            (224, 224),
            Image.Resampling.BILINEAR
        )

        image_array = np.asarray(
            image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        logger.info(
            "IMAGE PROCESSING COMPLETED: %.2f seconds",
            time.time() - start_time
        )


        # =====================================
        # STEP 2: BINARY CLASSIFICATION
        # =====================================

        binary_start = time.time()

       logger.info("STARTING BINARY MODEL INFERENCE")

binary_start = time.time()

binary_prediction = binary_model(
    tf.convert_to_tensor(image_array),
    training=False
).numpy()

logger.info(
    "BINARY INFERENCE FINISHED: %.2f seconds",
    time.time() - binary_start
)

waste_probability = float(binary_prediction[0][0])
        waste_probability = float(
            binary_prediction[0][0]
        )

        logger.info(
            "BINARY PREDICTION COMPLETED: %.2f seconds",
            time.time() - binary_start
        )


        # 0 = Non-Waste
        # 1 = Waste

        if waste_probability < 0.5:

            logger.info("IMAGE IDENTIFIED AS NON-WASTE")

            return jsonify({
                "success": False,
                "error": "This image is not recognized as waste.",
                "status": "non_waste"
            }), 200


        # =====================================
        # STEP 3: SIX-CLASS CLASSIFICATION
        # =====================================

        classification_start = time.time()

        predictions = model.predict(
            image_array,
            verbose=0
        )

        predicted_index = int(
            np.argmax(predictions[0])
        )

        category = class_names[predicted_index]

        confidence = float(
            predictions[0][predicted_index] * 100
        )

        logger.info(
            "6-CLASS PREDICTION COMPLETED: %.2f seconds",
            time.time() - classification_start
        )


        # =====================================
        # STEP 4: CONFIDENCE STATUS
        # =====================================

        if confidence >= 80:

            status = "normal"

        elif confidence >= 50:

            status = "low_confidence"

        else:

            logger.info(
                "UNCERTAIN RESULT: %.2f%%",
                confidence
            )

            return jsonify({
                "success": False,
                "error": "AI cannot confidently classify this image.",
                "status": "uncertain"
            }), 200


        # =====================================
        # STEP 5: RETURN RESULT
        # =====================================

        logger.info(
            "PREDICTION COMPLETED: %s (%.2f%%)",
            category,
            confidence
        )

        logger.info(
            "TOTAL PREDICTION TIME: %.2f seconds",
            time.time() - start_time
        )

        return jsonify({
            "success": True,
            "category": category,
            "confidence": round(confidence, 2),
            "status": status
        }), 200


    except Exception as e:

        logger.exception("PREDICTION ERROR")

        return jsonify({
            "success": False,
            "error": str(e)
        }), 500


    finally:

        # =====================================
        # RELEASE TEMPORARY MEMORY
        # =====================================

        image = None
        image_array = None
        binary_prediction = None
        predictions = None

        gc.collect()


# =====================================
# FILE TOO LARGE ERROR HANDLER
# =====================================

@app.errorhandler(413)
def file_too_large(error):

    return jsonify({
        "success": False,
        "error": "Image size must not exceed 10 MB."
    }), 413


# =====================================
# RUN APPLICATION
# =====================================

if __name__ == "__main__":

    port = int(
        os.environ.get("PORT", 5000)
    )

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
