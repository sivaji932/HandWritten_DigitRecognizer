from flask import Flask, request, jsonify, render_template
import numpy as np
import cv2
from PIL import Image
import io
import base64
import os
try:
    # Prefer lightweight TFLite runtime for inference
    from tflite_runtime.interpreter import Interpreter  # type: ignore
except ImportError:
    Interpreter = None  # Will try TensorFlow fallback if available

app = Flask(__name__)

# Try to load a TFLite model if present; otherwise fall back to Keras model
tflite_interpreter = None
tflite_input_details = None
tflite_output_details = None
keras_model = None

def try_load_tflite_model():
    global tflite_interpreter, tflite_input_details, tflite_output_details
    tflite_path = os.path.join('model', 'mnist_model.tflite')
    if not os.path.exists(tflite_path):
        return False

    try:
        if Interpreter is not None:
            tflite_interpreter = Interpreter(model_path=tflite_path)
        else:
            # Fallback: use TensorFlow's built-in TFLite Interpreter if available
            try:
                import tensorflow as tf  # type: ignore
                tflite_interpreter = tf.lite.Interpreter(model_path=tflite_path)
            except Exception as inner_e:
                print("tflite_runtime not installed and TensorFlow fallback failed:", inner_e)
                return False
        tflite_interpreter.allocate_tensors()
        tflite_input_details = tflite_interpreter.get_input_details()
        tflite_output_details = tflite_interpreter.get_output_details()
        print(f"TFLite model loaded: {tflite_path}")
        print(f"TFLite input dtype: {tflite_input_details[0]['dtype']}")
        return True
    except Exception as e:
        print(f"Error loading TFLite model at {tflite_path}: {e}")
        return False



# Initialize models
loaded_tflite = try_load_tflite_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get the image data from the request
        data = request.get_json()
        image_data = data['image'].split(',')[1]
        
        # Decode base64 image
        image = Image.open(io.BytesIO(base64.b64decode(image_data)))
        
        # Convert to numpy array (grayscale)
        image_array = np.array(image.convert('L'))
        
        # OpenCV preprocessing
        _, binary = cv2.threshold(image_array, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # Ensure digit is white (invert if needed)
        if np.sum(binary[binary == 255]) < np.sum(binary[binary == 0]):
            binary = cv2.bitwise_not(binary)
        
        # Remove background again
        _, final = cv2.threshold(binary, 240, 255, cv2.THRESH_BINARY)
        
        # Resize to MNIST format
        final = cv2.resize(final, (28, 28))

        # Normalize and reshape for model input (float baseline)
        input_float = final.reshape(1, 28, 28, 1).astype(np.float32) / 255.0

        # Prefer TFLite if available
        if tflite_interpreter is not None and tflite_input_details is not None:
            input_detail = tflite_input_details[0]
            input_index = input_detail['index']
            input_dtype = input_detail['dtype']

            # Our single exported TFLite is dynamic-range quantized: float32 input/output
            tflite_interpreter.set_tensor(input_index, input_float.astype(input_dtype))

            tflite_interpreter.invoke()
            output_detail = tflite_output_details[0]
            output_data = tflite_interpreter.get_tensor(output_detail['index'])

            # Output is float32 as well
            prediction = output_data.astype(np.float32)

            predicted_digit = int(np.argmax(prediction[0]))
            confidence = float(prediction[0][predicted_digit])
        elif keras_model is not None:
            prediction = keras_model.predict(input_float)
            predicted_digit = int(np.argmax(prediction[0]))
            confidence = float(prediction[0][predicted_digit])
        else:
            raise RuntimeError('No model available for prediction (TFLite and Keras both unavailable).')
        
        return jsonify({
            'success': True,
            'digit': int(predicted_digit),
            'confidence': confidence,
            'message': 'Prediction successful'
        })
        
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e),
            'message': 'Error processing prediction'
        })

if __name__ == '__main__':
    app.run()
