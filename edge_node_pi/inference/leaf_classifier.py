import cv2
import onnxruntime as ort
import numpy as np

class LeafClassifier:
    def __init__(self, model_path):
        self.session = ort.InferenceSession(
            model_path,
            providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name

    def preprocess(self, image):
        img = cv2.resize(image, (224, 224))
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img

    def classify(self, leaf_image):
        input_tensor = self.preprocess(leaf_image)
        output = self.session.run(None, {self.input_name: input_tensor})
        prob = output[0][0]

        if prob > 0.5:
            return "infected"
        return "healthy"
