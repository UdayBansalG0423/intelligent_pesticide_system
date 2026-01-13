
import time
from venv import logger
from fastapi import logger
import yaml

from camera.camera import Camera
from decision.decision_engine import decide
from actuator.sprinkle import execute
from utils.logg import setup_logger
from inference.leaf_detector import LeafDetector
from inference.leaf_classifier import LeafClassifier



def load_config():
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def main():
    logger = setup_logger()
    config = load_config()

    logger.info("Starting EDGE system")

    cam_cfg = config["camera"]
    camera = Camera(
        device_id=cam_cfg["device_id"],
        width=cam_cfg["width"],
        height=cam_cfg["height"]
    )
    detector = LeafDetector("models/yolo_leaf.onnx")
    classifier = LeafClassifier("models/leaf_classifier.onnx")


    interval = config["capture_interval_sec"]

    try:
        while True:
            logger.info("📸 Capturing image")
            image = camera.capture()

            logger.info("🧠 Making decision")
            decision = decide(image)

            logger.info("⚙️ Executing action")
            execute(decision)

            logger.info("🌿 Detecting leaves")
            detections = detector.detect(image)
            infected_leaves = []

            for bbox in detections:
                x1, y1, x2, y2 = bbox  # decoding simplified for now
                leaf = image[y1:y2, x1:x2]

            status = classifier.classify(leaf)
            logger.info(f"🍃 Leaf status: {status}")
            if status == "infected":
                infected_leaves.append(leaf)

            logger.info(f"⚠️ Infected leaves count: {len(infected_leaves)}")
            logger.info("✅ Leaf detection completed")

            logger.info(f"⏱ Waiting {interval} seconds\n")
            time.sleep(interval)

    except KeyboardInterrupt:
        logger.info("🛑 System stopped by user")

    finally:
        camera.release()
        logger.info("📷 Camera released")


if __name__ == "__main__":
    main()