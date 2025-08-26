import os
from ultralytics import YOLO

def train_and_evaluate_model(data_yaml_path):
    os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # safer for debugging async CUDA errors

    print("Training the model...")
    model = YOLO("yolov9c.pt")  # Change to yolov8m.pt or yolov10x.pt if needed

    results = model.train(
        data=data_yaml_path,
        epochs=100,
        imgsz=640,
        batch=16,
        workers=0,               # critical for stability on Windows
        device=0,                # GPU
        amp=True,                # Automatic Mixed Precision (faster, lighter)
        name="custom_training"
    )

    print("✅ Training complete.")
    return model

def evaluate_and_get_results(model, data_yaml_path):
    import glob

    def has_supported_files(path):
        image_exts = {"jpeg", "webp", "tif", "dng", "pfm", "jpg", "bmp", "tiff", "png", "mpo", "heic"}
        video_exts = {"asf", "mkv", "ts", "m4v", "wmv", "webm", "mp4", "mov", "gif", "avi", "mpeg", "mpg"}
        exts = image_exts.union(video_exts)
        return any(glob.glob(os.path.join(path, f"*.{ext}")) for ext in exts)

    test_path = "test"
    valid_path = "valid"

    if os.path.isdir(test_path) and has_supported_files(test_path):
        source = test_path
        print(f"✅ Found test images in: {source}")
    elif os.path.isdir(valid_path) and has_supported_files(valid_path):
        source = valid_path
        print(f"⚠️ No test set found. Using validation images instead: {source}")
    else:
        raise FileNotFoundError("❌ No test or validation images found for prediction.")

    print("🔍 Running model predictions...")
    results = model.predict(
        source=source,
        save=True,
        save_txt=False,
        save_conf=True,
        stream=False,
        imgsz=640
    )

    print("✅ Prediction complete. Results saved.")
    return results

def main():
    # path to your data.yaml (update this if needed)
    data_yaml_path = "data.yaml"

    trained_model = train_and_evaluate_model(data_yaml_path)
    metrics = evaluate_and_get_results(trained_model, data_yaml_path)

if __name__ == "__main__":
    main()
