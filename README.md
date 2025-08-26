# 🚀 YOLO Training and Evaluation Pipeline  

This repository provides a **simple, automated pipeline** for training and evaluating object detection models using the **[Ultralytics YOLO framework](https://github.com/ultralytics/ultralytics)**.  

---

## ✨ Features  
- **Model Training**  
  - Trains a YOLO model (default: `yolov9c.pt`) on a custom dataset.  
  - Easy switching to other models (e.g., `yolov8m.pt`, `yolov10x.pt`).  
  - GPU acceleration with **Automatic Mixed Precision (AMP)**.  
  - Configurable parameters: epochs, batch size, image size.  

- **Model Evaluation**  
  - Automatically detects a `test/` set.  
  - Falls back to `valid/` images if `test/` is missing.  
  - Supports both **images** and **videos**.  
  - Saves predictions with confidence scores.  

- **Robustness**  
  - CUDA debugging enabled for easier troubleshooting.  
  - Stable on Windows with `workers=0`.  

---

## 📂 Project Structure  
```
.
├── Image.py        # Main script: trains and evaluates YOLO model
├── data.yaml       # Dataset configuration (update for your dataset)
├── train/          # Training images
├── valid/          # Validation images
└── test/           # Testing images (optional)
```

---

## ⚙️ Installation & Setup  

1. **Clone the repository**  
   ```bash
   git clone https://github.com/your-username/your-repo-name.git
   cd your-repo-name
   ```

2. **Install dependencies**  
   ```bash
   pip install ultralytics
   ```

3. **Prepare Dataset**  
   - Update `data.yaml` with paths to your training and validation images.  
   - Place your dataset into `train/`, `valid/`, and optionally `test/` directories.  

---

## ▶️ Usage  

Run the script to train and evaluate:  
```bash
python Image.py
```

- Training logs and metrics will be displayed in the terminal.  
- Trained models and results will be saved in:  
  ```
  runs/detect/custom_training/
  ```

---

## 🔧 Customization  

- Change YOLO version inside `Image.py`:  
  ```python
  model = YOLO("yolov9c.pt")
  ```
  Replace with `yolov8m.pt`, `yolov10x.pt`, etc.  

- Adjust training parameters (epochs, batch size, image size) inside the function `train_and_evaluate_model()`.  

---

## ✅ Example Output  
- **Training results**: Accuracy, loss, precision-recall curves.  
- **Evaluation results**: Predictions saved as images and videos with bounding boxes + confidence scores.  

---

## 📌 Requirements  
- Python 3.8+  
- PyTorch (installed automatically with `ultralytics`)  
- CUDA-enabled GPU (recommended)  

---

## 📝 License  
This project is licensed under the MIT License.  
