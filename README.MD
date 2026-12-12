# Mask Detector

Двухэтапный детектор: YuNet находит лицо, маленькая CNN классифицирует ROI
«в маске» или «без маски». Работает в реальном времени с веб-камеры.

## Структура
```
.
├── cpp
│   ├── CMakeLists.txt
│   └── main.cpp
├── demo
│   └── roi.avi
├── models
│   ├── best.pt
│   ├── face_detection_yunet_2023mar.onnx
│   ├── meta.json
│   ├── model.onnx
│   ├── model.onnx.data
│   └── training_curves.png
├── python
│   ├── collect_dataset.py
│   ├── split_dataset.py
│   └── train.py
└── README.MD
```

## Зависимости (Arch)

```
sudo pacman -S base-devel cmake opencv python python-pip
pip install --user torch torchvision onnx onnxruntime numpy matplotlib opencv-python
# если экспорт ругается на onnxscript:
sudo pacman -S python-onnxscript
```

# 1. Датасет: по 300 кадров на класс (SPACE — сохранить, ESC — выход)
```
python python/collect_dataset.py --class mask    --count 300
python python/collect_dataset.py --class no_mask --count 300
```

# 2. Разделить 80/20
```
python python/split_dataset.py
```

# 3. Обучение
```
python python/train.py
```

# 4. Запустить (из корня проекта!)
```
./build/detector models/model.onnx models/meta.json
```
# R — запись ROI в demo/roi.avi + индикатор REC, ESC — выход
