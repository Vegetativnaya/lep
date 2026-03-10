# Drone Powerline Defect Detection with YOLOv8 (Raspberry Pi 4)

Проект переведен на **YOLOv8 (Ultralytics)** для задачи детекции дефектов ЛЭП с дрона и последующего запуска на Raspberry Pi 4.

## Что решаем

- Поиск дефектов на кадрах с БПЛА: трещины, сколы изоляторов, коррозия, обрывы/повреждения арматуры.
- Обучение на рабочей станции (GPU), инференс на Raspberry Pi 4.
- Единый pipeline: train → val → export (TFLite) → run on Pi.

## Рекомендуемый стек

1. **Модель:** `yolov8n.pt` (старт) или `yolov8s.pt` (лучше точность, выше нагрузка).
2. **Фреймворк:** `ultralytics`.
3. **Формат для Pi:** TensorFlow Lite INT8 (`format=tflite`, `int8=True`).
4. **Runtime:** OpenCV + Ultralytics (или TFLite runtime при кастомном рантайме).

## Структура датасета (YOLO Detection)

```text
data/
  images/
    train/
    val/
    test/
  labels/
    train/
    val/
    test/
```

Где каждый `.txt` в `labels/*` содержит строки формата YOLO:

```text
<class_id> <x_center> <y_center> <width> <height>
```

Все координаты нормализованы в диапазон `[0..1]`.

## Пример data.yaml

Используйте `configs/powerline_data.example.yaml` как шаблон и создайте свой `configs/powerline_data.yaml`.

## Установка

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Обучение

```bash
python src/train.py --config configs/train_config.yaml
```

## Оценка модели

```bash
python src/train.py --config configs/train_config.yaml --val-only
```

## Экспорт в TFLite (INT8)

```bash
python src/export_tflite.py \
  --weights runs/powerline_defect/weights/best.pt \
  --imgsz 640
```

## Запуск на Raspberry Pi 4

```bash
python src/infer_pi.py \
  --model runs/powerline_defect/weights/best_saved_model/best_float32.tflite \
  --source 0 \
  --conf 0.35
```

## Практические рекомендации

- Для Pi 4 начинайте с `yolov8n` и `imgsz=512` или `640`.
- Следите за балансом классов и качеством разметки боксов.
- Обязательно включайте сложные условия: пересветы, туман, тонкие провода на фоне неба.
- Для production-сценария логируйте кадры с низкой уверенностью и дообучайте модель итеративно.
