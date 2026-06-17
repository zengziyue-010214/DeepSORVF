import numpy as np
from ultralytics import YOLO as UltralyticsYOLO

class YOLO(object):
    _defaults = {
        "model_path":   r"E:\DeepSORVF-main\\runs\detect\\vessel_train_s\\weights\best.pt",
        "classes_path": r"E:\DeepSORVF-main\detection_yolox\\model_data\\cls_classes.txt",
        "confidence":   0.25,
        "iou":          0.5,
        "cuda":         True,
    }

    @classmethod
    def get_defaults(cls, n):
        if n in cls._defaults:
            return cls._defaults[n]
        else:
            return "Unrecognized attribute name '" + n + "'"

    def __init__(self, **kwargs):
        self.__dict__.update(self._defaults)
        for name, value in kwargs.items():
            setattr(self, name, value)

        self.class_names = self._read_classes()
        self.num_classes = len(self.class_names)
        self.generate()

    def _read_classes(self):
        try:
            with open(self.classes_path, "r", encoding="utf-8") as f:
                names = [line.strip() for line in f if line.strip()]
            if names:
                return names
        except Exception:
            pass
        return ["vessel"]

    def generate(self):
        self.net = UltralyticsYOLO(self.model_path)
        if hasattr(self.net, "names") and self.net.names:
            self.class_names = list(self.net.names.values())
            self.num_classes = len(self.class_names)
        print("{} loaded, classes: {}.".format(self.model_path, self.class_names))

    def detect_image(self, image):
        results = self.net(image, conf=self.confidence, iou=self.iou, verbose=False)

        out = []
        if results and len(results) > 0:
            boxes = results[0].boxes
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)

                w, h = image.size
                for i in range(len(xyxy)):
                    x1 = int(max(0, np.floor(xyxy[i][0])))
                    y1 = int(max(0, np.floor(xyxy[i][1])))
                    x2 = int(min(w, np.floor(xyxy[i][2])))
                    y2 = int(min(h, np.floor(xyxy[i][3])))
                    score = float(confs[i])
                    cls_id = cls_ids[i]
                    name = self.class_names[cls_id] if cls_id < len(self.class_names) else "unknown"
                    out.append((x1, y1, x2, y2, name, score))

        return out