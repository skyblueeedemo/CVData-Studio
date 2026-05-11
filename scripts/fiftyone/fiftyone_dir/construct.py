import os
import fiftyone as fo
import fiftyone.utils.data as foud
import fiftyone.core.labels as fol
from fiftyone.types.dataset_types import ImageDetectionDataset
from .extends.ann_utils import ViaFile
import numpy as np
import cv2

class FitowBaseImporter(foud.GenericSampleDatasetImporter):
    def __init__(self, *args, **kwargs):
        pass
    
    def _parse_one(self):
        raise NotImplementedError("需要写一个解析生成器(核心代码)")

    def __iter__(self):
        self._rel_iter = self._parse_one()
        return self
    
    def __next__(self):
        # img_path, img_name主要用来去重，之所以还加一个filename，因为其可能是编码的，与basename并不一定一样
        img_path, img_name, img_info_dict = next(self._rel_iter)
        return fo.Sample(filepath=img_path, filename=img_name, **img_info_dict)

    def has_dataset_info(self):
        return False

    def get_dataset_info(self):
        return None

    def has_sample_field_schema(self):
        return True

    def get_sample_field_schema(self):
        field_schema = {
            "filename": "fiftyone.core.fields.StringField",
        }
        raise NotImplementedError("自己填新增字段")
        return field_schema

class FitowBaseLabelImporter(foud.LabeledImageDatasetImporter):
    def __init__(self, data_path, labels_path, label_types="", dataset_dir=None, shuffle=False, seed=None, max_samples=None):
        super().__init__(dataset_dir, shuffle, seed, max_samples)
        self.data_path = data_path
        self.labels_path = labels_path

    def _parse_one_image(self):
        raise NotImplementedError("需要写一个解析生成器(核心代码)")

    @property
    def label_cls(self):
        label_field_schema = {
            # "filepath": "fiftyone.core.fields.StringField",
            "detections": "fiftyone.core.labels.Detections",
        }
        raise NotImplementedError("需要指明字段类型")
        return label_field_schema

    def __len__(self):
        return NotImplementedError("需要解析长度")

    def __iter__(self):
        self._rel_iter = self._parse_one_image()
        return self
    
    def __next__(self):
        img_path, img_label_info_dict = next(self._rel_iter)
        if len(img_label_info_dict) == 1 and "detections" in img_label_info_dict:
            img_label_info_dict = img_label_info_dict["detections"]
        return img_path, None, img_label_info_dict

    @property
    def has_dataset_info(self):
        return False

    def get_dataset_info(self):
        return None

    @property
    def has_image_metadata(self):
        return False

class ViaLabelImporter(FitowBaseLabelImporter):
    def __init__(self, data_path, labels_path, label_types="", dataset_dir=None, shuffle=False, seed=None, max_samples=None):
        super().__init__(data_path, labels_path, label_types, dataset_dir, shuffle, seed, max_samples)

        real_labels_path = None
        if os.path.exists(labels_path):
            real_labels_path = labels_path
        elif os.path.exists(os.path.join(data_path, labels_path)):
            real_labels_path = os.path.join(data_path, labels_path)
        else:
            raise FileExistsError("标签文件路径不存在!")

        self.via_file = ViaFile.from_file(real_labels_path)

    def _parse_one_image(self):
        for each_img_info in self.via_file.via_imgs.values():
            if "width" not in each_img_info:
                image = cv2.imdecode(np.fromfile(os.path.join(self.data_path, each_img_info['filename']), dtype=np.uint8),-1)
                img_h,img_w= image.shape
            else:
                img_w, img_h = each_img_info["width"], each_img_info["height"]
            regions = each_img_info["regions"]
            detections = []
            for region in regions:
                label = region["region_attributes"][self.via_file.super_category]
                region = region["shape_attributes"]
                region.pop("name", None)
                x, y, w, h = region.pop("x"), region.pop("y"), region.pop("width"), region.pop("height")
                bounding_box = [x / img_w, y / img_h, w / img_w, h / img_h]
                detections.append(fol.Detection(
                    label=label,
                    bounding_box=bounding_box,
                    confidence=region.pop("score", None),
                    **region
                ))
            detections = fol.Detections(detections=detections)
            yield os.path.join(self.data_path, each_img_info["filename"]), {"detections": detections}

    def __len__(self):
        return len(self.via_file.via_imgs)

    @property
    def label_cls(self):
        label_field_schema = {
            "detections": "fiftyone.core.labels.Detections",
        }
        return label_field_schema
        
class ViaLabelTypes(ImageDetectionDataset):
    def get_dataset_importer_cls(self):
        return ViaLabelImporter

    def get_dataset_exporter_cls(self):
        return None
    
class OldViaLabelImporter(FitowBaseLabelImporter):
    def __init__(self, data_path, labels_path, label_types="", dataset_dir=None, shuffle=False, seed=None, max_samples=None):
        super().__init__(data_path, labels_path, label_types, dataset_dir, shuffle, seed, max_samples)

        real_labels_path = None
        if os.path.exists(labels_path):
            real_labels_path = labels_path
        elif os.path.exists(os.path.join(data_path, labels_path)):
            real_labels_path = os.path.join(data_path, labels_path)
        else:
            raise FileExistsError("标签文件路径不存在!")

        self.via_file = ViaFile.from_file(real_labels_path)

    def _parse_one_image(self):
        for each_img_info in self.via_file.via_imgs.values():

            image = cv2.imdecode(np.fromfile(os.path.join(self.data_path, each_img_info['filename']), dtype=np.uint8),-1)
            img_h,img_w, _ = image.shape

            regions = each_img_info["regions"]
            detections = []
            for region in regions:
                label = region["region_attributes"][self.via_file.super_category]
                region = region["shape_attributes"]
                region.pop("name", None)
                x, y, w, h = region.pop("x"), region.pop("y"), region.pop("width"), region.pop("height")
                bounding_box = [x / img_w, y / img_h, w / img_w, h / img_h]
                detections.append(fol.Detection(
                    label=label,
                    bounding_box=bounding_box,
                    confidence=region.pop("score", None),
                    **region
                ))
            detections = fol.Detections(detections=detections)
            yield os.path.join(self.data_path, each_img_info["filename"]), {"detections": detections}

    def __len__(self):
        return len(self.via_file.via_imgs)

    @property
    def label_cls(self):
        label_field_schema = {
            "detections": "fiftyone.core.labels.Detections",
        }
        return label_field_schema

class OldViaLabelTypes(ImageDetectionDataset):
    def get_dataset_importer_cls(self):
        return OldViaLabelImporter

    def get_dataset_exporter_cls(self):
        return None


class TxtLabelImporter(FitowBaseLabelImporter):
    """读取 YOLO 格式 .txt 标注文件，直接入库 FiftyOne。

    目录结构：图片与同名的 .txt 文件在同一目录下。
    .txt 每行格式：class_id cx cy w h（归一化 0~1）。
    类别映射来源（优先级）：data.yaml 中的 names → classes.txt（每行一个类名）→ 数字 ID。
    """

    def __init__(self, data_path, labels_path, label_types="", dataset_dir=None,
                 shuffle=False, seed=None, max_samples=None, classes_file=None):
        super().__init__(data_path, labels_path, label_types, dataset_dir, shuffle, seed, max_samples)

        if not os.path.isdir(data_path):
            raise FileExistsError(f"数据路径不存在: {data_path}")

        self.data_path = data_path
        self._class_names = self._load_class_names(classes_file)

        # 收集所有 (图片路径, .txt路径) 对
        self._samples: list[tuple[str, str]] = []
        for fname in sorted(os.listdir(data_path)):
            if fname.endswith((".jpg", ".png", ".bmp", ".jpeg")):
                txt_path = os.path.join(data_path, os.path.splitext(fname)[0] + ".txt")
                if os.path.exists(txt_path):
                    self._samples.append((os.path.join(data_path, fname), txt_path))

        if len(self._samples) == 0:
            print(f"[TxtLabelImporter] 警告：在 {data_path} 中未找到图片+对应 .txt 文件")

    def _load_class_names(self, classes_file: str | None) -> dict[int, str]:
        """从 data.yaml 或 classes.txt 加载类别名称映射，失败则返回空 dict。"""
        import yaml as _yaml
        data_dir = self.data_path

        # 1) 优先读取显式传入的 classes_file
        if classes_file and os.path.exists(classes_file):
            return self._parse_classes_file(classes_file)

        # 2) 搜索 data.yaml
        for candidate in ["data.yaml", "dataset.yaml"]:
            yaml_path = os.path.join(data_dir, candidate)
            if os.path.exists(yaml_path):
                try:
                    with open(yaml_path, "r", encoding="utf-8") as fp:
                        yaml_data = _yaml.safe_load(fp)
                    names = yaml_data.get("names")
                    if isinstance(names, dict):
                        return {int(k): str(v) for k, v in names.items()}
                    if isinstance(names, list):
                        return {i: str(v) for i, v in enumerate(names)}
                except Exception:
                    pass

        # 3) 搜索 classes.txt
        for candidate in ["classes.txt", "class.txt", "labels.txt"]:
            cls_path = os.path.join(data_dir, candidate)
            if os.path.exists(cls_path):
                return self._parse_classes_file(cls_path)

        return {}

    @staticmethod
    def _parse_classes_file(filepath: str) -> dict[int, str]:
        """解析 classes.txt：每行一个类名，行号 = class_id (从 0 开始)。"""
        mapping: dict[int, str] = {}
        with open(filepath, "r", encoding="utf-8") as fp:
            for idx, line in enumerate(fp):
                name = line.strip()
                if name:
                    mapping[idx] = name
        return mapping

    def _parse_one_image(self):
        for img_path, txt_path in self._samples:
            img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), -1)
            if img is None:
                continue
            img_h, img_w = img.shape[:2]

            detections: list[fol.Detection] = []
            with open(txt_path, "r", encoding="utf-8") as fp:
                for line in fp:
                    line = line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    try:
                        class_id = int(parts[0])
                        cx = float(parts[1])
                        cy = float(parts[2])
                        w = float(parts[3])
                        h = float(parts[4])
                    except ValueError:
                        continue

                    # YOLO 归一化 cxcywh → FiftyOne 归一化 xywh
                    x = cx - w / 2.0
                    y = cy - h / 2.0

                    label = self._class_names.get(class_id, str(class_id))
                    detections.append(fol.Detection(
                        label=label,
                        bounding_box=[max(0.0, x), max(0.0, y), min(1.0, w), min(1.0, h)],
                    ))

            detections = fol.Detections(detections=detections)
            yield img_path, {"detections": detections}

    def __len__(self):
        return len(self._samples)

    @property
    def label_cls(self):
        return {"detections": "fiftyone.core.labels.Detections"}


class TxtLabelTypes(ImageDetectionDataset):
    """将 TxtLabelImporter 注册为 FiftyOne 可识别的数据集类型。"""

    def get_dataset_importer_cls(self):
        return TxtLabelImporter

    def get_dataset_exporter_cls(self):
        return None
