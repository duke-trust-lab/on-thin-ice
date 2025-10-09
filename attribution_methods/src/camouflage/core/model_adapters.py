from abc import ABC, abstractmethod
import torch
import torchvision
from torchvision import transforms
from ultralytics import YOLO
from types import SimpleNamespace


class ModelAdapter(ABC):
    def __init__(self, model_path: str):
        self.model, self.model_path = None, model_path
        self._load_model()

    @abstractmethod
    def _load_model(self):
        pass

    @abstractmethod
    def get_model(self):
        pass

    @abstractmethod
    def get_class_names(self):
        pass

    @abstractmethod
    def predict(self, image_pil, **kwargs):
        pass


class UltralyticsAdapter(ModelAdapter):
    def __init__(self, model_path: str, device: str):
        self.device = device
        super().__init__(model_path)

    def _load_model(self):
        self.model = YOLO(self.model_path)
        self.model.to(self.device)
        print(f"INFO: Model loaded successfully on device '{self.device}'.")

    def predict(self, image_pil, **kwargs):
        """
        Runs prediction and passes any additional keyword arguments (like 'conf')
        to the underlying YOLO model's predict method.
        """
        return self.model.predict(image_pil, device=self.device, **kwargs)

    def get_model(self):
        return self.model

    def get_class_names(self):
        return self.model.names

    def get_target_layer_by_name(self, layer_name: str):
        try:
            target_layer = self.model
            for name in layer_name.split("."):
                target_layer = (
                    target_layer[int(name)]
                    if name.isdigit()
                    else getattr(target_layer, name)
                )
            return target_layer
        except Exception as e:
            raise ValueError(f"Could not find layer '{layer_name}'. Error: {e}")

    def print_model_structure(self):
        print("\n--- Ultralytics Model Structure ---")
        try:
            for i, module in enumerate(self.model.model.model):
                print(
                    f"Layer Path: 'model.model.{i}' -> Module: {module.__class__.__name__}"
                )
        except Exception:
            print("Could not print model structure.")
        print("-" * 60)


class FasterRCNNAdapter(ModelAdapter):
    def __init__(self, model_path: str, device: str, model_definition):
        self.device = device
        self.model_definition = model_definition
        super().__init__(model_path)

    def _load_model(self):
        print(f"INFO: Loading Faster R-CNN model from '{self.model_path}'...")
        self.model = self.model_definition
        checkpoint = torch.load(self.model_path, map_location=self.device)
        state_dict = checkpoint.get("model_state_dict", checkpoint)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()
        print(f"INFO: Model loaded successfully on device '{self.device}'.")

    def predict(self, image_pil, **kwargs):
        """
        Runs prediction and safely ignores any extra keyword arguments,
        since the torchvision model does not use them.
        """
        self.model.eval()
        preprocess = transforms.Compose([transforms.ToTensor()])
        input_tensor = preprocess(image_pil).unsqueeze(0).to(self.device)
        with torch.no_grad():
            predictions = self.model(input_tensor)

        if not predictions or len(predictions[0]["scores"]) == 0:
            return SimpleNamespace(boxes=None, masks=None, names=self.get_class_names())

        prediction = predictions[0]
        results = SimpleNamespace()
        boxes_obj = SimpleNamespace()
        boxes_obj.xyxy = prediction["boxes"]
        boxes_obj.conf = prediction["scores"]
        boxes_obj.cls = prediction["labels"]
        results.boxes = boxes_obj
        results.masks = None
        results.names = self.get_class_names()
        return results

    def get_model(self):
        return self.model

    def get_class_names(self):
        return {0: "background", 1: "seal"}

    def get_target_layer_by_name(self, layer_name: str):
        try:
            target_layer = self.model
            for name in layer_name.split("."):
                target_layer = getattr(target_layer, name)
            return target_layer
        except AttributeError:
            raise ValueError(f"Could not find a layer with the name '{layer_name}'.")

    def print_model_structure(self):
        print("\n--- Faster R-CNN Model Structure ---")
        for name, _ in self.model.named_modules():
            print(f"Layer Name: '{name}'")
        print("-" * 35)
