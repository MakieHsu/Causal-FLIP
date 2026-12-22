from transformers import CLIPModel, CLIPProcessor
import torch

if __name__ == "__main__":
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    inputs = proc(images=[torch.rand(3, 224, 224)], return_tensors="pt")
    feat = model.get_image_features(**inputs)
    print(type(feat))
    if not isinstance(feat, torch.Tensor):
        feat = model.visual_projection(feat.pooler_output) if hasattr(model, "visual_projection") else feat.pooler_output
    print(feat.shape)
