"""
项目9：多模态应用
图像描述和视觉问答
"""
import torch
from transformers import CLIPProcessor, CLIPModel, AutoProcessor, BlipForConditionalGeneration
from PIL import Image
import requests


def image_captioning(image_path):
    """生成图像描述"""
    
    processor = AutoProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
    
    raw_image = Image.open(image_path).convert('RGB')
    
    inputs = processor(raw_image, return_tensors="pt")
    out = model.generate(**inputs, max_new_tokens=50)
    
    caption = processor.decode(out[0], skip_special_tokens=True)
    
    return caption


def visual_question_answering(image_path, question):
    """视觉问答"""
    
    processor = AutoProcessor.from_pretrained("Salesforce/blip-vqa-base")
    model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-vqa-base")
    
    image = Image.open(image_path).convert('RGB')
    
    inputs = processor(image, question, return_tensors="pt")
    out = model.generate(**inputs)
    
    answer = processor.decode(out[0], skip_special_tokens=True)
    
    return answer


def image_text_matching(image_path, text_list):
    """图文匹配"""
    
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    
    image = Image.open(image_path).convert('RGB')
    
    inputs = processor(text=text_list, images=image, return_tensors="pt", padding=True)
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    logits_per_image = outputs.logits_per_image
    
    return logits_per_image
