"""
项目6：Stable Diffusion图像生成
"""
import torch
from diffusers import StableDiffusionPipeline
import argparse


def generate_image(prompt, output_path="output.png", num_inference_steps=50):
    """生成图像"""
    
    model_id = "runwayml/stable-diffusion-v1-5"
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16)
    pipe = pipe.to("cuda")
    
    image = pipe(
        prompt,
        height=512,
        width=512,
        num_inference_steps=num_inference_steps,
        guidance_scale=7.5
    ).images[0]
    
    image.save(output_path)
    print(f"图像已保存到 {output_path}")
    
    return image


def main():
    parser = argparse.ArgumentParser(description='Stable Diffusion图像生成')
    parser.add_argument('--prompt', type=str, required=True, help='生成提示词')
    parser.add_argument('--output', type=str, default='output.png', help='输出路径')
    parser.add_argument('--steps', type=int, default=50, help='推理步数')
    
    args = parser.parse_args()
    
    generate_image(args.prompt, args.output, args.steps)


if __name__ == '__main__':
    main()
