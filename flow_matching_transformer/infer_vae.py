import torch
import os
from PIL import Image
from torchvision.transforms import Compose, ToTensor, Normalize, Resize
from model_x0_x1 import SiT_models
from rectified_flow import RectifiedFlow
from diffusers import AutoencoderKL
import numpy as np
import time

def infer(
    checkpoint_path: str,
    input_folder: str,
    output_folder: str,
    vae_model_path: str = "./stabilityai/sd-vae-ft-mse",
    steps: int = 50,
    device: str = "cuda"
):
    # Initialize VAE
    vae = AutoencoderKL.from_pretrained(vae_model_path).to(device)
    vae.eval()
    
    # Initialize model
    model = SiT_models['SiT-B/2'](
        input_size=32,
        in_channels=4,
        num_classes=0
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    
    # Initialize rectified flow
    rf = RectifiedFlow()
    
    # Image transforms
    transform = Compose([
        Resize((64, 64)),
        ToTensor(),
        Normalize([0.5], [0.5])
    ])
    
    os.makedirs(output_folder, exist_ok=True)
    
    for img_name in os.listdir(input_folder):
        # t0 = time.time()
        img_path = os.path.join(input_folder, img_name)
        img = Image.open(img_path).convert('RGB')
        img = transform(img).unsqueeze(0).to(device)
        
        # Encode to latent space
        with torch.no_grad():
            x0 = vae.encode(img).latent_dist.sample() * 0.18215
            x1 = torch.randn_like(x0)
        
        # Flow matching in latent space
        dt = 1.0 / steps
        x_t = x0.clone()
        
        for i in range(steps):
            t = torch.tensor([i * dt], device=device)
            with torch.no_grad():
                v_pred = model(x=x_t, t=t)
            x_t = rf.euler(x_t, v_pred, dt)
        
        # Decode from latent space
        with torch.no_grad():
            x_t = x_t / 0.18215
            decoded = vae.decode(x_t).sample
            decoded = (decoded.clamp(-1, 1) + 1) / 2  # Scale to [0, 1]
            decoded = decoded.squeeze(0).permute(1, 2, 0).cpu().numpy()
            decoded = (decoded * 255).astype(np.uint8)
        # t1 = time.time()
        # Save result
        output_path = os.path.join(output_folder, f"generated_{img_name}")
        Image.fromarray(decoded).save(output_path)
        print(f"Saved generated image to {output_path}")
        # print(t1-t0)

if __name__ == "__main__": 
    # infer(
    #     checkpoint_path="./checkpoints/vae_box_72_B/vae_latent_model_60.pth",
    #     input_folder="/code/rectified-flow/datasets/inpainting/valid_box_72",
    #     output_folder="./results/vae_box_B_72_epoch60",
    #     steps=10,
    #     device="cuda:3"
    # )
    # infer(
    #     checkpoint_path="./checkpoints/vae_thin_B/vae_latent_model_60.pth",
    #     input_folder="/code/rectified-flow/datasets/inpainting/valid_inpainting",
    #     output_folder="./results/vae_thin_B_epoch60",
    #     steps=10,
    #     device="cuda:1"
    # )
    # infer(
    #     checkpoint_path="./checkpoints/vae_translation_B/vae_latent_model_100.pth",
    #     input_folder="/code/rectified-flow/datasets/translation/LQ/test",
    #     output_folder="./results/vae_translation_B_epoch100",
    #     steps=10,
    #     device="cuda:2"
    # )
    infer(
        checkpoint_path="./checkpoints/vae_edge2handbags_64_B/vae_latent_model_100.pth",
        input_folder="/code/rectified-flow/datasets/translation/edge2handbags_64/test/LQ",
        output_folder="./results/vae_edge2handbags_64_B_epoch100",
        steps=10,
        device="cuda:2"
    )



