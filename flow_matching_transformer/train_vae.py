import torch
import os
import yaml
from torchvision.transforms import ToTensor, Compose, Normalize, Resize
from torch.utils.data import DataLoader, Dataset
from model_x0_x1 import SiT_models
from torch.optim import AdamW
from torch.optim.lr_scheduler import StepLR
from rectified_flow import RectifiedFlow
from PIL import Image
from diffusers import AutoencoderKL

class VAEDataset(Dataset):
    def __init__(self, x0_folder, x1_folder, vae, resize_size=(256, 256)):
        self.x0_folder = x0_folder
        self.x1_folder = x1_folder
        self.vae = vae
        self.resize = Resize(resize_size)
        self.transform = Compose([
            ToTensor(),
            Normalize([0.5], [0.5])  # For VAE input normalization
        ])
        self.x0_files = sorted(os.listdir(x0_folder))
        self.x1_files = sorted(os.listdir(x1_folder))
        assert len(self.x0_files) == len(self.x1_files)

    def __len__(self):
        return len(self.x0_files)

    def __getitem__(self, idx):
        x0_path = os.path.join(self.x0_folder, self.x0_files[idx])
        x1_path = os.path.join(self.x1_folder, self.x1_files[idx])
        
        x0 = Image.open(x0_path).convert('RGB')
        x1 = Image.open(x1_path).convert('RGB')
        
        x0 = self.resize(x0)
        x1 = self.resize(x1)
        
        x0 = self.transform(x0)
        x1 = self.transform(x1)
        
        return x0, x1

def train(config: str):
    config = yaml.load(open(config, 'rb'), Loader=yaml.FullLoader)
    device = config.get('device', 'cuda')
    
    # Load pretrained VAE
    vae = AutoencoderKL.from_pretrained("./stabilityai/sd-vae-ft-mse").to(device)
    vae.eval()
    for param in vae.parameters():
        param.requires_grad = False
    
    # Initialize dataset and dataloader
    dataset = VAEDataset(
        config['x0_folder'], 
        config['x1_folder'],
        vae,
        resize_size=(256, 256)
    )
    dataloader = DataLoader(dataset, batch_size=config['batch_size'], shuffle=True)
    
    # Initialize model (adjust for VAE latent dim)
    model = SiT_models['SiT-B/2'](
        input_size=32,  # VAE latent channels
        in_channels=4,  # VAE latent channels
        num_classes=0
    ).to(device)
    
    optimizer = AdamW(model.parameters(), lr=float(config.get('lr', 1e-4)))
    scheduler = StepLR(optimizer, step_size=config.get('lr_adjust_epoch', 50), gamma=0.1)
    rf = RectifiedFlow()
    
    os.makedirs(config['save_path'], exist_ok=True)
    
    for epoch in range(config['epochs']):
        for batch, (x0, x1) in enumerate(dataloader):
            x0, x1 = x0.to(device), x1.to(device)
            
            # Encode to latent space
            with torch.no_grad():
                x0 = vae.encode(x0).latent_dist.sample() * 0.18215
                # print(x0.shape)
                x1 = vae.encode(x1).latent_dist.sample() * 0.18215
            
            t = torch.rand(x1.size(0), device=device)
            x_t, _ = rf.create_flow(x1, t, x0)
            
            optimizer.zero_grad()
            v_pred = model(x=x_t, t=t)
            loss = rf.mse_loss(v_pred, x1, x0)
            loss.backward()
            optimizer.step()
            
            if batch % config['batch_print_interval'] == 0:
                print(f'Epoch {epoch}, Batch {batch}, Loss: {loss.item():.4f}')
        
        scheduler.step()
        
        if epoch % config['checkpoint_save_interval'] == 0:
            torch.save({
                'model': model.state_dict(),
                'optimizer': optimizer.state_dict(),
                'epoch': epoch
            }, os.path.join(config['save_path'], f'vae_latent_model_{epoch}.pth'))

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()
    train(config=args.config)


# python train_vae.py --config ./config/train_vae.yaml
# python train_vae.py --config ./config/train_translation.yaml