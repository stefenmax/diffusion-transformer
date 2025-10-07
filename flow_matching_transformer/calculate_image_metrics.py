import torch
import cv2
import numpy as np
import os
import re
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
import lpips
from PIL import Image
import argparse
from tqdm import tqdm

def load_image(path):
    """Load image and convert to RGB format"""
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img

def preprocess_for_lpips(img):
    """Preprocess image for LPIPS calculation"""
    # Convert to tensor and normalize to [-1, 1]
    img = img.astype(np.float32) / 255.0
    img = torch.tensor(img).permute(2, 0, 1).unsqueeze(0)  # HWC to NCHW
    img = img * 2.0 - 1.0  # [0, 1] to [-1, 1]
    return img

def calculate_psnr(img1, img2):
    """Calculate PSNR between two images"""
    return psnr(img1, img2, data_range=255)

def calculate_ssim(img1, img2):
    """Calculate SSIM between two images"""
    # Convert to grayscale for SSIM calculation
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    return ssim(gray1, gray2, data_range=255)

def calculate_lpips(img1, img2, lpips_model, device):
    """Calculate LPIPS between two images"""
    img1_tensor = preprocess_for_lpips(img1).to(device)
    img2_tensor = preprocess_for_lpips(img2).to(device)
    
    with torch.no_grad():
        lpips_score = lpips_model(img1_tensor, img2_tensor)
    
    return lpips_score.item()

def extract_number_from_filename(filename, pattern):
    """Extract number from filename using regex pattern"""
    match = re.search(pattern, filename)
    if match:
        return int(match.group(1))
    return None

def match_images(generated_folder, gt_folder):
    """Match generated images with ground truth images"""
    generated_files = os.listdir(generated_folder)
    gt_files = os.listdir(gt_folder)
    
    # Create dictionaries mapping numbers to filenames
    generated_dict = {}
    gt_dict = {}
    
    # Pattern for generated images: generated_img_{number}.png or generated_img_{number}_masked_0.png
    generated_pattern = r'generated_img_(\d+)(?:_masked_0)?\.png'
    # Pattern for ground truth images: img_{number}.png
    gt_pattern = r'img_(\d+)\.png'
    
    for filename in generated_files:
        if filename.endswith('.png'):
            number = extract_number_from_filename(filename, generated_pattern)
            if number is not None:
                generated_dict[number] = filename
    
    for filename in gt_files:
        if filename.endswith('.png'):
            number = extract_number_from_filename(filename, gt_pattern)
            if number is not None:
                gt_dict[number] = filename
    
    # Find common numbers
    common_numbers = set(generated_dict.keys()) & set(gt_dict.keys())
    
    matched_pairs = []
    for number in common_numbers:
        gen_path = os.path.join(generated_folder, generated_dict[number])
        gt_path = os.path.join(gt_folder, gt_dict[number])
        matched_pairs.append((gen_path, gt_path, number))
    
    return matched_pairs

def calculate_metrics(generated_folder, gt_folder, device='cuda:0'):
    """Calculate PSNR, SSIM, and LPIPS metrics"""
    print(f"Generated folder: {generated_folder}")
    print(f"Ground truth folder: {gt_folder}")
    print(f"Using device: {device}")
    
    # Initialize LPIPS model
    print("Loading LPIPS model...")
    lpips_model = lpips.LPIPS(net='alex').to(device)  # Move model to specified device
    
    # Match images
    print("Matching images...")
    matched_pairs = match_images(generated_folder, gt_folder)
    
    if not matched_pairs:
        print("No matching images found! Please check the folder paths and file naming patterns.")
        return
    
    print(f"Found {len(matched_pairs)} matching image pairs")
    
    # Calculate metrics
    psnr_scores = []
    ssim_scores = []
    lpips_scores = []
    
    print("Calculating metrics...")
    for gen_path, gt_path, number in tqdm(matched_pairs):
        try:
            # Load images
            gen_img = load_image(gen_path)
            gt_img = load_image(gt_path)
            
            # Ensure images have the same dimensions
            if gen_img.shape != gt_img.shape:
                print(f"Warning: Image {number} has different dimensions. Resizing generated image.")
                gt_h, gt_w = gt_img.shape[:2]
                gen_img = cv2.resize(gen_img, (gt_w, gt_h))
            
            # Calculate metrics
            psnr_score = calculate_psnr(gt_img, gen_img)
            ssim_score = calculate_ssim(gt_img, gen_img)
            lpips_score = calculate_lpips(gt_img, gen_img, lpips_model, device)
            
            psnr_scores.append(psnr_score)
            ssim_scores.append(ssim_score)
            lpips_scores.append(lpips_score)
            
        except Exception as e:
            print(f"Error processing image {number}: {e}")
            continue
    
    if not psnr_scores:
        print("No metrics calculated successfully!")
        return
    
    # Calculate averages
    avg_psnr = np.mean(psnr_scores)
    avg_ssim = np.mean(ssim_scores)
    avg_lpips = np.mean(lpips_scores)
    
    std_psnr = np.std(psnr_scores)
    std_ssim = np.std(ssim_scores)
    std_lpips = np.std(lpips_scores)
    
    # Print results
    print("\n" + "="*50)
    print("IMAGE QUALITY METRICS RESULTS")
    print("="*50)
    print(f"Number of image pairs evaluated: {len(psnr_scores)}")
    print(f"\nPSNR: {avg_psnr:.4f} ± {std_psnr:.4f} dB")
    print(f"SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}")
    print(f"LPIPS: {avg_lpips:.4f} ± {std_lpips:.4f}")
    print("="*50)
    
    # Save results to file
    results_file = "metrics_results.txt"
    with open(results_file, 'w') as f:
        f.write("IMAGE QUALITY METRICS RESULTS\n")
        f.write("="*50 + "\n")
        f.write(f"Generated folder: {generated_folder}\n")
        f.write(f"Ground truth folder: {gt_folder}\n")
        f.write(f"Number of image pairs evaluated: {len(psnr_scores)}\n")
        f.write(f"\nPSNR: {avg_psnr:.4f} ± {std_psnr:.4f} dB\n")
        f.write(f"SSIM: {avg_ssim:.4f} ± {std_ssim:.4f}\n")
        f.write(f"LPIPS: {avg_lpips:.4f} ± {std_lpips:.4f}\n")
        f.write("="*50 + "\n")
        
        # Write individual scores
        f.write("\nIndividual Scores:\n")
        f.write("Image_Number\tPSNR\tSSIM\tLPIPS\n")
        for i, (_, _, number) in enumerate(matched_pairs[:len(psnr_scores)]):
            f.write(f"{number}\t{psnr_scores[i]:.4f}\t{ssim_scores[i]:.4f}\t{lpips_scores[i]:.4f}\n")
    
    print(f"\nDetailed results saved to: {results_file}")

def main():
    parser = argparse.ArgumentParser(description='Calculate PSNR, SSIM, and LPIPS metrics between generated and ground truth images')
    parser.add_argument('--generated', type=str, required=True, help='Path to generated images folder')
    parser.add_argument('--gt', type=str, required=True, help='Path to ground truth images folder')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use for LPIPS calculation (e.g. cuda:0, cuda:1, cpu)')
    
    args = parser.parse_args()
    
    # Check if folders exist
    if not os.path.exists(args.generated):
        print(f"Error: Generated images folder '{args.generated}' does not exist!")
        return
    
    if not os.path.exists(args.gt):
        print(f"Error: Ground truth images folder '{args.gt}' does not exist!")
        return
    
    # Validate device
    if args.device.startswith('cuda'):
        if not torch.cuda.is_available():
            print("CUDA not available, using CPU instead")
            args.device = 'cpu'
        else:
            # Check if specified GPU exists
            gpu_id = int(args.device.split(':')[-1])
            if gpu_id >= torch.cuda.device_count():
                print(f"Warning: GPU {gpu_id} not available, using GPU 0 instead")
                args.device = 'cuda:0'
    
    calculate_metrics(args.generated, args.gt, args.device)

if __name__ == "__main__":
    main()