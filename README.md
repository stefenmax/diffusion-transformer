# Flow Matching



## Train 
1. Prepare the Train distribution-to-distribution dataset in datasets folder.
2. Prepare the config.yml.
3. Prepare stabilityai/sd-vae-ft-mse.
```
    pip install -U huggingface_hub
    Linux export: HF_ENDPOINT=https://hf-mirror.com
    Winodws Powershell: $env:HF_ENDPOINT = "https://hf-mirror.com"
    huggingface-cli download --resume-download stabilityai/sd-vae-ft-mse --local-dir stabilityai/sd-vae-ft-mse
```
4. `python train_vae.py`.


## Inference
1. Prepare the Valid distribution-to-distribution dataset in datasets folder.
2. `python infer_vae.py`.
3. Commpute PSNR, SSIM, LPIPS: `python calculate_metrics.py --generated /path/to/your_result --gt /path/to/ground_truth --device cuda:0`.

You can easily set the network size in the train_vae.py and infra_vae.py files.

## FID
We provid a brief guidelines for commputing FID of two set of images:

1. Install FID library: `pip install pytorch-fid`.
2. Commpute FID: `python -m pytorch_fid GT_images_file_path generated_images_file_path --batch-size 1`<br>if all the images are the same size, you can remove `--batch-size 1` to accelerate commputing.





# Diffusion Bridge


## Intallation
Install the dependencies with Anaconda and activate the environment with:
```
    pip3 install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    conda create --name diffusion_bridge python=3.9
    conda activate diffusion_bridge
    pip install -r requirements.txt
```
## Test
1. Prepare datasets.
2. Prepare the chechpoint, adjust the vae_model_cath to remain consistent with the previous flow matching settings.
3. Modify options, including dataroot_GT, dataroot_LQ and pretrain_model_G.
4. `python test.py -opt=options/test.yml`

The Test results will be saved in `\results`.



## Train
1. Prepare datasets.
2. Modify options, including dataroot_GT, dataroot_LQ
3. Adjust the vae_model_cath to remain consistent with the previous flow matching settings.
4. `python train.py -opt=options/train.yml` for single GPU.<br> `torchrun --nproc_per_node=2 --master_port=1111 train.py -opt=options/train.yml --launcher pytorch` for multi GPUs. *Attention: see [Important Option Details](#important-option-details)*.
5. You can modify the parameter of the Transformer network architecture parameters in options/train.yml.

The Training log will be saved in `\experiments`.

## Important Option Details
* `dataroot_GT`: Ground Truth (High-Quality) data path.
* `dataroot_LQ`: Low-Quality data path.
* `pretrain_model_G`: Pretraind model path.
* `GT_size, LQ_size`: Size of the data cropped during training.
* `niter`: Total training iterations.
* `val_freq`: Frequency of validation during training.
* `save_checkpoint_freq`: Frequency of saving checkpoint during training.
* `gpu_ids`: In multi-GPU training, GPU ids are separated by commas in multi-gpu training.
* `batch_size`: In multi-GPU training, must satisfy relation: *batch_size/num_gpu>1*.



















