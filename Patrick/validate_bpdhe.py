import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torchvision.transforms as T
from exposuredataset import ExposureDataset
from tqdm import tqdm
import torch
import lpips
from torchmetrics.functional import structural_similarity_index_measure as ssim
import torch.nn.functional as F
import bpdhe
import numpy as np

# Loss Functions
def psnr_loss(model_output, gt_img):
            mse = F.mse_loss(model_output, gt_img)
            mse = torch.clamp(mse, min=1e-10)
            psnr = 20 * torch.log10(psnr_max_value / torch.sqrt(mse))
            return -psnr

def ssim_loss(model_output, gt_img):
            score = ssim(model_output, gt_img)
            return 1-score

def lpips_loss(model_output, gt_img):
            return lpips_fn(model_output, gt_img)

def validate(validation_dataloader, device):
    # Init Variables
    psnr_total_score = 0
    ssim_total_score = 0
    lpips_total_score = 0
    n = 0

    with torch.no_grad():
        print("VALIDATING MODEL")
        for input_img, gt_img in tqdm(validation_dataloader):
            input_img = input_img.to(device, non_blocking=True)
            gt_img = gt_img.to(device, non_blocking=True)

            # Convert to a format usable for bpdhe
            image = input_img.detach().cpu().numpy() # remove from gpu and make numpy
            image = image[0] # Reduce dimension
            # print("IMAGE SHAPE:", image.shape)
            image = image.transpose(1, 2, 0) # Fix channel height width order
            image_uint8 = (image * 255).clip(0, 255).astype(np.uint8)
            image_uint8 = image_uint8.astype(np.uint8)
            
            model_output = bpdhe.bpdhe(image_uint8)
            # print("PRODUCED OUTPUT")

            # Convert back to previous image format
            model_output = model_output.astype(np.float32) / 255.0 # back to float
            model_output = model_output.transpose(2, 0, 1)  # change channels, height, width back
            model_output = torch.from_numpy(model_output).unsqueeze(0).to(device) # add baatch dimension and make pytorch image

            # PSNR
            psnr_score = -psnr_loss(model_output, gt_img)
            psnr_total_score += psnr_score.item()
            # SSIM
            ssim_score = 1 - ssim_loss(model_output, gt_img)
            ssim_total_score += ssim_score.item()
            # LPIPS
            lpips_score = lpips_loss(model_output, gt_img)
            lpips_total_score += lpips_score.mean().item()
            n += 1
        
    psnr_avg_score = psnr_total_score / n
    ssim_avg_score = ssim_total_score / n
    lpips_avg_score = lpips_total_score / n
    print(f'PSNR Average Score: {psnr_avg_score}')
    print(f'SSIM Average Score: {ssim_avg_score}')
    print(f'LPIPS Average Score: {lpips_avg_score}')

    return {"psnr": psnr_avg_score, "ssim": ssim_avg_score, "lpips": lpips_avg_score, "counter": n}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
lpips_fn = lpips.LPIPS(net="vgg").to(device)
psnr_max_value = 1.0

validation_input_dir = os.path.join(os.getcwd(), "images/Validation/INPUT_IMAGES")
validation_gt_dir = os.path.join(os.getcwd(), "images/Validation/GT_IMAGES")
validation_transform = T.Compose([
    T.Resize((256, 256)),
    T.ToTensor()
])
batch_size = 1
validation_dataset = ExposureDataset(validation_input_dir, validation_gt_dir, transform=validation_transform)
validation_dataloader = torch.utils.data.DataLoader(validation_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

validate(validation_dataloader, device)
