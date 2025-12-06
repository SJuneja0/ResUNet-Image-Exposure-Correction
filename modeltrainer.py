import os
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
import torchvision.transforms as transforms
from torchmetrics.functional import structural_similarity_index_measure as ssim
from PIL import Image
import lpips
from tqdm import tqdm

import resunet
import exposuredataset


class ModelTrainer():
    def __init__(self, device):
        self.device = device
        self.lpips_fn = lpips.LPIPS(net="vgg").to(self.device)
        self.lpips_fn.eval()
        self.psnr_max_value = 1.0 # Liable to change, need to research more
        
    def train(self, model, epochs, lr, wd, crit, train_dataloader, validation_dataloader, is_validate=False, save_path=False):
        # Init validating metrics
        score_PSNR = []
        score_SSIM = []
        score_LPIPS = []
        
        model.to(self.device)
        criterion = self.get_criterion(crit)
        if criterion == None: return
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        for epoch in tqdm(range(epochs), desc="Epochs"):
            model.train()
            for i, (input_img, gt_img) in enumerate(tqdm(train_dataloader, desc=f"Epoch {epoch+1} / {epochs}")):
                # sending data to GPU for faster processing
                input_img = input_img.to(self.device, non_blocking=True) 
                gt_img = gt_img.to(self.device, non_blocking=True)
                model_output = model(input_img)
                loss = criterion(model_output, gt_img)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            if save_path:
                checkpoint_path = os.path.join(os.getcwd(), "models", f"resunet_epoch{epoch+1}_{save_path}.pth")
                torch.save(model.state_dict(), checkpoint_path)
                print(f"Checkpoint saved: {checkpoint_path}")
            
            if is_validate:
                scores = self.validate(model, validation_dataloader)
                score_PSNR.append(scores["psnr"])
                score_SSIM.append(scores["ssim"])
                score_LPIPS.append(scores["lpips"])

        if is_validate:
            return {"psnr":score_PSNR, "ssim":score_SSIM, "lpips":score_LPIPS} # No return if is_validate is false

    def get_criterion(self, criterion):
        # For each criterion, define and return that function
        if criterion == "psnr":
            return self.psnr_loss
        if criterion == "ssim":
            return self.ssim_loss
        if criterion == "lpips":
            return self.lpips_loss
        
        print("ERROR: No Criterion selected")
        return None
    
    # Loss Functions
    def psnr_loss(self, model_output, gt_img):
                mse = F.mse_loss(model_output, gt_img)
                mse = torch.clamp(mse, min=1e-10)
                psnr = 20 * torch.log10(self.psnr_max_value / torch.sqrt(mse))
                return -psnr
    
    def ssim_loss(self, model_output, gt_img):
                score = ssim(model_output, gt_img)
                return 1-score
    
    def lpips_loss(self, model_output, gt_img):
                return self.lpips_fn(model_output, gt_img)
    
    def validate(self, model, validation_dataloader):
        model.eval()

        # Init Variables
        psnr_total_score = 0
        ssim_total_score = 0
        lpips_total_score = 0
        n = 0

        with torch.no_grad():
            print("VALIDATING MODEL")
            for input_img, gt_img in tqdm(validation_dataloader):
                input_img = input_img.to(self.device, non_blocking=True)
                gt_img = gt_img.to(self.device, non_blocking=True)
                model_output = model(input_img)

                # PSNR
                psnr_score = -self.psnr_loss(model_output, gt_img)
                psnr_total_score += psnr_score.item()
                # SSIM
                ssim_score = 1 - self.ssim_loss(model_output, gt_img)
                ssim_total_score += ssim_score.item()
                # LPIPS
                lpips_score = self.lpips_loss(model_output, gt_img)
                lpips_total_score += lpips_score.mean().item()
                n += 1
            
        psnr_avg_score = psnr_total_score / n
        ssim_avg_score = ssim_total_score / n
        lpips_avg_score = lpips_total_score / n
        print(f'PSNR Average Score: {psnr_avg_score}')
        print(f'SSIM Average Score: {ssim_avg_score}')
        print(f'LPIPS Average Score: {lpips_avg_score}')

        return {"psnr": psnr_avg_score, "ssim": ssim_avg_score, "lpips": lpips_avg_score, "counter": n}
    
