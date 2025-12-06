import torchvision.transforms as T
import torch
import os
import csv

from torch.utils.data import Subset
from resunet import ResUNet
from exposuredataset import ExposureDataset
from modeltrainer import ModelTrainer
import matplotlib.pyplot as plt

if __name__ == "__main__":
    print("///////////////")
    print("///////////////")
    print("PROGRAM STARTING")
    print("///////////////")
    print("///////////////")

    ### init variables
    batch_size = 4
    epochs = 4
    lr = 0.001
    wd = 0.0001
    crit = "psnr"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device Used {device}")


    ### create a resunet model
    print("+++++++++++++++")
    print("CREATING RESUNET MODEL")
    
    model1 = ResUNet()
    model2 = ResUNet()
    model3 = ResUNet()
    model4 = ResUNet()
    model5 = ResUNet()
    model6 = ResUNet()

    print("FINISHED RESUNET MODEL")
    print("+++++++++++++++")

    ### get datasets
    print("---------------")
    print("CREATING DATASETS AND DATALOADERS")
    
    # Training Dataset
    print("Training dataset")
    train_input_dir = os.path.join(os.getcwd(), "images/Training/INPUT_IMAGES")
    train_gt_dir = os.path.join(os.getcwd(), "images/Training/GT_IMAGES")
    train_transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor()
    ])
    train_dataset = ExposureDataset(train_input_dir, train_gt_dir, transform=train_transform)
    train_dataloader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)


    num_first_samples = 2048
    indices = list(range(num_first_samples))
    subset_dataset = Subset(train_dataset, indices)
    subset_dataloader = torch.utils.data.DataLoader(subset_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)



    # Validation Dataset
    print("Validation dataset")
    validation_input_dir = os.path.join(os.getcwd(), "images/Validation/INPUT_IMAGES")
    validation_gt_dir = os.path.join(os.getcwd(), "images/Validation/GT_IMAGES")
    validation_transform = T.Compose([
        T.Resize((256, 256)),
        T.ToTensor()
    ])
    validation_dataset = ExposureDataset(validation_input_dir, validation_gt_dir, transform=validation_transform)
    validation_dataloader = torch.utils.data.DataLoader(validation_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    # # Testing Dataset
    # print("Testing dataset")
    # test_input_dir = os.path.join(os.getcwd(), "images/Testing/INPUT_IMAGES")
    # # test_gt_dir = os.path.join(os.getcwd(), "images/Testing/{....}")
    # test_transform = T.Compose([
    #     T.Resize((256, 256)),
    #     T.ToTensor()
    # ])
    # # test_dataset = ExposureDataset(test_input_dir, test_gt_dir, transform=test_transform)
    # # test_dataloader = torch.utils.data.DataLoader(test_dataset, batch_size=batch_size, shuffle=True, pin_memory=True)

    print("FINISHED DATASETS AND DATALOADERS")
    print("---------------")

    ### train the model
    print("===============")
    print("TRAINING THE MODEL")

    # Set training parameters
    epochs1, lr1, wd1 = 30, 0.001, 0.0001
    # epochs2, lr2, wd2 = 4, 0.001, 0.0001
    # epochs3, lr3, wd3 = 4, 0.002, 0.0000
    # epochs4, lr4, wd4 = 8, 0.001, 0.0001
    # epochs5, lr5, wd5 = 16, 0.001, 0.0001
    # epochs6, lr6, wd6 = 16, 0.002, 0.0000

    # Train each model
    trainer = ModelTrainer(device)
    scores1 = trainer.train(model1, epochs1, lr1, wd1, crit, train_dataloader, validation_dataloader, is_validate=True, save_path="010")
    # scores2 = trainer.train(model2, epochs2, lr2, wd2, crit, train_dataloader, validation_dataloader, is_validate=True, save_path="002")
    # scores3 = trainer.train(model3, epochs3, lr3, wd3, crit, train_dataloader, validation_dataloader, is_validate=True, save_path="003")
    # scores4 = trainer.train(model4, epochs4, lr4, wd4, crit, subset_dataloader, validation_dataloader, is_validate=True, save_path="004")
    # scores5 = trainer.train(model4, epochs4, lr4, wd4, crit, subset_dataloader, validation_dataloader, is_validate=True, save_path="005")
    # scores6 = trainer.train(model4, epochs4, lr4, wd4, crit, subset_dataloader, validation_dataloader, is_validate=True, save_path="006")

    print(scores1)
    # print(scores2)
    # print(scores3)
    # print(scores4)
    # print(scores5)
    # print(scores6)

    all_scores = [scores1] #scores2, scores3, scores4, scores5, scores6]

    # Save model weights for future use
    os.makedirs("models", exist_ok=True)
    torch.save(model1.state_dict(), os.path.join(os.getcwd(), "models", "resunet_weights10.pth"))
    print("Model weights saved to models/resunet_weights10.pth")
    # torch.save(model2.state_dict(), os.path.join(os.getcwd(), "models", "resunet_weights2.pth"))
    # print("Model weights saved to models/resunet_weights2.pth")
    # torch.save(model3.state_dict(), os.path.join(os.getcwd(), "models", "resunet_weights3.pth"))
    # print("Model weights saved to models/resunet_weights3.pth")
    # torch.save(model4.state_dict(), os.path.join(os.getcwd(), "models", "resunet_weights4.pth"))
    # print("Model weights saved to models/resunet_weights4.pth")  
    # torch.save(model5.state_dict(), os.path.join(os.getcwd(), "models", "resunet_weights5.pth"))
    # print("Model weights saved to models/resunet_weights5.pth")  
    # torch.save(model6.state_dict(), os.path.join(os.getcwd(), "models", "resunet_weights6.pth"))
    # print("Model weights saved to models/resunet_weights6.pth")  

    # Save training scores to a txt
    with open("training_scores2.txt", "w") as f:
        for i, scores in enumerate(all_scores, start=1):
            f.write(f"=== Model {i} Training Scores ===\n")
            f.write("Epoch\tPSNR\tSSIM\tLPIPS\n")
            for epoch in range(len(scores["psnr"])):
                f.write(f"{epoch+1}\t{scores['psnr'][epoch]}\t{scores['ssim'][epoch]}\t{scores['lpips'][epoch]}\n")
            f.write("\n")  # Add space between models

    # Save training scores to CSV
    # Open CSV file for writing
    with open("training_scores2.csv", "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        # Write header row
        header = ["Epoch"]
        for i in range(1, 5):
            header += [f"Model{i}_PSNR", f"Model{i}_SSIM", f"Model{i}_LPIPS"]
        writer.writerow(header)
        
        # Determine number of epochs
        num_epochs = len(scores1["psnr"])
        
        # Write each epoch's data
        for epoch in range(num_epochs):
            row = [epoch + 1]  # Epoch number
            for scores in all_scores:
                row += [scores["psnr"][epoch], scores["ssim"][epoch], scores["lpips"][epoch]]
            writer.writerow(row)
    print("Training scores saved to training_scores2.csv")

     


    print("FINISHED TRAINING MODEL")
    print("===============")

    ### visual results with plt
    print("###############")
    print("DISPLAYING RESULTS")

    # if scores:
    #     psnr = scores["psnr"]
    #     ssim = scores["ssim"]
    #     lpips = scores["lpips"]
    #     x_axis = list(range(1, len(psnr)+1))

    #     plt.plot(x_axis, psnr, label='PSNR', color='red', linestyle='-', marker='*')
    #     plt.plot(x_axis, ssim, label='SSIM', color='green', linestyle='--', marker='o')
    #     plt.plot(x_axis, lpips, label='LPIPS', color='blue', linestyle=':', marker='x')

    #     plt.xlabel('Epochs (#)')
    #     plt.ylabel('Metric Score')
    #     plt.title('ResUNet Model Accuracy Scores')
    #     plt.legend()
    #     plt.grid(True)
    #     plt.show()

    print("FINISHED DISPLAYING RESULTS")
    print("###############")


    print("///////////////")
    print("///////////////")
    print("PROGRAM FINISHED")
    print("///////////////")
    print("///////////////")
    


