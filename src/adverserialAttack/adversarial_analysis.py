import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader
import numpy as np
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import json
import pandas as pd
from tqdm import tqdm

# Add parent directory to path to import model_utils
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model_utils import load_classifier, SquarePad, DEVICE

# Constants
DATA_DIR = '../../data/adverserial/dataset'
MODEL_PATH = '../../models/best_classifier.pth'
RESULTS_CSV = 'analysis_results.csv'
RESULTS_JSON = 'analysis_results.json'
BATCH_SIZE = 16 
IMG_SIZE = 224

# --- Data Loading ---
def load_data():
    if not os.path.exists(DATA_DIR):
        print(f"Data directory not found at {DATA_DIR}. Checking absolute path...")
        # Fallback to absolute path check if needed, or just raise error
        raise FileNotFoundError(f"Data directory not found: {DATA_DIR}")

    print(f"Loading data from {DATA_DIR}")
    transform = transforms.Compose([
        SquarePad(),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    dataset = ImageFolder(DATA_DIR, transform=transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True) 
    return dataloader, dataset.classes

# --- Model Loading ---
def load_models(class_names):
    # Target Model
    target_model = load_classifier(MODEL_PATH, len(class_names))
    target_model.to(DEVICE)
    target_model.eval()
    
    # Surrogate Model (ViT-B/16)
    print("Loading Surrogate Model...")
    surrogate_model = models.vit_b_16(weights=models.ViT_B_16_Weights.IMAGENET1K_V1)
    surrogate_model.to(DEVICE)
    surrogate_model.eval()
    
    return target_model, surrogate_model

# --- Attacks ---

def fgsm_attack(model, images, labels, eps=0.03):
    images = images.clone().detach().to(DEVICE)
    labels = labels.clone().detach().to(DEVICE)
    images.requires_grad = True
    
    outputs = model(images)
    loss = F.cross_entropy(outputs, labels)
    model.zero_grad()
    loss.backward()
    
    data_grad = images.grad.data
    perturbed_image = images + eps * data_grad.sign()
    perturbed_image = torch.clamp(perturbed_image, 0, 1) 
    return perturbed_image

def pgd_attack(model, images, labels, eps=0.03, alpha=0.01, steps=10, random_start=True):
    images = images.clone().detach().to(DEVICE)
    labels = labels.clone().detach().to(DEVICE)
    original_images = images.clone().detach()
    
    if random_start:
        # Randomly perturb the image within [-eps, eps]
        noise = torch.zeros_like(images).uniform_(-eps, eps).to(DEVICE)
        images = images + noise
        images = torch.clamp(images, 0, 1).detach()

    for _ in range(steps):
        images.requires_grad = True
        outputs = model(images)
        loss = F.cross_entropy(outputs, labels)
        model.zero_grad()
        loss.backward()
        
        adv_images = images + alpha * images.grad.sign()
        eta = torch.clamp(adv_images - original_images, min=-eps, max=eps)
        images = torch.clamp(original_images + eta, min=-2.5, max=2.5).detach() 
        
    return images

def bim_attack(model, images, labels, eps=0.03, alpha=0.005, steps=10):
    return pgd_attack(model, images, labels, eps, alpha, steps, random_start=False)

def simba_attack(model, images, labels, eps=0.2, max_iters=50):
    """
    SimBA (Simple Black-box Attack) implementation using block-based perturbation.
    """
    images = images.clone().detach().to(DEVICE)
    labels = labels.to(DEVICE)
    batch_size, c, h, w = images.shape
    
    for _ in range(max_iters):
        # Generate random noise mask
        noise = torch.zeros_like(images).to(DEVICE)
        mask = torch.rand_like(images) < 0.05 
        noise[mask] = eps
        
        # Directions
        img_plus = torch.clamp(images + noise, 0, 1)
        img_minus = torch.clamp(images - noise, 0, 1)
        
        # Calculate losses
        with torch.no_grad():
            logits_curr = model(images)
            loss_curr = F.cross_entropy(logits_curr, labels, reduction='none')
            
            logits_plus = model(img_plus)
            loss_plus = F.cross_entropy(logits_plus, labels, reduction='none')
            
            logits_minus = model(img_minus)
            loss_minus = F.cross_entropy(logits_minus, labels, reduction='none')
        
        # choose direction that maximizes loss
        update_plus = loss_plus > loss_curr
        update_minus = (loss_minus > loss_curr) & (loss_minus > loss_plus)
        
        new_images = images.clone()
        
        mask_plus = update_plus.view(batch_size, 1, 1, 1).expand_as(images)
        new_images = torch.where(mask_plus, img_plus, new_images)
        
        mask_minus = update_minus.view(batch_size, 1, 1, 1).expand_as(images)
        new_images = torch.where(mask_minus, img_minus, new_images)
        
        images = new_images

    return images

# --- Visualization Helper ---
def denormalize(tensor):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1).to(DEVICE)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1).to(DEVICE)
    return tensor * std + mean

def save_comparison_image(original, adv, true_label, clean_pred, adv_pred, attack_name, filename):
    orig_img = denormalize(original[0]).cpu().detach().permute(1, 2, 0).numpy()
    adv_img = denormalize(adv[0]).cpu().detach().permute(1, 2, 0).numpy()
    
    orig_img = np.clip(orig_img, 0, 1)
    adv_img = np.clip(adv_img, 0, 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(orig_img)
    axes[0].set_title(f"Original\nTrue: {true_label}\nPred: {clean_pred}")
    axes[0].axis('off')
    
    axes[1].imshow(adv_img)
    axes[1].set_title(f"{attack_name}\nPred: {adv_pred}")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()

def compute_surrogate_labels(model, images):
    outputs = model(images)
    _, preds = torch.max(outputs, 1)
    return preds

# --- Main Evaluation Loop ---
def evaluate_attacks():
    dataloader, class_names = load_data()
    print(f"Classes: {class_names}")
    
    target_model, surrogate_model = load_models(class_names)
    
    results = []
    confusion_matrices = {}
    
    attacks = {
        "Clean": None,
        "WhiteBox_FGSM": lambda m, x, y: fgsm_attack(m, x, y, eps=0.03),
        "WhiteBox_PGD": lambda m, x, y: pgd_attack(m, x, y, eps=0.03, alpha=0.01, steps=10),
        "WhiteBox_BIM": lambda m, x, y: bim_attack(m, x, y, eps=0.03, alpha=0.005, steps=10),
        "BlackBox_SimBA": lambda m, x, y: simba_attack(m, x, y, eps=0.2, max_iters=20), 
        "BlackBox_Transfer_FGSM": lambda m, x, y: fgsm_attack(surrogate_model, x, compute_surrogate_labels(surrogate_model, x), eps=0.05),
        "BlackBox_Transfer_PGD": lambda m, x, y: pgd_attack(surrogate_model, x, compute_surrogate_labels(surrogate_model, x), eps=0.05, alpha=0.01, steps=10)
    }

    viz_state = {name: {"success_attack": False, "failed_attack": False} for name in attacks.keys()}
    all_preds = {name: {'true': [], 'pred': []} for name in attacks.keys()}

    print(f"\nProcessing {len(dataloader.dataset)} images...")
    
    pbar = tqdm(total=len(dataloader), desc="Evaluation")
    
    for batch_idx, (images, labels) in enumerate(dataloader):
        images, labels = images.to(DEVICE), labels.to(DEVICE)
        
        clean_out = target_model(images)
        _, clean_preds = torch.max(clean_out, 1)
        
        for name, attack_fn in attacks.items():
            if name == "Clean":
                adv_images = images
            else:
                adv_images = attack_fn(target_model, images, labels)
            
            output = target_model(adv_images)
            _, preds = torch.max(output, 1)
            
            all_preds[name]['true'].extend(labels.cpu().numpy())
            all_preds[name]['pred'].extend(preds.cpu().numpy())
            
            if name != "Clean":
                for i in range(len(labels)):
                    true_idx = labels[i].item()
                    clean_idx = clean_preds[i].item()
                    pred_idx = preds[i].item()
                    
                    if clean_idx == true_idx:
                        if pred_idx != true_idx and not viz_state[name]["success_attack"]:
                            save_comparison_image(
                                images[i:i+1], adv_images[i:i+1], 
                                class_names[true_idx], class_names[clean_idx], class_names[pred_idx], 
                                name, f"vis_{name}_success.png"
                            )
                            viz_state[name]["success_attack"] = True
                            
                        elif pred_idx == true_idx and not viz_state[name]["failed_attack"]:
                            save_comparison_image(
                                images[i:i+1], adv_images[i:i+1], 
                                class_names[true_idx], class_names[clean_idx], class_names[pred_idx], 
                                name, f"vis_{name}_failed.png"
                            )
                            viz_state[name]["failed_attack"] = True
            
        pbar.update(1)
        
    pbar.close()

    final_metrics = []
    
    for name, data in all_preds.items():
        y_true = data['true']
        y_pred = data['pred']
        
        acc = accuracy_score(y_true, y_pred)
        prec = precision_score(y_true, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_true, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_true, y_pred)
        
        confusion_matrices[name] = cm.tolist() 
        
        final_metrics.append({
            "Attack": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1
        })
        
        print(f"[{name}] Accuracy: {acc:.4f}")

    df = pd.DataFrame(final_metrics)
    df.to_csv(RESULTS_CSV, index=False)
    
    with open(RESULTS_JSON, 'w') as f:
        json.dump({
            "metrics": final_metrics,
            "confusion_matrices": confusion_matrices,
            "class_names": class_names
        }, f, indent=4)
        
    print(f"\nEvaluation complete. Results saved to {RESULTS_CSV} and {RESULTS_JSON}.")

if __name__ == "__main__":
    evaluate_attacks()
