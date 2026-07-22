import os
import glob
import random
import numpy as np
import rasterio
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.metrics import f1_score, accuracy_score, average_precision_score
from collections import defaultdict

S2_DIR_ORIG = "./SC_downtask_demo_data/sentinel2"
S2_DIR_COMP = "./SC_downtask_demo_data/downstem_syn_s2"
LABEL_DIR = "./SC_downtask_demo_data/labels"

NUM_CLASSES = 6
CLASS_NAMES = ["Impervious", "Agriculture", "Forest_Veg", "Wetlands", "Soil", "Water"]
IN_CHANNELS = 12
BATCH_SIZE = 16
EPOCHS = 20
LR = 1e-4
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

VAL_REGION = "4881_3344_13_2019_04"
TEST_REGION = "4881_3344_13_2019_05"

def seed_everything(seed=42):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class S2SceneDataset(Dataset):
    def __init__(self, s2_dir, label_dir, filenames, is_train=False):
        self.s2_dir = s2_dir
        self.label_dir = label_dir
        self.filenames = filenames
        self.is_train = is_train

    def __len__(self):
        return len(self.filenames)

    def __getitem__(self, idx):
        filename = self.filenames[idx]
        s2_path = os.path.join(self.s2_dir, filename)
        label_path = os.path.join(self.label_dir, filename)
        
        with rasterio.open(s2_path) as src:
            s2_data = src.read(list(range(1, IN_CHANNELS + 1))).astype(np.float32)
            s2_data = s2_data / 10000.0 
            
        with rasterio.open(label_path) as src:
            label_data = src.read()
        
        label_data = label_data[:6, :, :]
        scene_label = (np.max(label_data, axis=(1, 2)) > 0).astype(np.float32) 
        
        if self.is_train:
            if random.random() > 0.5:
                s2_data = np.flip(s2_data, axis=2)
            if random.random() > 0.5:
                s2_data = np.flip(s2_data, axis=1)
            k = random.randint(0, 3)
            if k > 0:
                s2_data = np.rot90(s2_data, k, axes=(1, 2))
                
        return torch.from_numpy(s2_data.copy()), torch.from_numpy(scene_label.copy())

def calculate_pos_weights(label_dir, train_filenames):
    label_counts = np.zeros(NUM_CLASSES)
    total = len(train_filenames)
    for fname in train_filenames:
        lbl_path = os.path.join(label_dir, fname)
        with rasterio.open(lbl_path) as src:
            lbl = src.read()[:6, :, :]
        label_counts += (np.max(lbl, axis=(1, 2)) > 0).astype(int)
        
    pos_weights = (total - label_counts) / (label_counts + 1e-5)
    return torch.tensor(pos_weights, dtype=torch.float32)

def get_multilabel_model(in_channels, num_classes):
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    original_conv1 = model.conv1
    model.conv1 = nn.Conv2d(
        in_channels, original_conv1.out_channels, 
        kernel_size=original_conv1.kernel_size, 
        stride=original_conv1.stride, 
        padding=original_conv1.padding, bias=original_conv1.bias
    )
    with torch.no_grad():
        model.conv1.weight[:] = original_conv1.weight.mean(dim=1, keepdim=True)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

class MultilabelFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, pos_weight=None):
        super(MultilabelFocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.pos_weight = pos_weight

    def forward(self, inputs, targets):
        bce_loss = nn.functional.binary_cross_entropy_with_logits(inputs, targets, reduction='none', pos_weight=self.pos_weight)
        pt = torch.exp(-bce_loss)
        return (self.alpha * (1 - pt) ** self.gamma * bce_loss).mean()

def train_pipeline(run_name, s2_dir, train_filenames, val_filenames, pos_weights):
    print(f"\n{'='*20} [Stage 1] train and eval: {run_name} {'='*20}")
    
    train_dataset = S2SceneDataset(s2_dir, LABEL_DIR, train_filenames, is_train=True)
    val_dataset = S2SceneDataset(s2_dir, LABEL_DIR, val_filenames, is_train=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    model = get_multilabel_model(IN_CHANNELS, NUM_CLASSES).to(DEVICE)
    criterion = MultilabelFocalLoss(pos_weight=pos_weights.to(DEVICE))
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS, eta_min=1e-6)
    
    best_macro_f1 = 0.0
    best_thresholds = np.full(NUM_CLASSES, 0.5)
    model_save_path = f"best_model_{run_name}.pth"
    
    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            optimizer.zero_grad()
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * inputs.size(0)
            
        scheduler.step()
        
        model.eval()
        all_probs, all_targets = [], []
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                out = model(inputs)
                out_h = model(torch.flip(inputs, dims=[3]))
                out_v = model(torch.flip(inputs, dims=[2]))
                probs = (torch.sigmoid(out) + torch.sigmoid(out_h) + torch.sigmoid(out_v)) / 3.0
                all_probs.extend(probs.cpu().numpy())
                all_targets.extend(targets.cpu().numpy())
                
        all_probs = np.array(all_probs)
        all_targets = np.array(all_targets)
        
        epoch_thresholds = np.full(NUM_CLASSES, 0.5)
        epoch_f1s = np.zeros(NUM_CLASSES)
        for c in range(NUM_CLASSES):
            best_t, best_f1_c = 0.5, 0.0
            for t in np.arange(0.01, 0.90, 0.01):
                preds_c = (all_probs[:, c] > t).astype(int)
                f1_c = f1_score(all_targets[:, c], preds_c, zero_division=0)
                if f1_c > best_f1_c:
                    best_f1_c = f1_c
                    best_t = t
            epoch_thresholds[c] = best_t
            epoch_f1s[c] = best_f1_c
            
        macro_f1 = np.mean(epoch_f1s)
        print(f"Epoch [{epoch+1:02d}/{EPOCHS}] | Train Loss: {train_loss/len(train_dataset):.4f} | Val Macro F1: {macro_f1:.4f}")
        
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_thresholds = epoch_thresholds
            torch.save(model.state_dict(), model_save_path)

    print(f"[{run_name}] Training complete. Best per-class validation thresholds: {np.round(best_thresholds, 2)}")
    return model_save_path, best_thresholds

def test_evaluation(run_name, s2_dir, test_filenames, model_path, thresholds):
    print(f"\n{'='*20} [Stage 2] Independent test: {run_name} {'='*20}")
    
    test_dataset = S2SceneDataset(s2_dir, LABEL_DIR, test_filenames, is_train=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)
    
    model = get_multilabel_model(IN_CHANNELS, NUM_CLASSES).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE, weights_only=True))
    model.eval()
    
    all_probs, all_targets = [], []
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            out = model(inputs)
            out_h = model(torch.flip(inputs, dims=[3]))
            out_v = model(torch.flip(inputs, dims=[2]))
            probs = (torch.sigmoid(out) + torch.sigmoid(out_h) + torch.sigmoid(out_v)) / 3.0
            
            all_probs.extend(probs.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    all_probs = np.array(all_probs)
    all_targets = np.array(all_targets)
    
    all_preds = (all_probs > thresholds).astype(int)
    
    acc = accuracy_score(all_targets, all_preds)
    
    per_class_f1 = []
    per_class_ap = []
    
    for c in range(NUM_CLASSES):
        f1_c = f1_score(all_targets[:, c], all_preds[:, c], zero_division=0)
        per_class_f1.append(f1_c)

        if np.sum(all_targets[:, c]) > 0:
            ap_c = average_precision_score(all_targets[:, c], all_probs[:, c])
        else:
            ap_c = np.nan
        per_class_ap.append(ap_c)
        
    macro_f1 = np.mean(per_class_f1)
    
    valid_aps = [ap for ap in per_class_ap if not np.isnan(ap)]
    mAP = np.mean(valid_aps) if valid_aps else 0.0
    
    return {
        'acc': acc, 'macro_f1': macro_f1, 'mAP': mAP, 
        'per_class_f1': per_class_f1, 'per_class_ap': per_class_ap
    }

if __name__ == "__main__":
    seed_everything(42)
    print(f"Device: {DEVICE}")
    
    all_s2_files = glob.glob(os.path.join(S2_DIR_ORIG, "*.tif"))
    valid_filenames = []
    for s2_path in all_s2_files:
        fname = os.path.basename(s2_path)
        if os.path.exists(os.path.join(LABEL_DIR, fname)) and os.path.exists(os.path.join(S2_DIR_COMP, fname)):
            valid_filenames.append(fname)
    valid_filenames.sort()
    
    print(f"Valid data pairs: {len(valid_filenames)}")
    
    train_filenames, val_filenames, test_filenames = [], [], []
    for fname in valid_filenames:
        if fname.startswith(VAL_REGION):
            val_filenames.append(fname)
        elif fname.startswith(TEST_REGION):
            test_filenames.append(fname)
        else:
            train_filenames.append(fname)
            
    print("\nFinal dataset split:")
    print(f"  - Train: {len(train_filenames)} images")
    print(f"  - Val  : {len(val_filenames)} images (region prefix: {VAL_REGION})")
    print(f"  - Test : {len(test_filenames)} images (region prefix: {TEST_REGION})")
    
    pos_weights = calculate_pos_weights(LABEL_DIR, train_filenames)
    
    seed_everything(42)
    orig_model_path, orig_thresholds = train_pipeline("ORIGINAL_S2", S2_DIR_ORIG, train_filenames, val_filenames, pos_weights)
    test_metrics_orig = test_evaluation("ORIGINAL_S2", S2_DIR_ORIG, test_filenames, orig_model_path, orig_thresholds)
    
    seed_everything(42)
    comp_model_path, comp_thresholds = train_pipeline("COMPRESSED_S2", S2_DIR_COMP, train_filenames, val_filenames, pos_weights)
    test_metrics_comp = test_evaluation("COMPRESSED_S2", S2_DIR_COMP, test_filenames, comp_model_path, comp_thresholds)
    
    print("\n" + "="*70)
    print("FINAL TEST-SET COMPARISON (Test Set Evaluation)")
    print("F1 uses validation-set thresholds; mAP uses raw probabilities and is threshold-independent.")
    print("="*70)
    print(f"{'Global Metric':<15s} | {'Original':<12s} | {'Compressed':<12s} | {'Diff (Gain/Drop)':<15s}")
    print("-" * 70)
    
    diff_acc = test_metrics_comp['acc'] - test_metrics_orig['acc']
    print(f"{'Exact Acc':<15s} | {test_metrics_orig['acc']:.4f}       | {test_metrics_comp['acc']:.4f}       | {diff_acc:+.4f}")
    
    diff_f1 = test_metrics_comp['macro_f1'] - test_metrics_orig['macro_f1']
    print(f"{'Macro F1':<15s} | {test_metrics_orig['macro_f1']:.4f}       | {test_metrics_comp['macro_f1']:.4f}       | {diff_f1:+.4f}")
    
    diff_map = test_metrics_comp['mAP'] - test_metrics_orig['mAP']
    print(f"{'mAP':<15s} | {test_metrics_orig['mAP']:.4f}       | {test_metrics_comp['mAP']:.4f}       | {diff_map:+.4f}")
    
    print("\n" + "-" * 70)
    print(f"{'Per-Class mAP':<15s} | {'Original':<12s} | {'Compressed':<12s} | {'Diff':<15s}")
    print("-" * 70)
    for i, name in enumerate(CLASS_NAMES):
        orig_ap = test_metrics_orig['per_class_ap'][i]
        comp_ap = test_metrics_comp['per_class_ap'][i]
        # AP is NaN when the class has no ground-truth instance in the test set.
        if np.isnan(orig_ap):
            print(f"{name:<15s} | {'N/A (No GT)':<12s} | {'N/A (No GT)':<12s} | {'-':<15s}")
        else:
            diff = comp_ap - orig_ap
            print(f"{name:<15s} | {orig_ap:.4f}       | {comp_ap:.4f}       | {diff:+.4f}")
    print("="*70)
