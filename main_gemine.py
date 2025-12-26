import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
import os
import csv
import uuid
import time
import inspect
import json
from torch.cuda.amp import GradScaler, autocast
from torchinfo import summary
import warnings
from tqdm import tqdm
import traceback

# ایمپورت‌های کاستوم شما (فرض بر وجود این فایل‌هاست)
from read_dataset import create_data
from base_modeles.Resnet import ResNetWang_1layer, ResNetWang_2layer, ResNetWang_3layer
# from functon import SignalDataset # این را داخل همین کد تعریف کردیم

# جلوگیری از وارنینگ‌های اضافی
warnings.filterwarnings("ignore")

# ==========================================
# تنظیمات شتاب‌دهنده
# ==========================================
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True 

# ==========================================
# 1. کلاس Dataset
# ==========================================
class SignalDataset(Dataset):
    def __init__(self, X_data, y_data):
        self.X = torch.tensor(X_data, dtype=torch.float32)
        self.y = torch.tensor(y_data, dtype=torch.long)
        
        if len(self.X.shape) == 2:
            self.X = self.X.unsqueeze(1)
        elif len(self.X.shape) == 3 and self.X.shape[2] < self.X.shape[1]:
            self.X = self.X.permute(0, 2, 1)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ==========================================
# 2. تابع تقسیم داده (K-Fold)
# ==========================================
def k_fold(folds, index):
    test_data = folds[index]
    # استفاده از لیست کامپرهنشن برای سرعت بیشتر
    train_data = np.concatenate([folds[i] for i in range(len(folds)) if i != index])
    return train_data, test_data

# ==========================================
# 3. تابع آموزش (اصلاح شده)
# ==========================================
def train_model(model, train_loader, val_loader, num_epochs, device, optimizer, criterion,
                save_model_dir, save_name, history=None, use_amp=True,
                best_acc=0.0, best_val_loss=100, best_train_loss=100):
    
    if history is None:
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    scaler = GradScaler() if use_amp and device.type == 'cuda' else None
    
    best_acc_number = 0
    best_train_loss_number = 0
    best_val_loss_number = 0
    n_early_stopping = 0
    
    full_save_dir = os.path.join(save_model_dir, save_name)
    best_val_path = os.path.join(full_save_dir, "best_val_loss.pth")
    best_acc_path = os.path.join(full_save_dir, "best.pth")

    # --- اصلاح خطا: حذف epoch از تعریف اولیه tqdm ---
    pbar = tqdm(range(num_epochs), total=num_epochs, unit="epoch")
    
    for epoch in pbar:
        # آپدیت متن نوار پیشرفت داخل حلقه
        pbar.set_description(f"Epoch {epoch+1}/{num_epochs}")

        # --- فاز آموزش ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            
            optimizer.zero_grad(set_to_none=True)
            
            with autocast(enabled=(use_amp and device.type == 'cuda')):
                outputs = model(images)
                loss = criterion(outputs, labels)
            
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_train += labels.size(0)
            correct_train += (predicted == labels).sum().item()
            
        avg_train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct_train / total_train

        # --- فاز اعتبارسنجی ---
        model.eval()
        correct_val = 0
        total_val = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
                
                with autocast(enabled=(use_amp and device.type == 'cuda')):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        avg_val_loss = val_loss / len(val_loader)
        val_acc = 100 * correct_val / total_val

        # ذخیره تاریخچه
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)

        # آپدیت اطلاعات نوار پیشرفت (اختیاری)
        pbar.set_postfix({'TLoss': f'{avg_train_loss:.3f}', 'VLoss': f'{avg_val_loss:.3f}'})

        # --- لاجیک ذخیره مدل و Early Stopping ---
        if epoch > 10:
            saved_any = False
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_val_loss_number = 0
                torch.save(model.state_dict(), best_val_path)
                saved_any = True
            
            if avg_train_loss < best_train_loss:
                best_train_loss = avg_train_loss
                best_train_loss_number = 0
            
            if val_acc > best_acc:
                best_acc = val_acc
                best_acc_number = 0
                torch.save(model.state_dict(), best_acc_path)
                saved_any = True
            
            best_acc_number += 1
            best_train_loss_number += 1
            best_val_loss_number += 1
            
            # Early Stopping
            if best_val_loss_number > 30:
                if avg_train_loss < avg_val_loss * 0.8 or best_train_loss_number == 50:
                    if n_early_stopping > 10:
                        # print(f'Early stopping at epoch {epoch}')
                        return model, history
                    else:
                        n_early_stopping += 1
                else:
                    n_early_stopping = 0
                    
    return model, history

# ==========================================
# 4. تابع مدیریت تک مدل
# ==========================================
def train_single_model_instance(
        save_name,
        classes_model,
        irn,
        persion_val,
        all_data, 
        all_label,
        signales, 
        batch_size,
        learning_rate,
        save_model_dir,
        num_epochs,
        input_dict_str
 ):
    
    x_train, x_val = k_fold(all_data, persion_val)
    y_train, y_val = k_fold(all_label, persion_val)

    dataset_train = SignalDataset(x_train, y_train)
    dataset_val = SignalDataset(x_val, y_val)

    train_loader = DataLoader(dataset=dataset_train, batch_size=batch_size, shuffle=True, 
                              num_workers=8, pin_memory=True, persistent_workers=True, prefetch_factor=2)
    val_loader = DataLoader(dataset=dataset_val, batch_size=batch_size, shuffle=False, 
                            num_workers=4, pin_memory=True, persistent_workers=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    classes = np.unique(y_train)
    NUM_CLASSES = len(classes)
    INPUT_CHANNELS = len(signales)
    
    model = classes_model(input_channels=INPUT_CHANNELS, num_classes=NUM_CLASSES, irn=irn)
    model = model.to(device)

    try:
        model = torch.compile(model)
    except:
        pass

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate,weight_decay=0.01)

    full_save_dir = os.path.join(save_model_dir, save_name)
    os.makedirs(full_save_dir, exist_ok=True)
    save_path_last = os.path.join(full_save_dir, "last.pth")
    history_csv_path = os.path.join(full_save_dir, "saved_history.csv")

    try:
        if os.path.exists(save_path_last):
            checkpoint = torch.load(save_path_last)
            model.load_state_dict(checkpoint)
            
            df = pd.read_csv(history_csv_path)
            max_acc = df['val_acc'].max()
            min_loss_train = df['train_loss'].min()
            min_loss_val = df['val_loss'].min()
            history = df.to_dict(orient='list')
            print(f'Resuming: {save_name}')
        else:
            raise FileNotFoundError
    except:
        history = None
        max_acc = 0.0
        min_loss_train = 100.0
        min_loss_val = 100.0

    model, history = train_model(
        model, train_loader, val_loader, num_epochs, device, optimizer, criterion,
        save_model_dir, save_name, history, 
        best_acc=max_acc, best_val_loss=min_loss_val, best_train_loss=min_loss_train
    )

    torch.save(model.state_dict(), save_path_last)
    df_history = pd.DataFrame(history)
    df_history.to_csv(history_csv_path, index=False)

    return input_dict_str, df_history, classes

# ==========================================
# 5. تابع اصلی مدیریت کل آزمایش‌ها
# ==========================================
def training_all_moadeles(
        list_persiones,
        list_signales,
        lsit_classes_modeles,
        batch_size,
        list_irn,
        hisroy_data_all_modeles="/mnt/d/code/pain/cnn_lstm_signall-pain-/resultes/training_log_gemine.csv",
        label_col='Heater_cleaned',
        save_base_dir='/mnt/d/code/pain/cnn_lstm_signall-pain-/history'
):  
    folder_path = os.path.dirname(hisroy_data_all_modeles)
    os.makedirs(folder_path, exist_ok=True)
    
    if not os.path.exists(hisroy_data_all_modeles):
        with open(hisroy_data_all_modeles, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id_model', 'acc_val', 'acc_train', 'loss_val', 'loss_train', 'signales', 
                            'persion_val', 'labelse', 'classes_labeles', 'parametrs'])

    for signales in list_signales:
        print(f"\n====== Processing Signals: {signales} ======")
        
        try:
            print("Loading Dataset into RAM...")
            all_data, all_label = create_data(
                signales=signales,
                label_col=label_col,
                windowsize=8,
                z_score_normalization=True
            )
            print("Dataset Loaded Successfully.")
        except Exception as e:
            print(f"Error loading data for {signales}: {e}")
            continue

        for irn in list_irn:
            for classes_model in lsit_classes_modeles:
                id_model = str(uuid.uuid4())
                for persion_val in list_persiones:
                    
                    save_name = f'{id_model}/{persion_val}'
                    
                    print(f"--- Training: Model={classes_model.__name__}, Subj={persion_val}, IRN={irn} ---")
                    
                    params = {
                        "model": classes_model.__name__,
                        "irn": irn,
                        "signals": signales,
                        "batch_size": batch_size,
                        "person": persion_val
                    }
                    params_str = json.dumps(params)

                    try:
                        parametrs, df_history, classes_labeles = train_single_model_instance(
                            save_name=save_name,
                            classes_model=classes_model,
                            irn=irn,
                            persion_val=persion_val,
                            all_data=all_data,
                            all_label=all_label,
                            signales=signales,
                            batch_size=batch_size,
                            learning_rate=0.001,
                            save_model_dir=save_base_dir,
                            num_epochs=10000,
                            input_dict_str=params_str
                        )
                        
                        acc_val = df_history['val_acc'].max()
                        acc_train = df_history['train_acc'].max()
                        loss_val = df_history['val_loss'].min()
                        loss_train = df_history['train_loss'].min()
                        
                        # --- اصلاح خطا: حذف فاصله اضافی در فرمت استرینگ ---
                        print(f'best acc val :{acc_val:.2f}| best acc_train: {acc_train:.2f}|best loss val : {loss_val:.4f}| best loss trian : {loss_train:.4f}')
                        
                        with open(hisroy_data_all_modeles, mode='a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([id_model, acc_val, acc_train, loss_val, loss_train, signales, 
                                            persion_val, label_col, classes_labeles, parametrs])
                            
                    except Exception as e:
                        print(f"Failed on {save_name}: {e}")
                        traceback.print_exc()

# ==========================================
# اجرای کد
# ==========================================
if __name__ == '__main__':
    list_signales = [  ['Ecg'], ['Eda_RB'],['Eda_E4'],['Tmp'], ['Ibi'], ['Hr'], ['Resp'], 
                    ['Emg'],['Bvp']]
    lsit_classes_modeles = [ResNetWang_1layer, ResNetWang_2layer,ResNetWang_3layer]

    training_all_moadeles(
            list_persiones=range(1),
            list_signales=list_signales,
            lsit_classes_modeles=lsit_classes_modeles,
            batch_size=256 * 16,
            list_irn=[2],
            hisroy_data_all_modeles="/mnt/d/code/pain/cnn_lstm_signall-pain-/resultes/training_log_gemine_optimzer_adamw.csv",
            label_col='Heater_cleaned'
    )