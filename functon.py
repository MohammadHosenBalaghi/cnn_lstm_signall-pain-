import numpy as np
import pandas as pd
def k_fold(folds, index):
 
    test_data = folds[index]
    
  
    train_data = np.concatenate(folds[:index] + folds[index+1:])
    
    return train_data, test_data



import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class SignalDataset(Dataset):
    def __init__(self, X_data, y_data):
        """
        X_data: آرایه نامپای سیگنال‌ها
        y_data: آرایه نامپای لیبل‌ها (که قبلاً به 0, 1, 2... تبدیل شده‌اند)
        """
        # تبدیل داده‌ها به تنسور
        # برای شبکه عصبی، ورودی باید float32 باشد
        self.X = torch.tensor(X_data, dtype=torch.float32)
        
        # برای لیبل‌ها در کلاسیفیکیشن، باید long باشند
        self.y = torch.tensor(y_data, dtype=torch.long)
        
        # بررسی و اصلاح ابعاد (خیلی مهم برای 1D-CNN)
        # مدل‌های 1D-CNN انتظار دارند ورودی به شکل (Batch, Channel, Time) باشد
        # اگر داده شما (Batch, Time) است، باید یک بُعد کانال اضافه کنیم
        if len(self.X.shape) == 2:
            self.X = self.X.unsqueeze(1) # تبدیل (N, T) به (N, 1, T)
            
        # اگر داده شما (Batch, Time, Channel) است، باید جای Time و Channel عوض شود
        elif len(self.X.shape) == 3 and self.X.shape[2] < self.X.shape[1]:
            self.X = self.X.permute(0, 2, 1) # تبدیل (N, T, C) به (N, C, T)

    def __len__(self):
        # تعداد کل نمونه‌ها را برمی‌گرداند
        return len(self.X)

    def __getitem__(self, idx):
        # یک نمونه و لیبل مربوطه را برمی‌گرداند
        return self.X[idx], self.y[idx]

import torch
import time
from tqdm import tqdm
from torch.cuda.amp import GradScaler, autocast # مورد ۱: برای Mixed Precision

import torch
import time
import os  # برای مدیریت مسیر فایل‌ها
from tqdm import tqdm
from torch.cuda.amp import GradScaler, autocast

def train_model(model, 
                train_loader, 
                val_loader, 
                num_epochs, 
                device, 
                optimizer,
                criterion,
                save_model_dir,
                save_name,
                history=None,
                use_amp=True,
                best_acc = 0.0,
                best_val_loss = 100,
                best_train_loss = 100):
    
    start_time = time.time()
    
    if history is None:
        history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
    
    scaler = GradScaler() if use_amp and device.type == 'cuda' else None
    
    # متغیر برای نگهداری بهترین دقت دیده شده تا الان
    

    best_acc_number  = 0
    best_train_loss_number = 0
    best_val_loss_number = 0
    n_early_stopping = 0
    # --- اصلاح خطا: حذف epoch از تعریف اولیه tqdm ---
    pbar = tqdm(range(num_epochs), total=num_epochs, unit="epoch")
    for epoch in pbar:
        # --- فاز آموزش (Training) ---
        model.train()
        running_loss = 0.0
        correct_train = 0
        total_train = 0
        
        
        
        for i, (images, labels) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            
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
            pbar.set_postfix({'Loss': loss.item()})
            
        train_acc = 100 * correct_train / total_train
        avg_train_loss = running_loss / len(train_loader)

        # --- فاز اعتبارسنجی (Validation) ---
        model.eval()
        correct_val = 0
        total_val = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                
                with autocast(enabled=(use_amp and device.type == 'cuda')):
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_val += labels.size(0)
                correct_val += (predicted == labels).sum().item()

        val_acc = 100 * correct_val / total_val
        avg_val_loss = val_loss / len(val_loader)

        # تاریخچه
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(val_acc)
        if epoch > 10 :
            if best_val_loss > avg_val_loss :
                best_val_loss = avg_val_loss
                best_val_loss_number = 0
                # نام فایل: my_model_best.pth
                save_path = f"{save_model_dir}/{save_name}/best_val_loss.pth"
                torch.save(model.state_dict(), save_path)
                '''print(f"--> New Best Model Saved! (val loss : {best_val_loss:.4f}%)")    '''           
            if best_train_loss > avg_train_loss:
                best_train_loss = avg_train_loss
                best_train_loss_number = 0
            

            # ==========================================
            # بخش جدید: ذخیره بهترین مدل (Best Model)
            # ==========================================
            if val_acc > best_acc:
                best_acc = val_acc
                best_acc_number = 0
                # نام فایل: my_model_best.pth
                save_path = f"{save_model_dir}/{save_name}/best.pth"
                torch.save(model.state_dict(), save_path)
                '''print(f"--> New Best Model Saved! (Acc: {best_acc:.2f}%)")'''
            best_acc_number  += 1
            best_train_loss_number += 1
            best_val_loss_number += 1

            

            # brake train Early Stopping
            '''
            print(f"\nbasetn : Train Loss: {best_train_loss_number:5}  | Val Loss: {best_val_loss_number:5}   |Val Acc: {best_acc_number:3}")
            print(f'baset  : Train Loss: {best_train_loss:.4f} | Val Loss: {best_val_loss:.4f}  |Val Acc: {best_acc:.2f}% ')
        print(f"Summary: Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}  |Val Acc: {val_acc:.2f}% ")'''
        # brake train Early Stopping
        if best_val_loss_number > 30 : 
            if avg_train_loss  <  avg_val_loss * 0.8 or best_train_loss_number == 50 :
                print(f'in Early stopping number : {n_early_stopping}')
                if n_early_stopping > 10 :
                    print('Early stopping')
                    return model, history
                else : 
                    n_early_stopping += 1
            
            else: 
                n_early_stopping = 0 
    
    return model, history