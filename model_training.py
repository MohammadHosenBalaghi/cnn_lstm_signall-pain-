
from read_dataset import create_data
from functon import k_fold, SignalDataset, train_model
from base_modeles.Resnet import ResNetWang, ResNetWang_1 ,  ResNetWang_2
from torch.utils.data import DataLoader
import os 
from torchinfo import summary
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import time
import numpy as np
import inspect
import json

# بر اساس تحلیل قبلی شما:
# 6 کلاس داشتید (0 تا 5)
# 1 کانال ورودی داشتید (داده تک سیگنال)



'''
LIST_COLUMNS = [
    'Seconds', 'Bvp', 'Eda_E4', 'Tmp', 'Ibi', 'Hr', 'Resp', 
    'Eda_RB', 'Ecg', 'Emg', 'Heater [C]', 'COVAS', 'Heater_cleaned'
]
'''

def train_ing_model(
        save_name ,
        classes_model ,
        irn,
        persion_val ,
        signales,
        batch_size ,
        label_col = 'Heater_cleaned',
        windowsize= 8,
        z_score_normalization = True,
        fs = 256,
        save_model_dir = '/mnt/d/code/pain/cnn_lstm_signall-pain-/history',
        num_epochs = 10000 ,    # تعداد دفعات آموزش کل دیتاست
        learning_rate = 0.01    # نرخ یادگیری

 ):
    



    # ۱. گرفتن فریم فعلی
    frame = inspect.currentframe()
    
    # ۲. استخراج اطلاعات آرگومان‌ها از فریم
    args, _ , keywords, values = inspect.getargvalues(frame)
    
    
    
    # ۴. ساخت یک دیکشنری تمیز فقط از ورودی‌ها (برای ذخیره سازی)
    input_dict = {key: values[key] for key in args}
    # اگر **kwargs هم دارید (مثل تنظیمات اضافی)، آن‌ها را هم اضافه کنید
    if keywords:
        input_dict.update(values[keywords])
    # ۴. تبدیل نهایی به رشته مرتب (String)
    clean_dict = {k: str(v) for k, v in input_dict.items()}
    # indent=4 باعث می‌شود خوانا و تو-رفته باشد
    parmeres = json.dumps(clean_dict, indent=4, ensure_ascii=False)




    all_data, all_label = create_data( signales = signales,
                                    label_col = label_col ,
                                    windowsize = windowsize,
                                    z_score_normalization = z_score_normalization)

    # create train test data 
    
    x_train, x_val = k_fold(all_data, persion_val)
    y_train, y_val = k_fold(all_label, persion_val)


    #  create dataset
    dataset_train = SignalDataset(x_train, y_train)
    dataset_val = SignalDataset(x_val, y_val)

    # dataloader


    train_loader = DataLoader(dataset=dataset_train, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset=dataset_val, batch_size=batch_size, shuffle=False)

        

    # cpu / gpu 
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print(f"Device configuration: {device}")
    if device.type == 'cuda':
        print(f"GPU Name: {torch.cuda.get_device_name(0)}")

    # ==========================================
    # 2. تعریف هایپرپارامترها
    # ==========================================

    # ==========================================
    # 3. ساخت مدل و انتقال به GPU
    # ==========================================
    # فرض بر این است که کلاس ResNetWang که قبلاً نوشتیم در دسترس است
    classes = np.unique(y_train)
    NUM_CLASSES = len(classes)
    INPUT_CHANNELS = len(signales)
    model = classes_model(input_channels=INPUT_CHANNELS, num_classes=NUM_CLASSES, irn = irn)
    # فرض می‌کنیم مدل شما ResNetWang است
    # نکته مهم: input_size را باید دقیقاً مشابه ورودی واقعی خودتان بدهید
    # اگر ورودی شما تصویر است: (Batch_Size, Channels, Height, Width)
    # اگر ورودی سیگنال است: (Batch_Size, Channels, Length)


    # مثال برای تصویر 224x224 رنگی
    input_shape = (batch_size, INPUT_CHANNELS, fs * windowsize) 
    print('summary model')
    summary(model, input_size=input_shape, device='cuda')
    # *** نکته مهم ۱: انتقال مدل به GPU ***
    model = model.to(device)

    # تعریف تابع خطا و بهینه‌ساز
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # اگر مسیر شامل پوشه است، آن پوشه را بساز

    full_save_dir = os.path.join(save_model_dir, save_name)
    os.makedirs(full_save_dir, exist_ok=True)
    save_path_last = f"{save_model_dir}/{save_name}/last.pth"
    # 3. بارگذاری وزن‌ها (State Dict)





    try:
        # اگر روی کارت گرافیک هستید:
        checkpoint = torch.load(save_path_last)
        
        # اگر می‌خواهید روی CPU اجرا کنید ولی مدل روی GPU ذخیره شده:
        # checkpoint = torch.load(model_path, map_location=torch.device('cpu'))

        # 4. انتقال وزن‌ها به مدل
        model.load_state_dict(checkpoint)
    

        # ۱. خواندن فایل
        df = pd.read_csv(f"{save_model_dir}/{save_name}/saved_history.csv")
        max_acc = df['val_acc'].max()
        min_loss_train = df['train_loss'].min()
        min_loss_val = df['val_loss'].min()
        # ۲. تبدیل به دیکشنری (پرکاربردترین حالت: لیست‌ای از دیکشنری‌ها)
        # هر سطر تبدیل به یک دیکشنری می‌شود
        history = df.to_dict(orient='list')
        print('load model and historyes.')
        print(f'best all : val_acc : {max_acc } | val_loss : {min_loss_val} | train_loss : {min_loss_train}')
        

    except :
        print('model cant load')
        print(save_path_last)
        history = None
        max_acc = 0
        min_loss_train = 100
        min_loss_val = 100



    # training model 
    model , history = train_model(
                                model, 
                                train_loader, 
                                val_loader, 
                                num_epochs, 
                                device , 
                                optimizer ,
                                criterion,
                                save_model_dir,
                                save_name ,
                                history = history,
                                best_acc = max_acc,
                                best_val_loss = min_loss_val,
                                best_train_loss = min_loss_train)

    # ==========================================
    # بخش جدید: ذخیره آخرین مدل (Last Model)
    # ==========================================


    torch.save(model.state_dict(), save_path_last)
    print(f'save last model in dir : {save_path_last}')
    df_history = pd.DataFrame(history)
    df_history.to_csv(f"{save_model_dir}/{save_name}/saved_history.csv", index=False)



    return parmeres, df_history ,classes

