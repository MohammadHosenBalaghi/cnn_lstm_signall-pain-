from model_training import train_ing_model
from base_modeles.Resnet import ResNetWang_1layer,ResNetWang_2layer,ResNetWang_2layer
import csv
import os
import uuid
import pandas as pd
def training_all_moadeles(
        list_persiones,
        list_signales,
        lsit_classes_modeles,
        batch_size,
        list_irn,
        hisroy_data_all_modeles = "training_log.csv",
        label_col = 'Heater_cleaned'
        
):  
    folder_path = os.path.dirname(hisroy_data_all_modeles)

    os.makedirs(folder_path, exist_ok=True)
    if not os.path.exists(hisroy_data_all_modeles):
        with open(hisroy_data_all_modeles, mode='w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['id_model', 'acc_val', 'acc_train','loss_val', 'loss_train','signales', 
                            'persion_val','labelse', 'classes_labeles' ,'parametrs'])
    for irn in list_irn :    
        for signales in list_signales:
            for classes_model in lsit_classes_modeles:
                id_model = str(uuid.uuid4())
                for persion_val in list_persiones:
                    save_name = f'{id_model}/{persion_val}'
                    parametrs , df_history ,classes_labeles= train_ing_model(
                            save_name ,
                            classes_model ,
                            irn,
                            persion_val ,
                            signales,
                            batch_size ,
                            label_col = label_col,
                            windowsize= 8,
                            z_score_normalization = True,
                            fs = 256,
                            save_model_dir = '/mnt/d/code/pain/cnn_lstm_signall-pain-/history',
                            num_epochs = 10000 ,    
                            learning_rate = 0.001  )
                    
                    acc_val = df_history['val_acc'].max()
                    acc_train = df_history['train_acc'].max()
                    loss_val = df_history['val_loss'].min()
                    loss_train = df_history['train_loss'].min()
                    # ۳. باز کردن فایل در حالت 'a' (Append)
                    with open(hisroy_data_all_modeles, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        # نوشتن داده‌ها
                        writer.writerow([id_model, acc_val, acc_train,loss_val, loss_train,signales, 
                                persion_val,label_col, classes_labeles ,parametrs])



list_signales = [ ['Ecg'], ['Eda_RB'],['Eda_E4'],['Tmp'], ['Ibi'], ['Hr'], ['Resp'], 
                    ['Emg'],['Bvp']
                ]


lsit_classes_modeles = [ResNetWang_1layer,ResNetWang_2layer,ResNetWang_2layer]

training_all_moadeles(
        list_persiones = range(52),
        list_signales = list_signales,
        lsit_classes_modeles = lsit_classes_modeles,
        batch_size = 256 * 16,
        list_irn = [2],
        hisroy_data_all_modeles = "/mnt/d/code/pain/cnn_lstm_signall-pain-/resultes/training_log.csv",
        label_col = 'Heater_cleaned'
        
)