import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
class ResNetBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(ResNetBlock, self).__init__()
        self.name = "ResNetBlock"
        # در مقاله اصلی Wang et al.، در هر بلاک از 3 کانولوشن با کرنل‌های 8، 5 و 3 استفاده می‌شود
        # برای حفظ طول سیگنال (padding='same') محاسبه شده است
        
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size=8, padding='same')
        self.bn1 = nn.BatchNorm1d(out_channels)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=5, padding='same')
        self.bn2 = nn.BatchNorm1d(out_channels)
        
        self.conv3 = nn.Conv1d(out_channels, out_channels, kernel_size=3, padding='same')
        self.bn3 = nn.BatchNorm1d(out_channels)
        
        # اتصال میانبر (Shortcut)
        # اگر تعداد کانال ورودی و خروجی متفاوت باشد (مثلاً 64 به 128)، باید ابعاد را تطبیق دهیم
        self.shortcut = nn.Sequential()
        if in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels)
            )

        self.relu = nn.ReLU()
        self.pool= nn.MaxPool1d(2)

    def forward(self, x):
        # ذخیره ورودی برای میانبر
        residual = x
        
        # لایه اول
        out = self.relu(self.bn1(self.conv1(x)))
        
        # لایه دوم
        out = self.relu(self.bn2(self.conv2(out)))
        
        # لایه سوم
        out = self.bn3(self.conv3(out))
        
        # اضافه کردن میانبر به خروجی
        out += self.shortcut(residual)
        
        out = self.pool(out)
        # ReLU نهایی
        out = self.relu(out)
        
        return out




class ResNetWang_3layer(nn.Module):
    def __init__(self, input_channels, num_classes, irn):
        super(ResNetWang_3layer, self).__init__()
        
        # طبق مقاله: 3 بلاک اصلی با تعداد فیلترهای مشخص
        # بلاک 1: ورودی -> 64
        self.block1 = ResNetBlock(in_channels=input_channels, out_channels= 1 * irn)
        
        # بلاک 2: 64 -> 128
        self.block2 = ResNetBlock(in_channels=1 * irn, out_channels=2* irn)
        
        # بلاک 3: 128 -> 128
        self.block3 = ResNetBlock(in_channels=2* irn, out_channels=4* irn)
        

        # Global Average Pooling
        # این لایه میانگین کل طول زمانی را می‌گیرد (Time dimension را حذف می‌کند)
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # لایه کلاس‌بند نهایی
        self.fc = nn.Linear(4 * irn, num_classes)

    def forward(self, x):
        # x shape: [Batch, Input_Channels, Time_Steps]
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)


        x = self.gap(x)          # خروجی: [Batch, 128, 1]
        x = x.squeeze(-1)        # حذف بعد 1 -> [Batch, 128]
        
        x = self.fc(x)           # خروجی نهایی: [Batch, Num_Classes]
        return x
    



class ResNetWang_2layer(nn.Module):
    def __init__(self, input_channels, num_classes, irn):
        super(ResNetWang_2layer, self).__init__()
        
        # طبق مقاله: 3 بلاک اصلی با تعداد فیلترهای مشخص
        # بلاک 1: ورودی -> 64
        self.block1 = ResNetBlock(in_channels=input_channels, out_channels= 1 * irn)
        
        # بلاک 2: 64 -> 128
        self.block2 = ResNetBlock(in_channels=1 * irn, out_channels=2* irn)
        
 

        # Global Average Pooling
        # این لایه میانگین کل طول زمانی را می‌گیرد (Time dimension را حذف می‌کند)
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # لایه کلاس‌بند نهایی
        self.fc = nn.Linear(2 * irn, num_classes)

    def forward(self, x):
        # x shape: [Batch, Input_Channels, Time_Steps]
        
        x = self.block1(x)
        x = self.block2(x)


        x = self.gap(x)          # خروجی: [Batch, 128, 1]
        x = x.squeeze(-1)        # حذف بعد 1 -> [Batch, 128]
        
        x = self.fc(x)           # خروجی نهایی: [Batch, Num_Classes]
        return x
    



class ResNetWang_1layer(nn.Module):
    def __init__(self, input_channels, num_classes, irn):
        super(ResNetWang_1layer, self).__init__()
        
        # طبق مقاله: 3 بلاک اصلی با تعداد فیلترهای مشخص
        # بلاک 1: ورودی -> 64
        self.block1 = ResNetBlock(in_channels=input_channels, out_channels= 1 * irn)
        

        
 

        # Global Average Pooling
        # این لایه میانگین کل طول زمانی را می‌گیرد (Time dimension را حذف می‌کند)
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # لایه کلاس‌بند نهایی
        self.fc = nn.Linear(1 * irn, num_classes)

    def forward(self, x):
        # x shape: [Batch, Input_Channels, Time_Steps]
        
        x = self.block1(x)



        x = self.gap(x)          # خروجی: [Batch, 128, 1]
        x = x.squeeze(-1)        # حذف بعد 1 -> [Batch, 128]
        
        x = self.fc(x)           # خروجی نهایی: [Batch, Num_Classes]
        return x
    



irn = 1
class ResNetWang(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(ResNetWang, self).__init__()
        
        # طبق مقاله: 3 بلاک اصلی با تعداد فیلترهای مشخص
        # بلاک 1: ورودی -> 64
        self.block1 = ResNetBlock(in_channels=input_channels, out_channels=64 * irn)
        
        # بلاک 2: 64 -> 128
        self.block2 = ResNetBlock(in_channels=64 *irn, out_channels=128 *irn)
        
        # بلاک 3: 128 -> 128
        self.block3 = ResNetBlock(in_channels=128*irn, out_channels=128 * 2 *irn)
        
        self.block4 = ResNetBlock(in_channels=128 * 2 *irn, out_channels=128* 4 *irn)

        self.block5 = ResNetBlock(in_channels=128 * 4 *irn, out_channels=128* 4 *irn)
        # Global Average Pooling
        # این لایه میانگین کل طول زمانی را می‌گیرد (Time dimension را حذف می‌کند)
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # لایه کلاس‌بند نهایی
        self.fc = nn.Linear(128 * 4 *irn, num_classes)

    def forward(self, x):
        # x shape: [Batch, Input_Channels, Time_Steps]
        
        '''x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)'''
        x = checkpoint(self.block1, x, use_reentrant=False)
        x = checkpoint(self.block2, x, use_reentrant=False)
        x = checkpoint(self.block3, x, use_reentrant=False)
        x = checkpoint(self.block4, x, use_reentrant=False)
        x = checkpoint(self.block5, x, use_reentrant=False)
        x = self.gap(x)          # خروجی: [Batch, 128, 1]
        x = x.squeeze(-1)        # حذف بعد 1 -> [Batch, 128]
        
        x = self.fc(x)           # خروجی نهایی: [Batch, Num_Classes]
        return x
    




class ResNetWang_1(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(ResNetWang_1, self).__init__()
        
        # طبق مقاله: 3 بلاک اصلی با تعداد فیلترهای مشخص
        # بلاک 1: ورودی -> 64
        self.block1 = ResNetBlock(in_channels=input_channels, out_channels=4* irn)
        
        # بلاک 2: 64 -> 128
        self.block2 = ResNetBlock(in_channels=4*irn, out_channels=6*irn)
        
        # بلاک 3: 128 -> 128
        self.block3 = ResNetBlock(in_channels=6*irn, out_channels=6 *irn)
        
        self.block4 = ResNetBlock(in_channels=4*irn, out_channels=6* irn)

        self.block5 = ResNetBlock(in_channels=6*irn, out_channels=6*irn)
        # Global Average Pooling
        # این لایه میانگین کل طول زمانی را می‌گیرد (Time dimension را حذف می‌کند)
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # لایه کلاس‌بند نهایی
        self.fc = nn.Linear(6*irn, num_classes)

    def forward(self, x):
        # x shape: [Batch, Input_Channels, Time_Steps]
        
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        #x = self.block4(x)
        #x = self.block5(x)
        '''x = checkpoint(self.block1, x, use_reentrant=False)
        x = checkpoint(self.block2, x, use_reentrant=False)
        x = checkpoint(self.block3, x, use_reentrant=False)
        x = checkpoint(self.block4, x, use_reentrant=False)
        x = checkpoint(self.block5, x, use_reentrant=False)'''
        x = self.gap(x)          # خروجی: [Batch, 128, 1]
        x = x.squeeze(-1)        # حذف بعد 1 -> [Batch, 128]
        
        x = self.fc(x)           # خروجی نهایی: [Batch, Num_Classes]
        return x


class ResNetWang_2(nn.Module):
    def __init__(self, input_channels, num_classes):
        super(ResNetWang_2, self).__init__()
        
        # طبق مقاله: 3 بلاک اصلی با تعداد فیلترهای مشخص
        # بلاک 1: ورودی -> 64
        self.block1 = ResNetBlock(in_channels=input_channels, out_channels=3* irn)
        
        # بلاک 2: 64 -> 128
        self.block2 = ResNetBlock(in_channels=1*irn, out_channels=2*irn)
        
        # بلاک 3: 128 -> 128
        self.block3 = ResNetBlock(in_channels=2*irn, out_channels=3*irn)
        

        # Global Average Pooling
        # این لایه میانگین کل طول زمانی را می‌گیرد (Time dimension را حذف می‌کند)
        self.gap = nn.AdaptiveAvgPool1d(1)
        
        # لایه کلاس‌بند نهایی
        self.fc = nn.Linear(3*irn, num_classes)

    def forward(self, x):
        # x shape: [Batch, Input_Channels, Time_Steps]
        
        x = self.block1(x)
        #x = self.block2(x)
        #x = self.block3(x)
       
        '''x = checkpoint(self.block1, x, use_reentrant=False)
        x = checkpoint(self.block2, x, use_reentrant=False)
        x = checkpoint(self.block3, x, use_reentrant=False)
        x = checkpoint(self.block4, x, use_reentrant=False)
        x = checkpoint(self.block5, x, use_reentrant=False)'''
        x = self.gap(x)          # خروجی: [Batch, 128, 1]
        x = x.squeeze(-1)        # حذف بعد 1 -> [Batch, 128]
        
        x = self.fc(x)           # خروجی نهایی: [Batch, Num_Classes]
        return x

# --------------------------------------------------
# تست مدل با یک مثال
# --------------------------------------------------
if __name__ == "__main__":
    # فرض: بچ سایز 16، 1 کانال ورودی (مثلا ECG)، طول سیگنال 500
    dummy_input = torch.randn(16, 1, 500)
    
    # مدل برای 2 کلاس (سالم/بیمار)
    model = ResNetWang(input_channels=1, num_classes=2)
    
    output = model(dummy_input)
    
    print("Architecture Configuration based on Wang et al.:")
    print("- 3 Residual Blocks")
    print("- Filters: 64 -> 128 -> 128")
    print("- No intermediate Pooling")
    print(f"\nInput Shape: {dummy_input.shape}")
    print(f"Output Shape: {output.shape}")