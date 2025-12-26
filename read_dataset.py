import pandas as pd
import numpy as np
import os
from tqdm import tqdm
# --- Configuration ---
PATH_FILE = '/home/hosein/windows/d/dataset/Physiological_Signals/pain/pain/PainMonit/PMHDB/raw-data/'

# Define all available columns in the CSV
LIST_COLUMNS = [
    'Seconds', 'Bvp', 'Eda_E4', 'Tmp', 'Ibi', 'Hr', 'Resp', 
    'Eda_RB', 'Ecg', 'Emg', 'Heater [C]', 'COVAS', 'Heater_cleaned'
]

def find_edges_optimized(data, threshold=0):
    """
    Vectorized function to find rising and falling edges.
    
    Args:
        data: Input signal (array-like).
        threshold: Threshold value (default 0).
        
    Returns:
        h_up: Indices of rising edges.
        h_down: Indices of falling edges.
    """
    data = np.asarray(data)
    
    # Calculate difference between consecutive elements
    diffs = np.diff(data)
    
    # Find Rising Edges: where diff > threshold
    # +1 adjusts index because diff array is 1 element shorter
    h_up = np.flatnonzero(diffs > threshold) + 1
    
    # Find Falling Edges: where diff <= threshold and diff != 0
    h_down = np.flatnonzero((diffs <= threshold) & (diffs != 0)) + 1
    
    return h_up, h_down

def create_window(df, signal_cols, label_col, window_size, start_indices, fs):
    """
    Slices windows for multiple signals simultaneously using vectorization.
    
    Returns:
        X: 3D Array (Samples, TimeSteps, Features)
        y: 1D Array (Labels)
    """
    # 1. Convert signals to 2D matrix (Time, Features)
    data_matrix = df[signal_cols].to_numpy(dtype='float32')
    
    # Convert label column to array
    label_array = df[label_col].to_numpy(dtype='float32')

    # 2. Calculate window length in samples
    L = int(window_size * fs)
    
    # 3. Ensure start indices are numpy integers
    starts = np.array(start_indices, dtype=int)
    
    # 4. Filter indices that would cause out-of-bounds errors
    valid_mask = (starts + L) <= len(data_matrix)
    starts = starts[valid_mask]
    
    if len(starts) == 0:
        return np.array([]), np.array([])

    # 5. Create Index Matrix (Broadcasting)
    # Result shape: (Number of Windows, Window Length)
    indices = starts[:, None] + np.arange(L)
    
    # 6. Extract Data (Fancy Indexing)
    # Result X shape: (N_Windows, Window_Len, N_Signals)
    X = data_matrix[indices]
    
    # 7. Extract Labels
    # Taking the max label in the window (common for pain detection)
    y_raw = label_array[indices]
    y = np.max(y_raw, axis=1) 
    
    return X, y

def create_data(signales, 
                label_col, 
                windowsize, 
                trigger_col='Heater_cleaned', # Added flexibility for trigger column
                path_file=PATH_FILE,
                number_person_read=52,
                number_data_class_0=8,
                fs=256, 
                z_score_normalization=False
                ):
    """
    Main function to load, process, normalize, and segment data.
    """
    
    # Lists to store batches of data
    batch_data_list = []
    batch_labels_list = []
    
    EPSILON = 1e-8 

    # Determine which columns to actually read to save memory
    # We need signals, the label, and the trigger column.
    cols_to_read = list(set(signales + [label_col, trigger_col]))
    
    # Ensure cols_to_read are actually in LIST_COLUMNS to avoid errors
    cols_to_read = [c for c in cols_to_read if c in LIST_COLUMNS]
    pbar = tqdm(range(number_person_read), desc="Processing", unit="subj")
    for i in pbar:
        person_id = f"{i+1:02d}"
        #print(f'Processing subject: {person_id}')
        
        file_path = os.path.join(path_file, f'S_{person_id}-synchronised-data.csv')

        if not os.path.exists(file_path):
            #print(f"  > File not found: {file_path}")
            continue

        # 1. Read Data
        try:
            df = pd.read_csv(
                file_path,
                sep=';',
                decimal=',',  
                usecols=cols_to_read, 
                dtype={col: 'float32' for col in cols_to_read}, 
                skipinitialspace=True,
                engine='c',
                low_memory=False
            )
        except ValueError as e:
            print(f"  > Error reading columns: {e}")
            continue

        if df.empty:
            continue

        # 2. Find Edges (Trigger Events)
        if trigger_col in df.columns:
            h_up, h_down = find_edges_optimized(df[trigger_col])
            #print(f"  > Found {len(h_up)} Up-edges, {len(h_down)} Down-edges")
        else:
            print(f"  > Trigger column {trigger_col} missing.")
            continue

        # 3. Normalization (Z-Score)
        # CRITICAL: Only normalize the signals, NOT the label or trigger!
        if z_score_normalization:
            # Filter to ensure we only normalize columns that exist in the DF
            norm_cols = [c for c in signales if c in df.columns]
            
            means = df[norm_cols].mean()
            stds = df[norm_cols].std()
            
            # Print stats for debugging (optional)
            # print(f"--- Stats for {person_id} ---")
            # print(pd.DataFrame({'Mean': means, 'Std': stds}).T)

            df[norm_cols] = (df[norm_cols] - means) / (stds + EPSILON)

        # 4. Class Balancing / Selection
        # Select random samples from class 0 (falling edges)
        if len(h_down) >= number_data_class_0:
            h_down_selected = np.random.choice(h_down, size=number_data_class_0, replace=False)
        else:
            # If not enough data, take what is available
            h_down_selected = h_down

        # 5. Concatenate and Sort Indices
        h = np.concatenate((h_up, h_down_selected))
        h.sort()
        
        if len(h) == 0:
            continue
            
        # 6. Create Windows
        window_data, label_data = create_window(df, signales, label_col, windowsize, h, fs)
        if label_col  == 'Heater_cleaned':
            unique_vals, label_data = np.unique(label_data, return_inverse=True)
        
        if len(window_data) > 0:
            batch_data_list.append(window_data)
            batch_labels_list.append(label_data)

 
        
    return batch_data_list, batch_labels_list

