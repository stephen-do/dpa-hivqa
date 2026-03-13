import os
import matplotlib.pyplot as plt
import numpy as np
import glob
from pathlib import Path
import csv

def exponential_smoothing(values, alpha=0.6):
    """Apply exponential smoothing with smoothing factor alpha"""
    if len(values) == 0:
        return np.array([])
    
    smoothed = np.zeros(len(values))
    smoothed[0] = values[0]
    
    for i in range(1, len(values)):
        smoothed[i] = alpha * values[i] + (1 - alpha) * smoothed[i-1]
    
    return smoothed

def read_csv_simple(file_path):
    """Read CSV file without pandas to avoid compatibility issues"""
    data = {'Step': [], 'Value': [], 'Wall time': []}
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                if 'Step' in row and 'Value' in row:
                    data['Step'].append(int(float(row['Step'])))
                    data['Value'].append(float(row['Value']))
                    if 'Wall time' in row:
                        data['Wall time'].append(float(row['Wall time']))
        
        # Convert to numpy arrays
        for key in data:
            data[key] = np.array(data[key])
        
        return data
    except Exception as e:
        print(f"Error reading {file_path}: {e}")
        return None

def find_dpa_hivqa_files(loss_dir="loss"):
    """Find DPA-HiVQA train and validation loss files"""
    csv_files = glob.glob(os.path.join(loss_dir, "*.csv"))
    
    train_files = []
    val_files = []
    
    for file_path in csv_files:
        file_name = Path(file_path).stem.lower()
        # Look for train/validation indicators in filename
        if any(keyword in file_name for keyword in ['dpa_hivqa', 'dpa-hivqa', 'dpahivqa']):
            if any(keyword in file_name for keyword in ['train', 'training']):
                train_files.append(file_path)
            elif any(keyword in file_name for keyword in ['val', 'valid', 'validation']):
                val_files.append(file_path)
            else:
                # If no clear indicator, try to guess from content or ask user
                train_files.append(file_path)
    
    return train_files, val_files

def plot_dpa_hivqa_loss(loss_dir="loss", smooth_factor=0.6, figsize=(12, 8)):
    """
    Plot DPA-HiVQA train and validation loss curves
    
    Args:
        loss_dir: Directory containing CSV loss files
        smooth_factor: Smoothing factor for exponential smoothing
        figsize: Figure size tuple
    """
    
    # Check if loss directory exists
    if not os.path.exists(loss_dir):
        print(f"Error: Directory '{loss_dir}' not found!")
        return
    
    # Find DPA-HiVQA files
    train_files, val_files = find_dpa_hivqa_files(loss_dir)
    
    if not train_files and not val_files:
        print("No DPA-HiVQA files found! Looking for any CSV files...")
        csv_files = glob.glob(os.path.join(loss_dir, "*.csv"))
        print(f"Available files: {[Path(f).stem for f in csv_files]}")
        print("Please rename your files to include 'dpa_hivqa' and 'train'/'val' keywords")
        return
    
    plt.figure(figsize=figsize)
    
    # Colors for train/val
    train_color = '#2E86AB'  # Blue
    val_color = '#A23B72'    # Purple/Pink
    
    # Plot training loss
    if train_files:
        for train_file in train_files:
            data = read_csv_simple(train_file)
            if data is None or len(data['Step']) == 0:
                continue
            
            original_loss = data['Value']
            smoothed_loss = exponential_smoothing(original_loss, alpha=smooth_factor)
            
            file_name = Path(train_file).stem
            
            plt.plot(data['Step'], original_loss, alpha=0.3, color=train_color, linewidth=0.8)
            plt.plot(data['Step'], smoothed_loss, label=f'Training Loss', 
                    color=train_color, linewidth=2.5)
            
            print(f"Training: {train_file}")
            print(f"  - Points: {len(data['Step']):,}")
            print(f"  - Final loss: {smoothed_loss[-1]:.4f}")
            print(f"  - Min loss: {smoothed_loss.min():.4f}")
    
    # Plot validation loss  
    if val_files:
        for val_file in val_files:
            data = read_csv_simple(val_file)
            if data is None or len(data['Step']) == 0:
                continue
            
            original_loss = data['Value']
            smoothed_loss = exponential_smoothing(original_loss, alpha=smooth_factor)
            
            file_name = Path(val_file).stem
            
            plt.plot(data['Step'], original_loss, alpha=0.3, color=val_color, linewidth=0.8)
            plt.plot(data['Step'], smoothed_loss, label=f'Validation Loss', 
                    color=val_color, linewidth=2.5, linestyle='--')
            
            print(f"Validation: {val_file}")
            print(f"  - Points: {len(data['Step']):,}")
            print(f"  - Final loss: {smoothed_loss[-1]:.4f}")
            print(f"  - Min loss: {smoothed_loss.min():.4f}")
    
    # Customize plot
    plt.xlabel('Training Steps', fontsize=12)
    plt.ylabel('Loss Value', fontsize=12)
    plt.title('DPA-HiVQA Training & Validation Loss', fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    
    # Add text box with smoothing info
    textstr = f'Smoothing: α={smooth_factor}'
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.5)
    plt.text(0.02, 0.98, textstr, transform=plt.gca().transAxes, fontsize=10,
            verticalalignment='top', bbox=props)
    
    plt.tight_layout()
    
    # Save plot
    output_file = "dpa_hivqa_loss_curves.png"
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"\nPlot saved as: {output_file}")
    
    plt.show()

def main():
    """Main function to visualize DPA-HiVQA losses"""
    print("DPA-HiVQA Loss Visualization")
    print("="*50)
    
    # First, try to auto-detect files
    plot_dpa_hivqa_loss(
        loss_dir="loss",
        smooth_factor=0.6,
        figsize=(12, 8)
    )
    
    # Provide file naming guidance
    print("\n" + "="*50)
    print("FILE NAMING GUIDE:")
    print("For best results, name your files like:")
    print("  - dpa_hivqa_train_loss.csv")
    print("  - dpa_hivqa_val_loss.csv")
    print("  - dpa-hivqa-training.csv") 
    print("  - dpa_hivqa_validation_loss.csv")
    print("="*50)

if __name__ == "__main__":
    main()