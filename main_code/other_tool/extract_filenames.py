import os
import csv
import sys

def extract_filenames_to_csv(directory_path, output_csv):
    """
    Extract filenames from a directory and save them to a CSV file with 'ID' as column name
    
    Args:
        directory_path (str): Path to the directory containing files
        output_csv (str): Path to the output CSV file
    """
    # Get list of files in the directory
    try:
        files = os.listdir(directory_path)
        # Filter out directories, keep only files
        files = [f for f in files if os.path.isfile(os.path.join(directory_path, f))]
    except FileNotFoundError:
        print(f"Error: Directory '{directory_path}' not found.")
        return
    except PermissionError:
        print(f"Error: Permission denied to access '{directory_path}'.")
        return
    
    # Write filenames to CSV with 'ID' as column header
    try:
        with open(output_csv, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['ID'])  # Column header
            for filename in files:
                writer.writerow([filename])
        print(f"Successfully extracted {len(files)} filenames to {output_csv}")
    except Exception as e:
        print(f"Error writing to CSV file: {e}")

if __name__ == "__main__":
    directory_path = r'D:\pro\BC_RadiogenomicGAN\rmi_data\minmax'
    output_csv = r'D:\pro\new_npy.csv'
    extract_filenames_to_csv(directory_path, output_csv)