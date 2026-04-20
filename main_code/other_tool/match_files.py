import os
import pandas as pd
import argparse

def match_files_and_filter_csv(file_dir, csv_path, output_path=None):
    """
    Match files in directory with IDs in CSV and create filtered CSV
    
    Parameters:
    file_dir (str): Directory containing files to match
    csv_path (str): Path to CSV file with ID column
    output_path (str): Path for output CSV (default: filtered_<original_name>.csv)
    """
    
    # Read CSV file
    df = pd.read_csv(csv_path)
    
    # Get list of files in directory without extensions
    file_names = set()
    for file in os.listdir(file_dir):
        file_name, _ = os.path.splitext(file)
        file_names.add(file_name)
    
    # Check which IDs have matching files
    matched_ids = []
    unmatched_ids = []
    
    for idx, row in df.iterrows():
        id_value = str(row['ID'])  # Assuming 'ID' is the column name
        if id_value in file_names:
            matched_ids.append(id_value)
        else:
            unmatched_ids.append(id_value)
    
    # Print unmatched IDs
    if unmatched_ids:
        print("The following IDs do not have matching files:")
        for uid in unmatched_ids:
            print(f"  - {uid}")
    else:
        print("All IDs have matching files.")
    
    # Confirm before creating filtered CSV
    if unmatched_ids:
        confirm = input(f"\nDo you want to create a new CSV excluding {len(unmatched_ids)} unmatched IDs? (y/n): ")
        if confirm.lower() != 'y':
            print("Operation cancelled.")
            return
    
    # Create filtered dataframe
    if unmatched_ids:
        filtered_df = df[~df['ID'].isin(unmatched_ids)]
        print(f"\nRemoved {len(unmatched_ids)} rows. New CSV will have {len(filtered_df)} rows.")
    else:
        filtered_df = df.copy()
    
    # Set output path if not provided
    if output_path is None:
        csv_dir = os.path.dirname(csv_path)
        csv_filename = os.path.basename(csv_path)
        name, ext = os.path.splitext(csv_filename)
        output_path = os.path.join(csv_dir, f"filtered_{name}{ext}")
    
    # Save filtered CSV
    filtered_df.to_csv(output_path, index=False)
    print(f"Filtered CSV saved to: {output_path}")

if __name__ == "__main__":


    file_dir = r'D:\pro\BC_RadiogenomicGAN\CNN\new_image_cgan\820_005'
    csv_path = r'D:\pro\BC_RadiogenomicGAN\CNN\new_mutation\MutationStatus_all.csv'
    output = r'D:\pro\BC_RadiogenomicGAN\CNN\mutation\MutationStatus_all_without_real.csv'
    match_files_and_filter_csv(file_dir, csv_path, output)