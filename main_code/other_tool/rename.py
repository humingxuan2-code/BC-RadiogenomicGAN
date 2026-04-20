import os
import sys

def remove_suffix_from_filenames(directory_path):
    """
    Remove suffix from filenames in the specified directory.
    Suffix is defined as everything from the first underscore (_) onwards.
    
    Args:
        directory_path (str): Path to the directory containing files
    """
    try:
        # Get list of files in the directory
        files = os.listdir(directory_path)
        # Filter out directories, keep only files
        files = [f for f in files if os.path.isfile(os.path.join(directory_path, f))]
    except FileNotFoundError:
        print(f"Error: Directory '{directory_path}' not found.")
        return
    except PermissionError:
        print(f"Error: Permission denied to access '{directory_path}'.")
        return
    
    # Process each file
    count = 0
    for filename in files:
        # Split filename and extension
        name, ext = os.path.splitext(filename)
        
        # Remove everything from first underscore onwards
        if '_' in name:
            new_name = name.split('_', 1)[0] + ext
            
            # Only rename if the new name is different
            if new_name != filename:
                old_path = os.path.join(directory_path, filename)
                new_path = os.path.join(directory_path, new_name)
                
                try:
                    os.rename(old_path, new_path)
                    print(f"Renamed: {filename} -> {new_name}")
                    count += 1
                except Exception as e:
                    print(f"Error renaming {filename}: {e}")
    
    print(f"Successfully processed {count} files.")

if __name__ == "__main__":
    remove_suffix_from_filenames(r'C:\Users\3090-5\Desktop\matched_sideview')