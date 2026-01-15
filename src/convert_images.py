import os
from PIL import Image
from tqdm import tqdm

DATA_DIR = '../data/adverserial/dataset'
VALID_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'} # We will convert these. AVIF might need special handling.
# Pillow > 9.1.0 supports AVIF if libavif is installed. We'll try.

def convert_to_jpg(root_dir):
    print(f"Scanning {root_dir}...")
    files_to_convert = []
    
    for root, dirs, files in os.walk(root_dir):
        for file in files:
            ext = os.path.splitext(file)[1].lower()
            if ext != '.jpg' and ext != '.jpeg':
                 files_to_convert.append(os.path.join(root, file))

    print(f"Found {len(files_to_convert)} files to convert to JPG.")
    
    success_count = 0
    error_count = 0
    
    for file_path in tqdm(files_to_convert):
        try:
            # Open image
            with Image.open(file_path) as img:
                # Convert to RGB (handle PNG alpha, etc)
                rgb_img = img.convert('RGB')
                
                # New path
                base_name = os.path.splitext(file_path)[0]
                new_path = base_name + ".jpg"
                
                # Save as JPG
                rgb_img.save(new_path, "JPEG", quality=90)
            
            # Remove original if successful and it's not the same file
            if new_path != file_path:
                os.remove(file_path)
                success_count += 1
                
        except Exception as e:
            print(f"Error converting {file_path}: {e}")
            error_count += 1

    print(f"Conversion complete. Success: {success_count}, Errors: {error_count}")

if __name__ == "__main__":
    convert_to_jpg(DATA_DIR)
