import urllib.request
import os

def download_sample_dashcam():
    
    
    print("=" * 70)
    print("DOWNLOADING SAMPLE DASHCAM VIDEO")
    print("=" * 70)
    print()

    url = "https://test-videos.co.uk/vids/bigbuckbunny/mp4/h264/360/Big_Buck_Bunny_360_10s_1MB.mp4"
    output_file = "sample_video.mp4"
    
    print("Note: This downloads a test video for demonstration.")
    print("For real dashcam footage, please visit:")
    print("  - https://www.pexels.com/search/videos/dashcam/")
    print("  - https://pixabay.com/videos/search/dashcam/")
    print()
    
    if os.path.exists(output_file):
        print(f"✓ Sample video already exists: {output_file}")
        print(f"  Size: {os.path.getsize(output_file) / 1024:.1f} KB")
        return output_file
    
    try:
        print(f"Downloading from: {url}")
        print(f"Saving to: {output_file}")
        print()
        
        def progress_hook(count, block_size, total_size):
            percent = int(count * block_size * 100 / total_size)
            print(f"\rProgress: {percent}%", end='', flush=True)
        
        urllib.request.urlretrieve(url, output_file, progress_hook)
        print("\n")
        print(f"✓ Download complete: {output_file}")
        print(f"  Size: {os.path.getsize(output_file) / 1024:.1f} KB")
        
        return output_file
        
    except Exception as e:
        print(f"\n✗ Download failed: {e}")
        print("\nAlternative: Download manually from:")
        print("  - Pexels: https://www.pexels.com/search/videos/dashcam/")
        print("  - Pixabay: https://pixabay.com/videos/search/dashcam/")
        return None

if __name__ == "__main__":
    video_file = download_sample_dashcam()
    
    if video_file:
        print("\n" + "=" * 70)
        print("READY TO TEST!")
        print("=" * 70)
        print("\nRun the detection with:")
        print(f"  python main.py {video_file} --display")
        print("\nOr with full analysis:")
        print(f"  python main.py {video_file} --display --report --charts")
