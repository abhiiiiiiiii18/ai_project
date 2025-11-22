import os
import urllib.request
from pathlib import Path

def download_sample_video():

    sample_videos = {
        'sample1': {
            'url': 'https://sample-videos.com/video123/mp4/720/big_buck_bunny_720p_1mb.mp4',
            'filename': 'sample_dashcam.mp4',
            'description': 'Sample video for testing'
        }
    }
    
    output_dir = Path('examples/sample_videos')
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Sample Video Downloader")
    print("=" * 60)
    print("\nNote: This script provides example code for downloading test videos.")
    print("You'll need to provide your own dashcam video URLs or use local files.")
    print("\nAlternatively, you can:")
    print("1. Use your own dashcam videos")
    print("2. Search for 'dashcam footage' on YouTube (with appropriate licenses)")
    print("3. Use free stock video sites like Pexels or Pixabay")
    print("\nPopular sources for dashcam test videos:")
    print("  - Pexels: https://www.pexels.com/search/videos/dashcam/")
    print("  - Pixabay: https://pixabay.com/videos/search/dashcam/")
    print("  - YouTube (Creative Commons): Search with filter 'Creative Commons'")
    
    print("\n" + "=" * 60)

    """
    for video_id, info in sample_videos.items():
        output_path = output_dir / info['filename']
        
        if output_path.exists():
            print(f"✓ {info['filename']} already exists")
            continue
        
        print(f"\nDownloading {info['description']}...")
        print(f"URL: {info['url']}")
        
        try:
            urllib.request.urlretrieve(info['url'], output_path)
            print(f"✓ Downloaded to: {output_path}")
        except Exception as e:
            print(f"✗ Error downloading: {e}")
    """

if __name__ == "__main__":
    download_sample_video()
