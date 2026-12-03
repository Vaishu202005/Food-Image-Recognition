import os
import subprocess
import sys

if __name__ == "__main__":
    project_dir = os.path.dirname(os.path.abspath(__file__))
    app_file = os.path.join(project_dir, "app.py")
    python_bin = sys.executable
    
    cmd = [python_bin, "-m", "streamlit", "run", app_file]
    print(f"🚀 Starting Food Recognition App...")
    subprocess.run(cmd)
