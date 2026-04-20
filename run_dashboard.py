#!/usr/bin/env python3
"""
Launcher for the Obesity Level Predictor Dashboard
"""

import subprocess
import sys
import os

def main():
    print("🏥 Obesity Level Predictor Dashboard")
    print("=" * 50)
    print("🚀 Starting the dashboard...")
    print("📱 The app will open in your web browser")
    print("🔗 URL: http://localhost:8501")
    print("\n💡 Tips:")
    print("   - Fill in all the input fields")
    print("   - Click 'Predict Obesity Level' to see results")
    print("   - Press Ctrl+C to stop the application\n")
    
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", "obesity_dashboard.py"], check=True)
    except KeyboardInterrupt:
        print("\n👋 Dashboard stopped. Goodbye!")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Error: {e}")
        print("\n🔧 Troubleshooting:")
        print("   1. Make sure Streamlit is installed: pip install streamlit")
        print("   2. Check that obesity_dashboard.py exists in the current directory")
        print("   3. Ensure all dependencies are installed: pip install -r requirements.txt")
    except FileNotFoundError:
        print("\n❌ Error: Streamlit not found!")
        print("   Please install Streamlit: pip install streamlit")

if __name__ == "__main__":
    main()

