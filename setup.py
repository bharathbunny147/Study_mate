"""
Setup script for StudyMate.
Helps users install dependencies and configure the environment.
"""

import os
import sys
import subprocess
import shutil

def check_python_version():
    """Check if Python version is compatible."""
    version = sys.version_info
    if version.major < 3 or (version.major == 3 and version.minor < 8):
        print("❌ Python 3.8 or higher is required")
        print(f"   Current version: {version.major}.{version.minor}.{version.micro}")
        return False
    
    print(f"✅ Python version: {version.major}.{version.minor}.{version.micro}")
    return True

def install_dependencies():
    """Install required dependencies."""
    print("\n📦 Installing dependencies...")
    
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
        print("✅ Dependencies installed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Failed to install dependencies: {e}")
        return False

def setup_environment():
    """Set up environment file."""
    print("\n🔧 Setting up environment...")
    
    env_file = ".env"
    env_example = "env_example.txt"
    
    if os.path.exists(env_file):
        print(f"✅ Environment file {env_file} already exists")
        return True
    
    if os.path.exists(env_example):
        try:
            shutil.copy(env_example, env_file)
            print(f"✅ Created {env_file} from {env_example}")
            print(f"   Please edit {env_file} with your IBM Watsonx credentials")
            return True
        except Exception as e:
            print(f"❌ Failed to create environment file: {e}")
            return False
    else:
        print(f"❌ {env_example} not found")
        return False

def check_environment():
    """Check if environment is properly configured."""
    print("\n🔍 Checking environment configuration...")
    
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv('WATSONX_API_KEY')
    project_id = os.getenv('WATSONX_PROJECT_ID')
    
    if api_key and project_id:
        print("✅ Watsonx API credentials found")
        return True
    else:
        print("❌ Watsonx API credentials not configured")
        print("   Please edit .env file with your credentials")
        return False

def run_test():
    """Run system test."""
    print("\n🧪 Running system test...")
    
    try:
        subprocess.check_call([sys.executable, "test_system.py"])
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ System test failed: {e}")
        return False

def main():
    """Main setup function."""
    print("🚀 StudyMate Setup")
    print("=" * 50)
    
    # Check Python version
    if not check_python_version():
        return
    
    # Install dependencies
    if not install_dependencies():
        return
    
    # Setup environment
    if not setup_environment():
        return
    
    # Check environment
    env_ok = check_environment()
    
    # Run test
    if not run_test():
        return
    
    print("\n" + "=" * 50)
    print("🎉 Setup completed successfully!")
    
    if env_ok:
        print("\n✅ Ready to run StudyMate!")
        print("   Run: streamlit run app.py")
    else:
        print("\n⚠️  Setup complete, but Watsonx API not configured")
        print("   1. Edit .env file with your IBM Watsonx credentials")
        print("   2. Run: streamlit run app.py")

if __name__ == "__main__":
    main()
