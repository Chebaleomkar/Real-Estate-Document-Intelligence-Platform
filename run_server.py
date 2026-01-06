"""
Run the FastAPI server

Usage:
    python run_server.py
    
Or directly with uvicorn:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

import uvicorn

if __name__ == "__main__":
    print("\n🚀 Starting Real Estate Document Intelligence API Server...")
    print("=" * 60)
    
    uvicorn.run(
        "backend.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,  # Auto-reload on code changes
        log_level="info"
    )
