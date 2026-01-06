"""
Full Pipeline Demo

This script demonstrates the complete Real Estate Document Intelligence Platform:
1. Initialize the pipeline
2. Process sample documents
3. Perform semantic searches
4. Display results

Usage:
    python demo.py

Requirements:
    pip install -r requirements.txt
    python -m spacy download en_core_web_sm  (optional, for advanced NER)
"""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))


def run_demo():
    """Run the complete pipeline demo."""
    
    print("\n" + "=" * 70)
    print("  🏠 REAL ESTATE DOCUMENT INTELLIGENCE PLATFORM - DEMO")
    print("=" * 70)
    
    # ============================================
    # STEP 1: Initialize Pipeline
    # ============================================
    print("\n" + "─" * 70)
    print("  STEP 1: Initialize Pipeline")
    print("─" * 70)
    
    from ml_pipeline.pipeline import initialize_pipeline, get_property_count
    
    # Use a demo database path
    init_result = initialize_pipeline(
        db_path="./demo_chroma_db",
        collection_name="demo_properties"
    )
    
    # ============================================
    # STEP 2: Process Sample Documents
    # ============================================
    print("\n" + "─" * 70)
    print("  STEP 2: Process Sample Documents")
    print("─" * 70)
    
    from ml_pipeline.pipeline import process_documents_batch, clear_all_properties
    
    # Clear existing data for fresh demo
    clear_all_properties()
    
    # Process all sample documents
    sample_dir = project_root / "data" / "sample_documents"
    
    if not sample_dir.exists():
        print(f"Error: Sample documents not found at {sample_dir}")
        return
    
    batch_result = process_documents_batch(str(sample_dir))
    
    print(f"\n✅ Processed {batch_result['processed']} documents")
    print(f"   Total properties in database: {get_property_count()}")
    
    # ============================================
    # STEP 3: Demo Search Queries
    # ============================================
    print("\n" + "─" * 70)
    print("  STEP 3: Search Demo")
    print("─" * 70)
    
    from ml_pipeline.pipeline import search_and_display
    
    # Define demo queries
    demo_queries = [
        "3 BHK apartments in Bangalore under 50 lakhs",
        "Luxury villa with pool",
        "Affordable 2 bedroom flat for young professionals",
        "Commercial office space for rent",
        "Farmhouse or plot for investment"
    ]
    
    for query in demo_queries:
        print("\n" + "=" * 70)
        result = search_and_display(query, n_results=3)
        print(result)
        print()
    
    # ============================================
    # STEP 4: Interactive Mode
    # ============================================
    print("\n" + "─" * 70)
    print("  STEP 4: Interactive Search (type 'quit' to exit)")
    print("─" * 70)
    
    while True:
        try:
            query = input("\n🔍 Enter search query: ").strip()
            
            if query.lower() in ['quit', 'exit', 'q']:
                print("\nGoodbye! 👋")
                break
            
            if not query:
                print("Please enter a query.")
                continue
            
            result = search_and_display(query, n_results=5)
            print(result)
            
        except KeyboardInterrupt:
            print("\n\nGoodbye! 👋")
            break
        except Exception as e:
            print(f"Error: {e}")


def quick_extract_demo():
    """Quick demo of just the extraction without embeddings."""
    
    print("\n" + "=" * 70)
    print("  🔬 QUICK EXTRACTION DEMO (No ML model required)")
    print("=" * 70)
    
    from ml_pipeline.extraction.property_extractor import (
        extract_property_data,
        format_property_summary
    )
    
    sample_text = """
    Beautiful 3 BHK apartment in Whitefield, Bangalore.
    Located near metro, 1500 sq ft, ₹45 lakhs.
    Modern amenities: gym, pool, parking.
    Contact: Rahul Sharma - 9876543210
    """
    
    print("\n📄 INPUT TEXT:")
    print("─" * 50)
    print(sample_text)
    
    print("\n📊 EXTRACTED DATA:")
    print("─" * 50)
    
    extracted = extract_property_data(sample_text)
    summary = format_property_summary(extracted)
    print(summary)
    
    print("\n📋 FULL JSON OUTPUT:")
    print("─" * 50)
    
    import json
    print(json.dumps(extracted, indent=2, default=str))
    
    print("\n✅ Extraction demo complete!")


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Real Estate Document Intelligence Demo")
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Run quick extraction demo (no ML model required)"
    )
    
    args = parser.parse_args()
    
    if args.quick:
        quick_extract_demo()
    else:
        print("\n⚠️  Full demo requires sentence-transformers and chromadb.")
        print("   Run with --quick for extraction-only demo.")
        print("\n   Installing dependencies...")
        print("   pip install sentence-transformers chromadb\n")
        
        try:
            run_demo()
        except ImportError as e:
            print(f"\n❌ Missing dependency: {e}")
            print("\n   Try running: pip install sentence-transformers chromadb")
            print("   Or run: python demo.py --quick")
