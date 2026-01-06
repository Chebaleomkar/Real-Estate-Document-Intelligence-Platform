"""
Test Script for Property Extraction

Run this to verify the NLP extraction is working correctly
on the sample documents.

Usage:
    python test_extraction.py
"""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml_pipeline.ingestion.document_loader import load_document, load_documents_from_directory
from ml_pipeline.extraction.property_extractor import (
    extract_property_data,
    format_property_summary
)


def test_single_document():
    """Test extraction on a single document."""
    print("\n" + "=" * 60)
    print("TEST 1: Single Document Extraction")
    print("=" * 60)
    
    # Load first sample document
    doc_path = Path(__file__).parent.parent / "data" / "sample_documents" / "property_001_apartment_bangalore.txt"
    
    if not doc_path.exists():
        print(f"Error: Document not found at {doc_path}")
        return False
    
    doc = load_document(str(doc_path))
    
    print(f"\n📄 Loaded: {doc['file_name']}")
    print(f"   Words: {doc['word_count']}")
    
    # Extract data
    extracted = extract_property_data(doc['content'])
    
    print("\n📊 Extracted Data:")
    print("-" * 40)
    print(format_property_summary(extracted))
    
    # Verify key fields
    assert extracted['property_type'] == 'apartment', f"Expected 'apartment', got '{extracted['property_type']}'"
    assert extracted['bedrooms'] == 3, f"Expected 3 bedrooms, got {extracted['bedrooms']}"
    assert extracted['price']['value'] == 4500000, f"Expected 4500000, got {extracted['price']['value']}"
    assert extracted['location']['city'] == 'Bangalore', f"Expected Bangalore, got {extracted['location']['city']}"
    
    print("\n✅ All assertions passed!")
    return True


def test_all_documents():
    """Test extraction on all sample documents."""
    print("\n" + "=" * 60)
    print("TEST 2: All Sample Documents")
    print("=" * 60)
    
    docs_dir = Path(__file__).parent.parent / "data" / "sample_documents"
    
    if not docs_dir.exists():
        print(f"Error: Directory not found at {docs_dir}")
        return False
    
    documents = load_documents_from_directory(str(docs_dir))
    
    print(f"\nFound {len(documents)} documents")
    print("-" * 60)
    
    results = []
    
    for doc in documents:
        extracted = extract_property_data(doc['content'])
        
        result = {
            'file': doc['file_name'],
            'type': extracted['property_type'],
            'bedrooms': extracted['bedrooms'],
            'price': extracted['price'].get('display', 'N/A'),
            'city': extracted['location'].get('city', 'N/A'),
            'area': extracted['location'].get('area', 'N/A'),
            'amenities_count': len(extracted['amenities'])
        }
        results.append(result)
        
        print(f"\n📄 {doc['file_name'][:40]}...")
        print(f"   Type: {result['type']} | BHK: {result['bedrooms']} | Price: {result['price']}")
        print(f"   Location: {result['area']}, {result['city']}")
        print(f"   Amenities: {result['amenities_count']} found")
    
    print("\n" + "-" * 60)
    print(f"Processed {len(results)} documents successfully!")
    
    return True


def test_edge_cases():
    """Test extraction edge cases."""
    print("\n" + "=" * 60)
    print("TEST 3: Edge Cases")
    print("=" * 60)
    
    test_cases = [
        # Minimal text
        {
            'name': 'Minimal text',
            'text': '2 BHK flat for sale',
            'expected_type': 'apartment',
            'expected_bedrooms': 2
        },
        # Price in crores
        {
            'name': 'Price in crores',
            'text': 'Luxury villa priced at 2.5 crores in Koramangala',
            'expected_type': 'villa',
            'expected_price': 25000000
        },
        # Multiple amenities
        {
            'name': 'Multiple amenities',
            'text': 'Apartment with gym, pool, parking, security, and garden',
            'expected_amenities_min': 5
        },
        # Contact extraction
        {
            'name': 'Contact info',
            'text': 'Contact: Mr. Ravi Kumar at 9876543210 or ravi@email.com',
            'expected_phone': '9876543210',
            'expected_email': 'ravi@email.com'
        }
    ]
    
    all_passed = True
    
    for case in test_cases:
        print(f"\n🧪 {case['name']}")
        print(f"   Input: \"{case['text'][:50]}...\"")
        
        extracted = extract_property_data(case['text'])
        
        passed = True
        
        if 'expected_type' in case:
            if extracted['property_type'] != case['expected_type']:
                print(f"   ❌ Type: expected '{case['expected_type']}', got '{extracted['property_type']}'")
                passed = False
        
        if 'expected_bedrooms' in case:
            if extracted['bedrooms'] != case['expected_bedrooms']:
                print(f"   ❌ Bedrooms: expected {case['expected_bedrooms']}, got {extracted['bedrooms']}")
                passed = False
        
        if 'expected_price' in case:
            if extracted['price']['value'] != case['expected_price']:
                print(f"   ❌ Price: expected {case['expected_price']}, got {extracted['price']['value']}")
                passed = False
        
        if 'expected_amenities_min' in case:
            if len(extracted['amenities']) < case['expected_amenities_min']:
                print(f"   ❌ Amenities: expected >= {case['expected_amenities_min']}, got {len(extracted['amenities'])}")
                passed = False
        
        if 'expected_phone' in case:
            if extracted['contact']['phone'] != case['expected_phone']:
                print(f"   ❌ Phone: expected '{case['expected_phone']}', got '{extracted['contact']['phone']}'")
                passed = False
        
        if 'expected_email' in case:
            if extracted['contact']['email'] != case['expected_email']:
                print(f"   ❌ Email: expected '{case['expected_email']}', got '{extracted['contact']['email']}'")
                passed = False
        
        if passed:
            print(f"   ✅ Passed")
        else:
            all_passed = False
    
    return all_passed


def main():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("  REAL ESTATE DOCUMENT INTELLIGENCE - EXTRACTION TESTS")
    print("=" * 60)
    
    results = []
    
    # Test 1: Single document
    try:
        results.append(('Single Document', test_single_document()))
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        results.append(('Single Document', False))
    
    # Test 2: All documents
    try:
        results.append(('All Documents', test_all_documents()))
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        results.append(('All Documents', False))
    
    # Test 3: Edge cases
    try:
        results.append(('Edge Cases', test_edge_cases()))
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        results.append(('Edge Cases', False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    for name, passed in results:
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"  {name}: {status}")
    
    all_passed = all(passed for _, passed in results)
    
    if all_passed:
        print("\n🎉 All tests passed!")
    else:
        print("\n⚠️ Some tests failed. Check output above.")
    
    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
