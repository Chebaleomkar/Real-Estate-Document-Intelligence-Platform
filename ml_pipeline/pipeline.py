"""
Property Intelligence Pipeline

Main orchestration module that provides a simple interface to:
1. Ingest property documents
2. Extract structured data
3. Generate embeddings
4. Store in vector database
5. Search and retrieve properties

This is the primary interface for the Real Estate Document Intelligence Platform.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import uuid


# ============================================
# PIPELINE STATE
# ============================================

# Global state for the pipeline (in production, use dependency injection)
_pipeline_state = {
    'initialized': False,
    'client': None,
    'collection': None,
    'model': None,
    'db_path': './chroma_db',
}


def initialize_pipeline(
    db_path: str = "./chroma_db",
    collection_name: str = "properties",
    model_name: str = "all-MiniLM-L6-v2"
) -> Dict[str, Any]:
    """
    Initialize the property intelligence pipeline.
    
    This must be called before using other pipeline functions.
    
    Args:
        db_path: Path to store the vector database
        collection_name: Name of the property collection
        model_name: Sentence transformer model name
        
    Returns:
        Dictionary with initialization status
    """
    global _pipeline_state
    
    from .embeddings.vector_store import get_chroma_client, get_or_create_collection
    from .embeddings.embedding_generator import get_embedding_model
    
    print("=" * 60)
    print("Initializing Real Estate Document Intelligence Pipeline")
    print("=" * 60)
    
    # Initialize vector store
    print("\n1. Initializing vector store...")
    client = get_chroma_client(db_path)
    collection = get_or_create_collection(client, collection_name)
    
    # Load embedding model
    print("\n2. Loading embedding model...")
    model = get_embedding_model(model_name)
    
    # Update state
    _pipeline_state['initialized'] = True
    _pipeline_state['client'] = client
    _pipeline_state['collection'] = collection
    _pipeline_state['model'] = model
    _pipeline_state['db_path'] = db_path
    
    property_count = collection.count()
    
    print("\n" + "=" * 60)
    print("Pipeline initialized successfully!")
    print(f"  - Database: {db_path}")
    print(f"  - Collection: {collection_name}")
    print(f"  - Properties stored: {property_count}")
    print("=" * 60)
    
    return {
        'status': 'initialized',
        'db_path': db_path,
        'collection_name': collection_name,
        'property_count': property_count
    }


def get_pipeline_state() -> Dict[str, Any]:
    """Get current pipeline state."""
    return {
        'initialized': _pipeline_state['initialized'],
        'db_path': _pipeline_state['db_path'],
        'property_count': _pipeline_state['collection'].count() if _pipeline_state['collection'] else 0
    }


def _ensure_initialized():
    """Ensure pipeline is initialized."""
    if not _pipeline_state['initialized']:
        raise RuntimeError(
            "Pipeline not initialized. Call initialize_pipeline() first."
        )


# ============================================
# DOCUMENT PROCESSING
# ============================================

def process_document(
    file_path: str,
    auto_add: bool = True
) -> Dict[str, Any]:
    """
    Process a single document: load, extract, and optionally store.
    
    Args:
        file_path: Path to the document
        auto_add: Whether to automatically add to vector store
        
    Returns:
        Dictionary with:
            - document_id: Unique ID for the document
            - file_name: Original file name
            - extracted_data: Structured property data
            - status: Processing status
    """
    _ensure_initialized()
    
    from .ingestion.document_loader import load_document
    from .extraction.property_extractor import extract_property_data
    from .embeddings.embedding_generator import (
        generate_embedding,
        create_property_embedding_text
    )
    from .embeddings.vector_store import add_property_to_store
    
    # Load document
    doc = load_document(file_path)
    
    # Extract structured data
    extracted = extract_property_data(doc['content'])
    
    # Generate document ID
    doc_id = f"prop_{uuid.uuid4().hex[:8]}"
    
    # Create embedding text
    embedding_text = create_property_embedding_text(extracted, doc['content'])
    
    # Generate embedding
    embedding = generate_embedding(embedding_text)
    
    result = {
        'document_id': doc_id,
        'file_name': doc['file_name'],
        'file_path': doc['file_path'],
        'word_count': doc['word_count'],
        'extracted_data': extracted,
        'status': 'processed'
    }
    
    # Add to vector store if requested
    if auto_add:
        add_property_to_store(
            _pipeline_state['collection'],
            doc_id,
            embedding.tolist(),
            extracted,
            doc['content']
        )
        result['status'] = 'stored'
        result['stored'] = True
    else:
        result['stored'] = False
    
    return result


def process_documents_batch(
    source_path: str,
    show_progress: bool = True
) -> Dict[str, Any]:
    """
    Process multiple documents from a directory.
    
    Args:
        source_path: Path to directory containing documents
        show_progress: Whether to show progress updates
        
    Returns:
        Dictionary with:
            - processed: Number of documents processed
            - failed: Number of failed documents
            - results: List of processing results
    """
    _ensure_initialized()
    
    from .ingestion.document_loader import ingest_property_documents
    from .extraction.property_extractor import extract_property_data
    from .embeddings.embedding_generator import (
        generate_embedding,
        create_property_embedding_text
    )
    from .embeddings.vector_store import add_properties_batch
    
    # Load all documents
    print(f"Loading documents from: {source_path}")
    documents = ingest_property_documents(source_path)
    print(f"Found {len(documents)} documents")
    
    results = []
    property_ids = []
    embeddings = []
    metadatas = []
    doc_texts = []
    
    for i, doc in enumerate(documents):
        if show_progress:
            print(f"Processing {i+1}/{len(documents)}: {doc['file_name']}")
        
        try:
            # Extract data
            extracted = extract_property_data(doc['content'])
            
            # Generate ID
            doc_id = f"prop_{uuid.uuid4().hex[:8]}"
            
            # Create embedding
            embedding_text = create_property_embedding_text(extracted, doc['content'])
            embedding = generate_embedding(embedding_text)
            
            # Collect for batch insert
            property_ids.append(doc_id)
            embeddings.append(embedding.tolist())
            metadatas.append(extracted)
            doc_texts.append(doc['content'])
            
            results.append({
                'document_id': doc_id,
                'file_name': doc['file_name'],
                'extracted_data': extracted,
                'status': 'success'
            })
            
        except Exception as e:
            results.append({
                'file_name': doc['file_name'],
                'status': 'failed',
                'error': str(e)
            })
    
    # Batch insert to vector store
    if property_ids:
        print(f"\nStoring {len(property_ids)} properties in vector database...")
        add_properties_batch(
            _pipeline_state['collection'],
            property_ids,
            embeddings,
            metadatas,
            doc_texts
        )
    
    processed = sum(1 for r in results if r['status'] == 'success')
    failed = sum(1 for r in results if r['status'] == 'failed')
    
    print(f"\nProcessing complete: {processed} successful, {failed} failed")
    
    return {
        'processed': processed,
        'failed': failed,
        'total': len(documents),
        'results': results
    }


# ============================================
# SEARCH FUNCTIONS
# ============================================

def search_properties(
    query: str,
    n_results: int = 10,
    apply_filters: bool = True
) -> Dict[str, Any]:
    """
    Search for properties using natural language.
    
    Examples:
        - "3 BHK apartments in Bangalore under 50 lakhs"
        - "Villa with pool near Koramangala"
        - "Affordable 2 bedroom flat"
    
    Args:
        query: Natural language search query
        n_results: Maximum number of results
        apply_filters: Whether to apply structured filters
        
    Returns:
        Dictionary with:
            - query: Original query
            - filters: Extracted filters
            - results: Matching properties
            - count: Number of results
    """
    _ensure_initialized()
    
    from .search.search_engine import search
    
    result = search(
        query,
        _pipeline_state['collection'],
        _pipeline_state['model'],
        n_results=n_results,
        apply_structured_filters=apply_filters
    )
    
    return result


def search_and_display(
    query: str,
    n_results: int = 5
) -> str:
    """
    Search and return formatted results for display.
    
    Args:
        query: Natural language search query
        n_results: Maximum results
        
    Returns:
        Formatted string with search results
    """
    from .search.search_engine import format_search_results
    
    result = search_properties(query, n_results)
    
    output = []
    output.append(f"\n🔍 Search Query: \"{query}\"")
    
    if result.get('filters'):
        output.append(f"📋 Detected Filters: {result['filters']}")
    
    output.append("")
    output.append(format_search_results(result['results']))
    
    return "\n".join(output)


# ============================================
# UTILITY FUNCTIONS
# ============================================

def get_property_count() -> int:
    """Get the number of properties in the database."""
    _ensure_initialized()
    return _pipeline_state['collection'].count()


def clear_all_properties() -> bool:
    """Clear all properties from the database."""
    _ensure_initialized()
    from .embeddings.vector_store import clear_collection
    clear_collection(_pipeline_state['collection'])
    print("All properties cleared from database.")
    return True


def extract_from_text(text: str) -> Dict[str, Any]:
    """
    Extract property data from raw text (without storing).
    
    Useful for testing or preview purposes.
    
    Args:
        text: Property description text
        
    Returns:
        Extracted property data
    """
    from .extraction.property_extractor import (
        extract_property_data,
        format_property_summary
    )
    
    extracted = extract_property_data(text)
    summary = format_property_summary(extracted)
    
    return {
        'extracted_data': extracted,
        'summary': summary
    }


def demo():
    """
    Run a quick demo of the pipeline.
    """
    print("\n" + "=" * 60)
    print("  Real Estate Document Intelligence - Demo")
    print("=" * 60)
    
    # Sample text
    sample_text = """
    Beautiful 3 BHK apartment in Whitefield, Bangalore.
    Located near metro, 1500 sq ft, ₹45 lakhs.
    Modern amenities: gym, pool, parking.
    Contact: Rahul Sharma - 9876543210
    """
    
    print("\n📄 Sample Input:")
    print("-" * 40)
    print(sample_text)
    
    result = extract_from_text(sample_text)
    
    print("\n📊 Extracted Data:")
    print("-" * 40)
    print(result['summary'])
    
    print("\n✅ Demo complete!")
    print("=" * 60)
    
    return result
