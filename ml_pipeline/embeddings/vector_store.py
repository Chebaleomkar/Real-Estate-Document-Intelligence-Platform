"""
Vector Store Module

Provides persistent storage for property embeddings using ChromaDB.
Enables fast semantic search across property documents.
"""

from typing import List, Dict, Any, Optional
from pathlib import Path
import json


def get_chroma_client(persist_directory: str = "./chroma_db"):
    """
    Get or create ChromaDB client with persistence.
    
    Args:
        persist_directory: Directory to store the database
        
    Returns:
        ChromaDB client instance
    """
    try:
        import chromadb
        from chromadb.config import Settings
    except ImportError:
        raise ImportError(
            "chromadb not installed. "
            "Run: pip install chromadb"
        )
    
    # Create directory if it doesn't exist
    Path(persist_directory).mkdir(parents=True, exist_ok=True)
    
    # Create persistent client
    client = chromadb.PersistentClient(path=persist_directory)
    
    return client


def get_or_create_collection(
    client,
    collection_name: str = "properties",
    embedding_dimension: int = 384
):
    """
    Get or create a collection for storing property embeddings.
    
    Args:
        client: ChromaDB client
        collection_name: Name of the collection
        embedding_dimension: Dimension of embeddings
        
    Returns:
        ChromaDB collection
    """
    # Get or create collection
    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  # Use cosine similarity
    )
    
    return collection


def add_property_to_store(
    collection,
    property_id: str,
    embedding: List[float],
    metadata: Dict[str, Any],
    document_text: str
) -> bool:
    """
    Add a single property to the vector store.
    
    Args:
        collection: ChromaDB collection
        property_id: Unique identifier for the property
        embedding: Property embedding vector
        metadata: Property metadata (will be flattened)
        document_text: Original document text
        
    Returns:
        True if successful
    """
    # Flatten metadata for ChromaDB (only strings/numbers/bools allowed)
    flat_metadata = flatten_metadata(metadata)
    
    collection.add(
        ids=[property_id],
        embeddings=[embedding],
        metadatas=[flat_metadata],
        documents=[document_text[:5000]]  # Limit document size
    )
    
    return True


def add_properties_batch(
    collection,
    property_ids: List[str],
    embeddings: List[List[float]],
    metadatas: List[Dict[str, Any]],
    documents: List[str]
) -> bool:
    """
    Add multiple properties to the vector store.
    
    Args:
        collection: ChromaDB collection
        property_ids: List of unique identifiers
        embeddings: List of embedding vectors
        metadatas: List of metadata dictionaries
        documents: List of document texts
        
    Returns:
        True if successful
    """
    # Flatten all metadata
    flat_metadatas = [flatten_metadata(m) for m in metadatas]
    
    # Truncate documents
    truncated_docs = [doc[:5000] for doc in documents]
    
    collection.add(
        ids=property_ids,
        embeddings=embeddings,
        metadatas=flat_metadatas,
        documents=truncated_docs
    )
    
    return True


def search_properties(
    collection,
    query_embedding: List[float],
    n_results: int = 10,
    where_filter: Optional[Dict] = None
) -> List[Dict[str, Any]]:
    """
    Search for similar properties using embedding.
    
    Args:
        collection: ChromaDB collection
        query_embedding: Query embedding vector
        n_results: Maximum number of results
        where_filter: Optional metadata filter
        
    Returns:
        List of matching properties with scores
    """
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_results,
        where=where_filter,
        include=["documents", "metadatas", "distances"]
    )
    
    # Format results
    properties = []
    
    if results['ids'] and len(results['ids'][0]) > 0:
        for i, prop_id in enumerate(results['ids'][0]):
            # Convert distance to similarity score
            # ChromaDB returns L2 distance for cosine, convert to similarity
            distance = results['distances'][0][i]
            similarity = 1 - distance  # For cosine distance
            
            property_data = {
                'property_id': prop_id,
                'match_score': round(max(0, similarity), 3),
                'document': results['documents'][0][i] if results['documents'] else None,
                'metadata': unflatten_metadata(results['metadatas'][0][i]) if results['metadatas'] else {}
            }
            properties.append(property_data)
    
    return properties


def delete_property(collection, property_id: str) -> bool:
    """
    Delete a property from the vector store.
    
    Args:
        collection: ChromaDB collection
        property_id: ID of property to delete
        
    Returns:
        True if successful
    """
    collection.delete(ids=[property_id])
    return True


def get_property_count(collection) -> int:
    """
    Get the number of properties in the collection.
    
    Args:
        collection: ChromaDB collection
        
    Returns:
        Number of properties
    """
    return collection.count()


def get_all_property_ids(collection) -> List[str]:
    """
    Get all property IDs in the collection.
    
    Args:
        collection: ChromaDB collection
        
    Returns:
        List of property IDs
    """
    result = collection.get(include=[])
    return result['ids'] if result['ids'] else []


def flatten_metadata(metadata: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
    """
    Flatten nested metadata for ChromaDB storage.
    ChromaDB only supports string, int, float, bool values.
    
    Args:
        metadata: Nested metadata dictionary
        prefix: Prefix for nested keys
        
    Returns:
        Flattened metadata dictionary
    """
    flat = {}
    
    for key, value in metadata.items():
        new_key = f"{prefix}{key}" if prefix else key
        
        if isinstance(value, dict):
            # Recursively flatten
            flat.update(flatten_metadata(value, f"{new_key}_"))
        elif isinstance(value, list):
            # Convert list to comma-separated string
            flat[new_key] = ", ".join(str(v) for v in value)
        elif isinstance(value, (str, int, float, bool)):
            flat[new_key] = value
        elif value is None:
            flat[new_key] = ""
        else:
            # Convert to string
            flat[new_key] = str(value)
    
    return flat


def unflatten_metadata(flat_metadata: Dict[str, Any]) -> Dict[str, Any]:
    """
    Attempt to unflatten metadata (reverse of flatten).
    
    Args:
        flat_metadata: Flattened metadata dictionary
        
    Returns:
        Partially unflattened metadata
    """
    # For now, just return as-is
    # Full unflattening is complex and not always needed
    return flat_metadata


# ============================================
# HIGH-LEVEL CONVENIENCE FUNCTIONS
# ============================================

def initialize_property_store(
    db_path: str = "./chroma_db",
    collection_name: str = "properties"
):
    """
    Initialize the property vector store.
    
    Args:
        db_path: Path to store the database
        collection_name: Name of the collection
        
    Returns:
        Tuple of (client, collection)
    """
    client = get_chroma_client(db_path)
    collection = get_or_create_collection(client, collection_name)
    
    print(f"Vector store initialized at: {db_path}")
    print(f"Collection: {collection_name}, Properties: {get_property_count(collection)}")
    
    return client, collection


def clear_collection(collection) -> bool:
    """
    Clear all properties from a collection.
    
    Args:
        collection: ChromaDB collection
        
    Returns:
        True if successful
    """
    ids = get_all_property_ids(collection)
    if ids:
        collection.delete(ids=ids)
    return True
