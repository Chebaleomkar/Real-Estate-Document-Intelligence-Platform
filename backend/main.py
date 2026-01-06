"""
FastAPI Backend - Main Application

Real Estate Document Intelligence Platform API

Endpoints:
- POST /api/upload - Upload property documents
- POST /api/search - Semantic search for properties
- GET /api/properties - List all properties
- GET /api/properties/{id} - Get property details
- GET /api/extract - Extract data from text (preview)
- GET /api/stats - Get database statistics
"""

from fastapi import FastAPI, UploadFile, File, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# Initialize FastAPI app
app = FastAPI(
    title="Real Estate Document Intelligence API",
    description="""
    🏠 **AI-powered property document analysis and semantic search**
    
    This API provides:
    - **Document Processing**: Upload PDFs, DOCX, or text files
    - **NLP Extraction**: Automatically extract property details (price, location, bedrooms, amenities)
    - **Semantic Search**: Natural language queries like "3 BHK under 50 lakhs in Bangalore"
    - **Structured Data**: Get clean JSON output for property information
    """,
    version="1.0.0",
    contact={
        "name": "Omkar Chebale",
        "url": "https://github.com/Chebaleomkar"
    }
)

# CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify your frontend URL
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================
# PYDANTIC MODELS
# ============================================

class SearchRequest(BaseModel):
    """Request model for property search"""
    query: str = Field(..., description="Natural language search query", example="3 BHK apartments in Bangalore under 50 lakhs")
    limit: int = Field(default=10, ge=1, le=50, description="Maximum results to return")
    apply_filters: bool = Field(default=True, description="Apply structured filters from query")


class ExtractRequest(BaseModel):
    """Request model for text extraction"""
    text: str = Field(..., description="Property description text to analyze")


class PropertyLocation(BaseModel):
    """Location details"""
    city: Optional[str] = None
    area: Optional[str] = None
    state: Optional[str] = None
    pincode: Optional[str] = None


class PropertyPrice(BaseModel):
    """Price details"""
    value: Optional[int] = None
    display: Optional[str] = None
    currency: Optional[str] = None


class PropertySize(BaseModel):
    """Size details in sq ft"""
    built_up_area: Optional[float] = None
    carpet_area: Optional[float] = None
    plot_area: Optional[float] = None


class PropertyContact(BaseModel):
    """Contact information"""
    name: Optional[str] = None
    phone: Optional[str] = None
    email: Optional[str] = None


class ExtractedProperty(BaseModel):
    """Complete extracted property data"""
    property_type: str
    bedrooms: Optional[int] = None
    price: PropertyPrice
    location: PropertyLocation
    size: PropertySize
    amenities: List[str] = []
    contact: PropertyContact


class SearchResult(BaseModel):
    """Single search result"""
    property_id: str
    match_score: float
    extracted_data: Dict[str, Any]
    document_snippet: Optional[str] = None


class SearchResponse(BaseModel):
    """Search response with results"""
    query: str
    filters_applied: Dict[str, Any]
    total_results: int
    results: List[Dict[str, Any]]


class UploadResponse(BaseModel):
    """Response after document upload"""
    success: bool
    document_id: str
    file_name: str
    extracted_data: Dict[str, Any]
    message: str


class StatsResponse(BaseModel):
    """Database statistics"""
    total_properties: int
    pipeline_status: str


# ============================================
# PIPELINE STATE
# ============================================

# Global pipeline state
pipeline_initialized = False


def ensure_pipeline():
    """Ensure the ML pipeline is initialized"""
    global pipeline_initialized
    
    if not pipeline_initialized:
        from ml_pipeline.pipeline import initialize_pipeline
        initialize_pipeline(
            db_path="./chroma_db",
            collection_name="properties"
        )
        pipeline_initialized = True


# ============================================
# API ENDPOINTS
# ============================================

@app.get("/", tags=["Health"])
async def root():
    """Health check endpoint"""
    return {
        "status": "online",
        "message": "Real Estate Document Intelligence API",
        "version": "1.0.0",
        "docs": "/docs"
    }


@app.get("/api/stats", response_model=StatsResponse, tags=["Statistics"])
async def get_stats():
    """Get database statistics"""
    try:
        ensure_pipeline()
        from ml_pipeline.pipeline import get_property_count
        
        return StatsResponse(
            total_properties=get_property_count(),
            pipeline_status="initialized"
        )
    except Exception as e:
        return StatsResponse(
            total_properties=0,
            pipeline_status=f"error: {str(e)}"
        )


@app.post("/api/extract", tags=["Extraction"])
async def extract_from_text(request: ExtractRequest):
    """
    Extract property data from raw text.
    
    Useful for previewing extraction before uploading documents.
    No data is stored - just returns extracted information.
    """
    from ml_pipeline.extraction.property_extractor import (
        extract_property_data,
        format_property_summary
    )
    
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty")
    
    extracted = extract_property_data(request.text)
    summary = format_property_summary(extracted)
    
    return {
        "success": True,
        "extracted_data": extracted,
        "summary": summary,
        "text_length": len(request.text),
        "word_count": len(request.text.split())
    }


@app.post("/api/upload", response_model=UploadResponse, tags=["Documents"])
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a property document for processing.
    
    Supported formats: PDF, DOCX, TXT
    
    The document will be:
    1. Parsed to extract text
    2. Analyzed using NLP to extract property details
    3. Embedded and stored in the vector database for search
    """
    ensure_pipeline()
    
    # Validate file type
    allowed_extensions = ['.pdf', '.docx', '.txt']
    file_ext = Path(file.filename).suffix.lower()
    
    if file_ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type: {file_ext}. Allowed: {allowed_extensions}"
        )
    
    try:
        # Save uploaded file temporarily
        import tempfile
        import os
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
            content = await file.read()
            tmp.write(content)
            tmp_path = tmp.name
        
        try:
            # Process through pipeline
            from ml_pipeline.pipeline import process_document
            
            result = process_document(tmp_path, auto_add=True)
            
            return UploadResponse(
                success=True,
                document_id=result['document_id'],
                file_name=file.filename,
                extracted_data=result['extracted_data'],
                message=f"Document processed and stored successfully"
            )
        finally:
            # Clean up temp file
            os.unlink(tmp_path)
            
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@app.post("/api/upload/batch", tags=["Documents"])
async def upload_documents_batch(files: List[UploadFile] = File(...)):
    """
    Upload multiple property documents at once.
    
    All documents will be processed and stored in the vector database.
    """
    ensure_pipeline()
    
    results = []
    errors = []
    
    for file in files:
        try:
            # Validate file type
            allowed_extensions = ['.pdf', '.docx', '.txt']
            file_ext = Path(file.filename).suffix.lower()
            
            if file_ext not in allowed_extensions:
                errors.append({
                    "file": file.filename,
                    "error": f"Unsupported file type: {file_ext}"
                })
                continue
            
            # Save and process
            import tempfile
            import os
            
            with tempfile.NamedTemporaryFile(delete=False, suffix=file_ext) as tmp:
                content = await file.read()
                tmp.write(content)
                tmp_path = tmp.name
            
            try:
                from ml_pipeline.pipeline import process_document
                result = process_document(tmp_path, auto_add=True)
                
                results.append({
                    "file": file.filename,
                    "document_id": result['document_id'],
                    "property_type": result['extracted_data'].get('property_type'),
                    "success": True
                })
            finally:
                os.unlink(tmp_path)
                
        except Exception as e:
            errors.append({
                "file": file.filename,
                "error": str(e)
            })
    
    return {
        "success": len(errors) == 0,
        "processed": len(results),
        "failed": len(errors),
        "results": results,
        "errors": errors
    }


@app.post("/api/search", response_model=SearchResponse, tags=["Search"])
async def search_properties(request: SearchRequest):
    """
    Semantic search for properties.
    
    Use natural language queries like:
    - "3 BHK apartments in Bangalore under 50 lakhs"
    - "Villa with swimming pool"
    - "Affordable 2 bedroom flat near metro"
    
    The system will:
    1. Parse your query to extract filters
    2. Generate semantic embeddings
    3. Search the vector database
    4. Apply structured filters
    5. Return ranked results
    """
    ensure_pipeline()
    
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    try:
        from ml_pipeline.pipeline import search_properties as pipeline_search
        
        result = pipeline_search(
            query=request.query,
            n_results=request.limit,
            apply_filters=request.apply_filters
        )
        
        return SearchResponse(
            query=request.query,
            filters_applied=result.get('filters', {}),
            total_results=result.get('count', 0),
            results=result.get('results', [])
        )
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Search error: {str(e)}")


@app.get("/api/properties", tags=["Properties"])
async def list_properties(
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0)
):
    """
    List all properties in the database.
    
    Returns paginated list of all stored properties with their extracted data.
    """
    ensure_pipeline()
    
    try:
        from ml_pipeline.embeddings.vector_store import (
            get_chroma_client,
            get_or_create_collection
        )
        
        client = get_chroma_client("./chroma_db")
        collection = get_or_create_collection(client, "properties")
        
        # Get all properties
        result = collection.get(
            limit=limit,
            offset=offset,
            include=["metadatas", "documents"]
        )
        
        properties = []
        if result['ids']:
            for i, prop_id in enumerate(result['ids']):
                properties.append({
                    "property_id": prop_id,
                    "metadata": result['metadatas'][i] if result['metadatas'] else {},
                    "document_snippet": result['documents'][i][:200] if result['documents'] else None
                })
        
        return {
            "success": True,
            "total": collection.count(),
            "limit": limit,
            "offset": offset,
            "properties": properties
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/properties/{property_id}", tags=["Properties"])
async def get_property(property_id: str):
    """
    Get details of a specific property by ID.
    """
    ensure_pipeline()
    
    try:
        from ml_pipeline.embeddings.vector_store import (
            get_chroma_client,
            get_or_create_collection
        )
        
        client = get_chroma_client("./chroma_db")
        collection = get_or_create_collection(client, "properties")
        
        result = collection.get(
            ids=[property_id],
            include=["metadatas", "documents"]
        )
        
        if not result['ids']:
            raise HTTPException(status_code=404, detail=f"Property not found: {property_id}")
        
        return {
            "success": True,
            "property_id": property_id,
            "metadata": result['metadatas'][0] if result['metadatas'] else {},
            "document": result['documents'][0] if result['documents'] else None
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/properties/{property_id}", tags=["Properties"])
async def delete_property(property_id: str):
    """
    Delete a property from the database.
    """
    ensure_pipeline()
    
    try:
        from ml_pipeline.embeddings.vector_store import (
            get_chroma_client,
            get_or_create_collection,
            delete_property as store_delete
        )
        
        client = get_chroma_client("./chroma_db")
        collection = get_or_create_collection(client, "properties")
        
        # Check if exists
        result = collection.get(ids=[property_id])
        if not result['ids']:
            raise HTTPException(status_code=404, detail=f"Property not found: {property_id}")
        
        # Delete
        store_delete(collection, property_id)
        
        return {
            "success": True,
            "message": f"Property {property_id} deleted successfully"
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/load-samples", tags=["Utilities"])
async def load_sample_documents():
    """
    Load sample property documents into the database.
    
    This will process all documents in the data/sample_documents folder
    and add them to the vector database.
    """
    ensure_pipeline()
    
    try:
        from ml_pipeline.pipeline import process_documents_batch, clear_all_properties
        
        # Clear existing
        clear_all_properties()
        
        # Load samples
        sample_dir = project_root / "data" / "sample_documents"
        
        if not sample_dir.exists():
            raise HTTPException(status_code=404, detail="Sample documents directory not found")
        
        result = process_documents_batch(str(sample_dir), show_progress=True)
        
        return {
            "success": True,
            "message": "Sample documents loaded successfully",
            "processed": result['processed'],
            "failed": result['failed'],
            "total": result['total']
        }
        
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# ============================================
# ERROR HANDLERS
# ============================================

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": str(exc),
            "detail": "An unexpected error occurred"
        }
    )


# ============================================
# STARTUP EVENT
# ============================================

@app.on_event("startup")
async def startup_event():
    """Initialize pipeline on startup"""
    print("\n" + "=" * 60)
    print("  🏠 Real Estate Document Intelligence API")
    print("=" * 60)
    print("\nInitializing ML pipeline...")
    
    try:
        ensure_pipeline()
        print("✅ Pipeline initialized successfully!")
    except Exception as e:
        print(f"⚠️ Pipeline initialization deferred: {e}")
    
    print("\n📚 API Documentation: http://localhost:8000/docs")
    print("🔄 Alternative docs: http://localhost:8000/redoc")
    print("=" * 60 + "\n")
