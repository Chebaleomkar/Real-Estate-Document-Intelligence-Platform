"""
Document Ingestion Module

Handles loading and parsing of various document formats:
- Plain text files (.txt)
- PDF documents (.pdf)
- Word documents (.docx)

All functions are pure and return structured data.
"""

from pathlib import Path
from typing import Optional
import re


def load_text_file(file_path: str) -> str:
    """
    Load content from a plain text file.
    
    Args:
        file_path: Path to the text file
        
    Returns:
        String content of the file
        
    Raises:
        FileNotFoundError: If file doesn't exist
        UnicodeDecodeError: If file encoding is not supported
    """
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    # Try different encodings
    encodings = ['utf-8', 'utf-16', 'latin-1', 'cp1252']
    
    for encoding in encodings:
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    
    raise UnicodeDecodeError(f"Could not decode file with any supported encoding: {file_path}")


def load_pdf_file(file_path: str) -> str:
    """
    Extract text content from a PDF file.
    
    Args:
        file_path: Path to the PDF file
        
    Returns:
        Extracted text content
    """
    try:
        import fitz  # PyMuPDF
    except ImportError:
        raise ImportError("PyMuPDF not installed. Run: pip install PyMuPDF")
    
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    text_content = []
    
    with fitz.open(file_path) as doc:
        for page in doc:
            text_content.append(page.get_text())
    
    return "\n".join(text_content)


def load_docx_file(file_path: str) -> str:
    """
    Extract text content from a DOCX file.
    
    Args:
        file_path: Path to the DOCX file
        
    Returns:
        Extracted text content
    """
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx not installed. Run: pip install python-docx")
    
    path = Path(file_path)
    
    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    
    doc = Document(file_path)
    paragraphs = [para.text for para in doc.paragraphs if para.text.strip()]
    
    return "\n".join(paragraphs)


def detect_file_type(file_path: str) -> str:
    """
    Detect file type based on extension.
    
    Args:
        file_path: Path to the file
        
    Returns:
        File type: 'txt', 'pdf', 'docx', or 'unknown'
    """
    ext = Path(file_path).suffix.lower()
    
    type_map = {
        '.txt': 'txt',
        '.pdf': 'pdf',
        '.docx': 'docx',
        '.doc': 'doc',
    }
    
    return type_map.get(ext, 'unknown')


def load_document(file_path: str) -> dict:
    """
    Load document from any supported format.
    
    This is the main entry point for document ingestion.
    
    Args:
        file_path: Path to the document
        
    Returns:
        Dictionary containing:
            - content: Extracted text content
            - file_path: Original file path
            - file_type: Detected file type
            - char_count: Number of characters
            - word_count: Approximate word count
    """
    file_type = detect_file_type(file_path)
    
    if file_type == 'txt':
        content = load_text_file(file_path)
    elif file_type == 'pdf':
        content = load_pdf_file(file_path)
    elif file_type == 'docx':
        content = load_docx_file(file_path)
    else:
        raise ValueError(f"Unsupported file type: {file_type}")
    
    # Clean up the content
    content = clean_text(content)
    
    return {
        'content': content,
        'file_path': str(file_path),
        'file_name': Path(file_path).name,
        'file_type': file_type,
        'char_count': len(content),
        'word_count': len(content.split()),
    }


def clean_text(text: str) -> str:
    """
    Clean and normalize text content.
    
    Args:
        text: Raw text content
        
    Returns:
        Cleaned text
    """
    # Remove excessive whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove excessive newlines but keep paragraph structure
    text = re.sub(r'\n{3,}', '\n\n', text)
    
    # Strip leading/trailing whitespace
    text = text.strip()
    
    return text


def load_documents_from_directory(directory_path: str, extensions: list = None) -> list:
    """
    Load all documents from a directory.
    
    Args:
        directory_path: Path to the directory
        extensions: List of extensions to include (default: ['.txt', '.pdf', '.docx'])
        
    Returns:
        List of document dictionaries
    """
    if extensions is None:
        extensions = ['.txt', '.pdf', '.docx']
    
    directory = Path(directory_path)
    
    if not directory.exists():
        raise FileNotFoundError(f"Directory not found: {directory_path}")
    
    documents = []
    
    for ext in extensions:
        for file_path in directory.glob(f"*{ext}"):
            try:
                doc = load_document(str(file_path))
                documents.append(doc)
            except Exception as e:
                print(f"Warning: Failed to load {file_path}: {e}")
    
    return documents


# Convenience function for batch processing
def ingest_property_documents(source_path: str) -> list:
    """
    Ingest property documents from a file or directory.
    
    Args:
        source_path: Path to file or directory
        
    Returns:
        List of document dictionaries
    """
    path = Path(source_path)
    
    if path.is_file():
        return [load_document(str(path))]
    elif path.is_dir():
        return load_documents_from_directory(str(path))
    else:
        raise ValueError(f"Invalid path: {source_path}")
