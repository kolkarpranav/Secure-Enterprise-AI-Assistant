"""
Secure Agentic AI — Document Loader
=====================================
Loads JSON and TXT files from the data/ directory,
converts them to LangChain Document objects with RBAC metadata.
"""

import json
from pathlib import Path
from typing import Optional

from langchain_core.documents import Document

from tools.utils import get_project_root, get_role_config


# ──────────────────────────────────────────────
# Department folder → allowed_roles mapping
# Built from roles.json: if a role lists a folder,
# that role is allowed to see docs from that folder.
# ──────────────────────────────────────────────
def _build_folder_to_roles_map() -> dict[str, list[str]]:
    """Invert the role config to get folder → allowed_roles.

    Returns:
        {"public": ["HR","Finance","AI_ML","Executive",...],
         "hr": ["HR","Executive"], ...}
    """
    role_config = get_role_config()
    folder_map: dict[str, list[str]] = {}

    for role, folders in role_config.items():
        for folder in folders:
            if folder not in folder_map:
                folder_map[folder] = []
            if role not in folder_map[folder]:
                folder_map[folder].append(role)

    return folder_map


def _load_json_file(file_path: Path, department: str, allowed_roles: list[str]) -> list[Document]:
    """Load a JSON file and convert each record to a Document.

    Handles both JSON arrays (list of dicts) and single JSON objects.
    Each record becomes one Document with stringified content.
    """
    documents = []

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        print(f"  [!] Skipping {file_path.name}: {e}")
        return documents

    # If it's a list of records, create one Document per record
    if isinstance(data, list):
        for i, record in enumerate(data):
            content = json.dumps(record, indent=2, ensure_ascii=False)
            doc = Document(
                page_content=content,
                metadata={
                    "department": department,
                    "source": file_path.name,
                    "access_level": "restricted" if department != "public" else "public",
                    "allowed_roles": allowed_roles,
                    "record_index": i,
                },
            )
            documents.append(doc)
    elif isinstance(data, dict):
        content = json.dumps(data, indent=2, ensure_ascii=False)
        doc = Document(
            page_content=content,
            metadata={
                "department": department,
                "source": file_path.name,
                "access_level": "restricted" if department != "public" else "public",
                "allowed_roles": allowed_roles,
            },
        )
        documents.append(doc)

    return documents


def _load_txt_file(file_path: Path, department: str, allowed_roles: list[str]) -> list[Document]:
    """Load a TXT file as a single Document.

    For larger files, splits into paragraph-based chunks.
    """
    documents = []

    try:
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
    except UnicodeDecodeError:
        try:
            with open(file_path, "r", encoding="latin-1") as f:
                content = f.read().strip()
        except Exception as e:
            print(f"  [!] Skipping {file_path.name}: {e}")
            return documents

    if not content:
        return documents

    # Split into paragraphs for better retrieval granularity
    paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]

    if len(paragraphs) <= 3:
        # Small file: keep as single document
        doc = Document(
            page_content=content,
            metadata={
                "department": department,
                "source": file_path.name,
                "access_level": "restricted" if department != "public" else "public",
                "allowed_roles": allowed_roles,
            },
        )
        documents.append(doc)
    else:
        # Larger file: split into paragraph chunks
        for i, para in enumerate(paragraphs):
            doc = Document(
                page_content=para,
                metadata={
                    "department": department,
                    "source": file_path.name,
                    "access_level": "restricted" if department != "public" else "public",
                    "allowed_roles": allowed_roles,
                    "chunk_index": i,
                },
            )
            documents.append(doc)

    return documents


def load_all_documents(data_dir: Optional[str | Path] = None) -> list[Document]:
    """Load all documents from the data/ directory with RBAC metadata.

    Scans each subfolder (public, hr, finance, ai_ml, executive),
    loads .json and .txt files, and tags each Document with:
    - department: folder name
    - source: filename
    - access_level: "public" or "restricted"
    - allowed_roles: list of roles that can see this document

    Args:
        data_dir: Path to the data directory. Defaults to <project_root>/data/

    Returns:
        List of LangChain Document objects with metadata.
    """
    if data_dir is None:
        data_dir = get_project_root() / "data"
    else:
        data_dir = Path(data_dir)

    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    folder_roles_map = _build_folder_to_roles_map()
    all_documents: list[Document] = []
    supported_extensions = {".json", ".txt"}

    print("[*] Loading documents from data/ directory...")
    print(f"    Root: {data_dir}")

    for subfolder in sorted(data_dir.iterdir()):
        if not subfolder.is_dir():
            continue

        department = subfolder.name
        allowed_roles = folder_roles_map.get(department, ["Executive"])

        print(f"\n    [{department}/] -> roles: {allowed_roles}")

        for file_path in sorted(subfolder.iterdir()):
            if not file_path.is_file():
                continue
            if file_path.suffix.lower() not in supported_extensions:
                continue

            if file_path.suffix.lower() == ".json":
                docs = _load_json_file(file_path, department, allowed_roles)
            else:
                docs = _load_txt_file(file_path, department, allowed_roles)

            print(f"      + {file_path.name}: {len(docs)} document(s)")
            all_documents.extend(docs)

    print(f"\n[OK] Total documents loaded: {len(all_documents)}")
    return all_documents
