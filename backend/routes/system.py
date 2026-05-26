from fastapi import APIRouter, Depends, HTTPException
from backend.models import User
from backend.routes.auth import get_current_user, resolve_portal_role

from backend.core import validate_system
from backend.runtime_diagnostics import get_startup_report
from .common import api_payload

router = APIRouter(tags=["system"])


@router.get("/")
def home():
    return api_payload(data={"status": "running"})


@router.get("/system/health")
def system_health(current_user: User = Depends(get_current_user)):
    if resolve_portal_role(current_user) != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    return api_payload(data={"status": "online", "diagnostics": validate_system(load_embeddings=False)})


@router.get("/system/diagnostics")
def system_diagnostics(current_user: User = Depends(get_current_user)):
    if resolve_portal_role(current_user) != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")
    return api_payload(data=get_startup_report())


@router.post("/admin/sync-supabase")
def sync_supabase_documents(current_user: User = Depends(get_current_user)):
    """
    Admin-only: Scan Supabase bucket and import any documents not yet
    registered in MySQL. Also queues them for vector indexing.
    This normally runs automatically every maintenance cycle, but can
    be triggered manually after a bulk upload to Supabase.
    """
    if resolve_portal_role(current_user) != "admin":
        raise HTTPException(status_code=403, detail="Admin access required.")

    try:
        from backend.core.system_sync import import_unregistered_supabase_documents
        imported = import_unregistered_supabase_documents()
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Sync failed: {exc}") from exc

    return api_payload(
        data={
            "status": "ok",
            "newly_registered": imported,
            "message": f"Imported {imported} document(s) from Supabase. They will be indexed shortly.",
        }
    )
