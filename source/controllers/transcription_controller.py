from fastapi import APIRouter, File, Form, UploadFile, HTTPException, Request, BackgroundTasks
from source.services.transcription_service import TranscriptionService
import asyncio

router = APIRouter()
service = TranscriptionService()

@router.post("/track-evlp")
async def track_evlp(request: Request, file: UploadFile = File(...), target_text: str = Form(...)):
    try:
        return await service.process_audio(file, target_text)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
@router.post('/warmup', status_code=202)
async def warmup(background: BackgroundTasks):
    background.add_task(asyncio.run, service.warmup())
    return {"ok": True}
