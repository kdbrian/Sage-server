from fastapi import FastAPI, BackgroundTasks
from pydantic import BaseModel
from fastapi import UploadFile
from pdf_service import pdf_to_embeddings,summarize_text,preprocess_pdf

app = FastAPI()

class Response(BaseModel):
    data = None
    message:str=None
    err=None
@app.get("/health")
async def health():
    return {
        "success" : True
    }
@app.post("/pdf/upload")
async def upload_pdf(file: UploadFile, background_tasks: BackgroundTasks):
    meta = preprocess_pdf(pdf_path=file.file)
    background_tasks.add_task(pdf_to_embeddings,pdf_path=file.file)
    return Response({**meta, "summarized_text" : summarize_text(meta["text"])},"recieve file successfull")