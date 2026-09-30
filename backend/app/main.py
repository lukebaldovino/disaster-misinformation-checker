from fastapi import FastAPI
from api.routes.checker import router

app = FastAPI()

app.include_router(router, prefix="/api")

@app.get("/")
async def read_root():
    return {"message": "Hello World"}