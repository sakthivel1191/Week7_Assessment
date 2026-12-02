
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from config import API_KEY
from rag_pipeline import answer

app = FastAPI(
    title="Company Policy Q&A Assistant"
)

class AskRequest(BaseModel):

    question: str
    k: int = 4

@app.post("/ask")
def ask(
    request: AskRequest,
    x_api_key: str = Header(default="")
):

    if x_api_key != API_KEY:

        raise HTTPException(
            status_code=401,
            detail="Invalid API key"
        )

    try:

        result = answer(
            request.question,
            k=request.k
        )

        if not result["chunks"]:

            raise HTTPException(
                status_code=404,
                detail="No relevant policy information found"
            )

        return {
            "answer": result["answer"],
            "sources": result["sources"]
        }

    except HTTPException:

        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=str(error)
        )
