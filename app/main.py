"""Basic FastAPI service for the Queens home-sale classifier."""

from __future__ import annotations

from datetime import date
from threading import Timer
import webbrowser

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn

try:
    from app.inference import LookupError, load_serving_lots, predict_request
    from app.inference import split_address_zip
except ModuleNotFoundError:
    from inference import LookupError, load_serving_lots, predict_request
    from inference import split_address_zip


class PredictRequest(BaseModel):
    address: str
    proposed_sale_date: date


class PredictResponse(BaseModel):
    probability: float
    classification: str
    model_version: str
    pluto_version: str
    bbl: str


app = FastAPI(
    title="Queens Home Sale Classifier",
    version="1.0",
)
pluto_lots = load_serving_lots()


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest) -> PredictResponse:
    try:
        split_address_zip(payload.address)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error

    try:
        result = predict_request(
            pluto_lots,
            payload.address,
            payload.proposed_sale_date,
        )
    except LookupError as error:
        message = str(error)
        if "several lots" in message:
            raise HTTPException(status_code=409, detail=message) from error
        raise HTTPException(status_code=404, detail=message) from error

    return PredictResponse(
        probability=result["probability"],
        classification=result["class"],
        model_version=result["model_version"],
        pluto_version=result["pluto_version"],
        bbl=result["bbl"],
    )


if __name__ == "__main__":
    docs_url = "http://127.0.0.1:8000/docs"
    Timer(1, webbrowser.open, args=(docs_url,)).start()
    uvicorn.run(app, host="127.0.0.1", port=8000)
