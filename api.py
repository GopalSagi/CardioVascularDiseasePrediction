"""Local inference for the synthetic exercise only."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import joblib
import pandas as pd
from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from baseline import FEATURES, features

Continuous = Annotated[float, Field(ge=-10, le=10)]
Binary = Annotated[int, Field(ge=0, le=1)]
Three = Annotated[int, Field(ge=0, le=2)]
Four = Annotated[int, Field(ge=0, le=3)]


class Simulation(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)
    age: Continuous
    restingBP: Continuous
    serumcholestrol: Continuous
    maxheartrate: Continuous
    oldpeak: Continuous
    gender: Binary
    chestpain: Four
    fastingbloodsugar: Binary
    restingrelectro: Three
    exerciseangia: Binary
    slope: Three
    noofmajorvessels: Four


def create_app(path=Path("artifacts/simulation.joblib")):
    @asynccontextmanager
    async def lifespan(app):
        source, model = joblib.load(path)
        if source != "synthetic" or list(model.feature_names_in_) != FEATURES:
            raise ValueError("Expected the synthetic baseline artifact")
        app.state.model = model
        yield

    app = FastAPI(title="Educational simulation", lifespan=lifespan)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, exc):
        return JSONResponse(status_code=422, content={"detail": "Invalid simulation input"})

    @app.get("/health")
    def health():
        return {"status": "ready", "source": "synthetic"}

    @app.post("/predict")
    def predict(sample: Simulation):
        frame = features(pd.DataFrame([sample.model_dump()]))
        score = app.state.model.predict_proba(frame)[0, 1]
        return {"source": "synthetic", "use": "educational simulation only",
                "class_1_score": float(score)}

    return app


app = create_app()
