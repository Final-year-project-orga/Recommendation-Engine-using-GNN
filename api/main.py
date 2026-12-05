"""FastAPI application entrypoint for Person 4 integration."""

import logging
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes.recommendation_routes import router as recommendation_router

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("APIServer")

app = FastAPI(
    title="Multi-Behavioral Game Recommendation API",
    description="Production-grade GNN recommendation system using Multi-Behavior LightGCN.",
    version="1.0.0",
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routers
app.include_router(recommendation_router)


@app.get("/")
def root():
    return {
        "message": "Welcome to the Multi-Behavioral Game Recommendation API (Person 4 System Integration)",
        "docs_url": "/docs",
        "health_check": "/api/health",
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
