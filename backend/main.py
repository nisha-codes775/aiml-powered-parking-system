import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional

from utils.grid import ParkingGrid
from algorithms.search import bfs, dfs, greedy_bfs, a_star, is_reachable
from ml.models import ParkingMLModels

app = FastAPI(title="Smart Parking AI System")

# Serve static plots
plots_path = os.path.join(os.path.dirname(__file__), "..", "plots")
if not os.path.exists(plots_path):
    os.makedirs(plots_path)
app.mount("/plots", StaticFiles(directory=plots_path), name="plots")

# Setup CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global instances
grid_manager = ParkingGrid(size=10)
ml_manager = ParkingMLModels()
ml_manager.train_models() # Train on startup

class SearchRequest(BaseModel):
    algorithm: str # "bfs", "dfs", "greedy", "astar"

class PredictRequest(BaseModel):
    time_of_day: int
    day_of_week: int
    model_name: str = "random_forest"


class AddVehicleRequest(BaseModel):
    row: int
    col: int
    car_id: Optional[str] = None

class RemoveVehicleByIdRequest(BaseModel):
    car_id: str




@app.get("/generate-grid")
def generate_grid():
    grid, start_pos = grid_manager.generate_random()
    return {
        "grid": grid,
        "start_pos": start_pos,
        "size": grid_manager.size,
        "occupancy_rate": grid_manager.get_occupancy_rate(),
        "parked_cars": grid_manager.get_parked_cars()
    }

@app.get("/grid-state")
def get_grid_state():
    return {
        "grid": grid_manager.grid,
        "start_pos": grid_manager.start_pos,
        "occupancy_rate": grid_manager.get_occupancy_rate(),
        "parked_cars": grid_manager.get_parked_cars()
    }

@app.post("/add-vehicle")
def add_vehicle(req: AddVehicleRequest):
    success = grid_manager.add_vehicle(req.row, req.col, req.car_id)
    if not success:
        raise HTTPException(status_code=400, detail="Cannot add vehicle here. Make sure the slot is a free green slot.")
    return get_grid_state()

@app.post("/remove-vehicle-by-id")
def remove_vehicle_by_id(req: RemoveVehicleByIdRequest):
    success = grid_manager.remove_vehicle_by_id(req.car_id)
    if not success:
        raise HTTPException(status_code=400, detail=f"Vehicle with ID {req.car_id} not found.")
    return get_grid_state()




@app.post("/run-search")
def run_search(req: SearchRequest):
    if not grid_manager.grid or not grid_manager.slots:
        raise HTTPException(status_code=400, detail="Grid not initialized. Call /generate-grid first.")
        
    start = grid_manager.start_pos
    grid = grid_manager.grid
    
    if req.algorithm == "bfs":
        res = bfs(grid, start)
    elif req.algorithm == "dfs":
        res = dfs(grid, start)
    elif req.algorithm == "greedy":
        res = greedy_bfs(grid, start)
    elif req.algorithm == "astar":
        res = a_star(grid, start)

    else:
        raise HTTPException(status_code=400, detail="Unknown algorithm")
        
    return res

@app.get("/compare-algorithms")
def compare_algorithms():
    if not grid_manager.grid or not grid_manager.slots:
        raise HTTPException(status_code=400, detail="Grid not initialized.")
        
    start = grid_manager.start_pos
    grid = grid_manager.grid
    
    results = {
        "bfs": bfs(grid, start),
        "dfs": dfs(grid, start),
        "greedy": greedy_bfs(grid, start),
        "astar": a_star(grid, start)
    }
    return results

@app.post("/predict-availability")
def predict_availability(req: PredictRequest):
    # Use live occupancy
    occupancy = grid_manager.get_occupancy_rate()
    result = ml_manager.predict_availability(
        req.time_of_day, 
        req.day_of_week, 
        occupancy, 
        req.model_name
    )
    if not result:
        raise HTTPException(status_code=400, detail="Model prediction failed or model not found.")
    result["live_occupancy"] = occupancy
    return result

@app.post("/generate-plots")
def generate_plots():
    try:
        import subprocess
        script_path = os.path.join(os.path.dirname(__file__), "ml", "visualize_results.py")
        subprocess.run(["python", script_path], check=True)
        return {"message": "Plots generated successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to generate plots: {str(e)}")

