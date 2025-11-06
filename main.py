# main.py
import os
from fastapi import FastAPI, Request, UploadFile, Form
from fastapi.responses import FileResponse
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import geopandas as gpd
import numpy as np
import matplotlib.pyplot as plt
import mapclassify

app = FastAPI()

# Setup directories
os.makedirs("static/output", exist_ok=True)
os.makedirs("data", exist_ok=True)

templates = Jinja2Templates(directory="templates")
app.mount("/static", StaticFiles(directory="static"), name="static")

uploaded_gdf = None  # store uploaded GeoDataFrame globally


@app.get("/")
def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/upload")
async def upload_file(request: Request, file: UploadFile):
    global uploaded_gdf

    filepath = os.path.join("data", file.filename)
    with open(filepath, "wb") as f:
        f.write(await file.read())

    try:
        uploaded_gdf = gpd.read_file(filepath)
    except Exception as e:
        return {"error": f"Failed to read file: {e}"}

    numeric_columns = [
        col
        for col in uploaded_gdf.columns
        if col != uploaded_gdf.geometry.name
        and np.issubdtype(uploaded_gdf[col].dtype, np.number)
    ]

    return {"columns": numeric_columns}


@app.post("/generate_contours")
async def generate_contours(column: str = Form(...)):
    global uploaded_gdf
    if uploaded_gdf is None:
        return {"error": "No file uploaded."}

    try:
        values = uploaded_gdf[column].dropna()
        classifier = mapclassify.NaturalBreaks(values, k=6)
        breaks = classifier.bins
    except Exception as e:
        return {"error": f"Failed to compute breaks: {e}"}

    fig, ax = plt.subplots()
    try:
        cs = ax.tricontourf(
            uploaded_gdf.geometry.centroid.x,
            uploaded_gdf.geometry.centroid.y,
            uploaded_gdf[column],
            levels=np.concatenate(([values.min()], breaks)),
            cmap="viridis",
        )
        plt.colorbar(cs, ax=ax)
    except Exception as e:
        return {"error": f"Failed to generate contours: {e}"}

    output_png = "static/output/contours.png"
    fig.savefig(output_png)
    plt.close(fig)

    uploaded_gdf["contour_class"] = classifier.find_bin(uploaded_gdf[column])
    output_geojson = "data/contours.geojson"
    uploaded_gdf.to_file(output_geojson, driver="GeoJSON")

    return {"image": output_png, "geojson": "/download/geojson"}


@app.get("/download/geojson")
def download_geojson():
    filepath = "data/contours.geojson"
    if not os.path.exists(filepath):
        return {"error": "GeoJSON file not found."}
    return FileResponse(filepath, media_type="application/json", filename="contours.geojson")
