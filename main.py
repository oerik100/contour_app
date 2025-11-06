import os
import tempfile
import zipfile
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import FileResponse
from fastapi.templating import Jinja2Templates
from fastapi.requests import Request
import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
from shapely.geometry import Polygon
import json
import mapclassify

app = FastAPI()
templates = Jinja2Templates(directory="templates")

UPLOAD_DIR = tempfile.gettempdir()
OUTPUT_DIR = tempfile.gettempdir()
uploaded_file_path = None
output_shapefile_path = None
output_geojson_path = None
columns = []

def natural_breaks(values, n_classes=6):
    classifier = mapclassify.NaturalBreaks(values, k=n_classes)
    return classifier.bins

@app.get("/")
async def index(request: Request):
    global columns
    return templates.TemplateResponse("index.html", {
        "request": request,
        "columns": columns,
        "message": ""
    })

@app.post("/upload")
async def upload_file(request: Request, file: UploadFile = File(...)):
    global uploaded_file_path, columns
    temp_path = os.path.join(UPLOAD_DIR, file.filename)
    contents = await file.read()
    with open(temp_path, "wb") as f:
        f.write(contents)

    # If zipped shapefile, extract
    if zipfile.is_zipfile(temp_path):
        with zipfile.ZipFile(temp_path, 'r') as zip_ref:
            extract_dir = tempfile.mkdtemp()
            zip_ref.extractall(extract_dir)
            shp_files = [f for f in os.listdir(extract_dir) if f.endswith(".shp")]
            if not shp_files:
                return templates.TemplateResponse("index.html", {
                    "request": request,
                    "columns": [],
                    "message": "No .shp file found in ZIP"
                })
            uploaded_file_path = os.path.join(extract_dir, shp_files[0])
    else:
        uploaded_file_path = temp_path

    gdf = gpd.read_file(uploaded_file_path)
    columns = [col for col in gdf.columns if np.issubdtype(gdf[col].dtype, np.number)]

    return templates.TemplateResponse("index.html", {
        "request": request,
        "columns": columns,
        "message": "File uploaded successfully. Select column to generate contours."
    })

@app.post("/generate_contours")
async def generate_contours(request: Request, column: str = Form(...)):
    global uploaded_file_path, output_shapefile_path, output_geojson_path
    if not uploaded_file_path:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "columns": columns,
            "message": "No file uploaded."
        })

    gdf = gpd.read_file(uploaded_file_path)
    if column not in gdf.columns:
        return templates.TemplateResponse("index.html", {
            "request": request,
            "columns": columns,
            "message": f"Column '{column}' not found in shapefile."
        })

    # Grid interpolation
    x = gdf.geometry.x
    y = gdf.geometry.y
    z = gdf[column].values

    xi = np.linspace(x.min(), x.max(), 100)
    yi = np.linspace(y.min(), y.max(), 100)
    xi, yi = np.meshgrid(xi, yi)

    from scipy.interpolate import griddata
    zi = griddata((x, y), z, (xi, yi), method='cubic')

    # Natural breaks with 6 levels
    levels = natural_breaks(z, n_classes=6)

    # Generate contours
    cs = plt.contour(xi, yi, zi, levels=levels)
    polygons = []
    values = []

    # Use cs.allsegs instead of cs.collections
    for i, segs in enumerate(cs.allsegs):
        for contour in segs:
            if len(contour) < 3:
                continue
            poly = Polygon(contour)
            if poly.is_valid:
                polygons.append(poly)
                values.append(float(levels[i]))

    # Save GeoDataFrame
    contour_gdf = gpd.GeoDataFrame({column: values}, geometry=polygons, crs=gdf.crs)
    output_shapefile_path = os.path.join(OUTPUT_DIR, "contours.shp")
    output_geojson_path = os.path.join(OUTPUT_DIR, "contours.geojson")

    contour_gdf.to_file(output_shapefile_path)
    contour_gdf.to_file(output_geojson_path, driver="GeoJSON")

    return templates.TemplateResponse("index.html", {
        "request": request,
        "columns": columns,
        "message": "Contours generated successfully!"
    })

@app.get("/download/shapefile")
async def download_shapefile():
    if output_shapefile_path and os.path.exists(output_shapefile_path):
        return FileResponse(output_shapefile_path, media_type="application/octet-stream", filename="contours.shp")
    return {"error": "Shapefile not available."}

@app.get("/download/geojson")
async def download_geojson():
    if output_geojson_path and os.path.exists(output_geojson_path):
        return FileResponse(output_geojson_path, media_type="application/json", filename="contours.geojson")
    return {"error": "GeoJSON not available."}
