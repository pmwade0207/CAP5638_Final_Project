#Imports
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, Polygon
import numpy as np
from libpysal.weights import KNN
from esda.getisord import G_Local
from esda.moran import Moran_Local
import geodatasets
from joblib import Parallel, delayed

#Creating Spatial Grid

#Setting base grid
min_lat, max_lat = 41.60, 42.05
min_lon, max_lon = -87.95, -87.50

#Projecting corners
corners = gpd.GeoDataFrame(
    geometry=[Point(min_lon, min_lat), Point(max_lon, max_lat)],
    crs="EPSG:4326"
).to_crs("EPSG:3435")

#Extracting the projected bounds in feet
x_min, y_min, x_max, y_max = corners.total_bounds

cell_size = 2640 #0.5 miles in feet
cols = list(np.arange(x_min, x_max + cell_size, cell_size))
rows = list(np.arange(y_min, y_max + cell_size, cell_size))

polys = []
for x in cols[:-1]:
    for y in rows[:-1]:
        polys.append(Polygon([
            (x, y),
            (x + cell_size, y),
            (x + cell_size, y + cell_size),
            (x, y + cell_size)
        ]))

#Creating initial box grid
grid = gpd.GeoDataFrame({'geometry': polys}, crs = "EPSG:3435")
grid['grid_id'] = grid.index

#Creating Mask
path = geodatasets.get_path("geoda.chicago_commpop")
chicago_boundary = gpd.read_file(path).to_crs("EPSG:3435").dissolve()

#Filter grid to city limits
grid = gpd.sjoin(grid, chicago_boundary[['geometry']], how="inner", predicate="intersects")
grid = grid[['geometry', 'grid_id']].copy()

#Worker Function
def process_year(year, grid_template):
  labels = {1: 'HH', 2: 'LH', 3: 'LL', 4: 'HL', 0: 'None'}

  # Load and clean
  df = pd.read_parquet("chicago_crimes_with_severity.parquet", filters=[('year', '==', str(year))])
  df['latitude'] = pd.to_numeric(df['latitude'], errors='coerce')
  df['longitude'] = pd.to_numeric(df['longitude'], errors='coerce')

  #Filter points to the same box we used for the grid
  df_clean = df[
      (df['latitude'] > 41.60) & (df['latitude'] < 42.05) &
      (df['longitude'] > -87.95) & (df['longitude'] < -87.50)
  ].dropna(subset=['latitude', 'longitude']).copy()

  #Filtering to Chicago's Local CRS by Year
  gdf = gpd.GeoDataFrame(
      df_clean,
      geometry = gpd.points_from_xy(df_clean.longitude, df_clean.latitude),
      crs = "EPSG:4326"
  ).to_crs("EPSG:3435")

  #Linking Crimes to Grid
  gdf = gpd.sjoin(gdf, grid_template, how = "inner", predicate = "within")

  #Spatial Aggregation - by cell
  agg = gdf.groupby(['grid_id']).agg(
      crime_count = ('id', 'count'), #Frequency
      total_severity = ('severity_score', 'sum'), #Severity Total
      avg_severity = ('severity_score', 'mean') #Severity Average
  ).reset_index()

  #Merge current year data back to the grid (to handle empty cells)
  year_subset = grid_template.merge(agg, on = 'grid_id', how = 'left').fillna(0)

  #Spatial Weights (8 nearest neighbors)
  w = KNN.from_dataframe(year_subset, k = 8)

  #Statistical Matrix (Frequency, Total Severity, Avg Severity)
  metrics = ['crime_count', 'total_severity', 'avg_severity']
  for m in metrics:
      #Gi*
      gi = G_Local(year_subset[m], w, transform = 'B', permutations = 999)
      year_subset[f'gi_{m}_z'] = gi.Zs
      year_subset[f'gi_{m}_p'] = gi.p_sim

      #Moran's I
      moran = Moran_Local(year_subset[m], w, permutations = 999)
      year_subset[f'moran_{m}_i'] = moran.Is
      year_subset[f'moran_{m}_p'] = moran.p_sim
      year_subset[f'cluster_{m}'] = moran.q
      year_subset[f'cluster_{m}_label'] = year_subset[f'cluster_{m}'].map(labels)

  year_subset['year'] = year
  return year_subset

if __name__ == "__main__":
  years = range(2006, 2026)

  results = Parallel(n_jobs = 4, verbose = 10)(delayed(process_year)(y, grid) for y in years)

  final_clusters = pd.concat(results)
  final_clusters.to_parquet("chicago_crime_clusters.parquet")
  print("Clustering Completed")