import logging
import sys
import warnings
from pathlib import Path
from dask.cli import save_config
import xarray as xr
import pandas as pd
import yaml

from dotenv import load_dotenv

from veriflow import run_pipeline
from veriflow.constants import VERSION
from veriflow.pipeline import load_config

# add project root (parent of notebook folder) to path
sys.path.append(str(Path("..").resolve()))


from tree_plots import (
    plot_score_vs_lead_time,
    forecast_timeseries_plot,
    get_pair_dataset,
    reanalysis_timeseries_plot
)

# Reload automatically
#%load_ext autoreload
#%autoreload 2

load_dotenv(dotenv_path="tutorial.env", override=True)

base_config = Path("config")
base_config.exists()
print(base_config)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logging.info(f"Running Veriflow version {VERSION}")

# define period for verification and add this as input in the configuration files
verification_start = "2026-12-05T00:00:00Z"
verification_end = "2026-12-11T00:00:00Z"

# get data for each location
locations = ["K01_305_Hopw01", "L04_038", "L06_342", "L10_064", "L11_561"]

number_of_locations = 0
for location in locations:
    config_file = base_config / f"{location}.yaml"

    if config_file.exists():
        # change verification period in the configuration file
        with open(config_file, "r") as file:
            data = yaml.safe_load(file)

        data["general"]["verification_period"]["start"] = verification_start
        data["general"]["verification_period"]["end"] = verification_end

        with open(config_file, "w") as file:
            yaml.safe_dump(data, file)
        # run the pipeline for the current location
        try:
            if number_of_locations == 0:
                dt = run_pipeline((config_file, "yaml"))
            else:
                dt2 = run_pipeline((config_file, "yaml"))
                if number_of_locations == 1:
                    dt_combined = xr.concat([dt, dt2], dim="station")
                else:
                    dt_combined = xr.concat([dt_combined, dt2], dim="station")
            logging.info(f"Successfully ran pipeline for {location}")
        except Exception as e:
            logging.error(f"Failed to run pipeline for {location}: {e}")
            continue
        number_of_locations += 1
    else:
        logging.warning(f"Config file for {location} does not exist: {config_file}")



ds = dt_combined.veriflow.get_aligned_input(dt_combined.veriflow.verification_pairs[0])["observations"].to_dataset()


stations = ds.coords["station"].values
lead_times = ds.coords["lead_time"].values

# get period of verification out of ds in format "YYYY-MM-DD HH:MM"
verification_start_ds = pd.Timestamp(ds.coords["forecast_reference_time"].values[0]).strftime("%d-%m-%Y %H:%M")
verification_end_ds = pd.Timestamp(ds.coords["forecast_reference_time"].values[-1]).strftime("%d-%m-%Y %H:%M")
logging.info(f"Verification period: {verification_start_ds} to {verification_end_ds}")

lead_times_hours = [str(lt.astype("timedelta64[h]")) for lt in lead_times]
logging.info(f"Stations: {stations}")
logging.info(f"GDPS Lead times (hours): {lead_times_hours}")

logging.info("Generating plots of forecast timeseries and score vs lead time")

logging.disable(logging.CRITICAL)
# Generate plots for each location
for i in range(stations.shape[0]):
     fig =forecast_timeseries_plot(dt_combined, station=stations[i])

     # Save the figure for the current station in results folder without logging info
     fig.write_image(f"results/forecast_timeseries_{stations[i]}.png")

# mae vs lead time plot
fig_mean_error = plot_score_vs_lead_time(dt_combined, score_name="continuous_scores", score_var="mae", stations=stations)
fig_mean_error.write_image("results/score_vs_lead_time_mean_error.png")

# NSE vs lead time plot
fig_nse = plot_score_vs_lead_time(dt_combined, score_name="continuous_scores", score_var="nse", stations=stations)
fig_nse.write_image("results/score_vs_lead_time_nse.png")


# Additive bias vs lead time plot
fig_additive_bias = plot_score_vs_lead_time(dt_combined, score_name="continuous_scores", score_var="additive_bias", stations=stations)
fig_additive_bias.write_image("results/score_vs_lead_time_additive_bias.png")

# MSE vs lead time plot
fig_mse = plot_score_vs_lead_time(dt_combined, score_name="continuous_scores", score_var="mse", stations=stations)
fig_mse.write_image("results/score_vs_lead_time_mse.png")
logging.disable(logging.NOTSET)

logging.info("Finished generating all plots")

# generate the index html with start and end of verification period
index_html_content = f"""
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>VMM LSTM Results</title>
  <style>
    body {{
      max-width: 1200px;
      margin: 0 auto;
      padding: 2rem;
      color: #222;
      font-family: system-ui, sans-serif;
    }}

    .plots {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(min(100%, 480px), 1fr));
      gap: 1.5rem;
    }}

    figure {{
      margin: 0;
    }}

    img {{
      display: block;
      width: 100%;
      height: auto;
    }}

    figcaption {{
      margin-top: 0.5rem;
      font-weight: 600;
    }}

    section + section {{
      margin-top: 3rem;
    }}
  </style>
</head>
<body>
  <main>
    <h1>VMM LSTM Results</h1>
    <p>Verification period: {verification_start} to {verification_end}</p>

    <section aria-labelledby="scores-heading">
      <h2 id="scores-heading">Scores vs. lead time</h2>
      <div class="plots">
        <figure>
          <img src="score_vs_lead_time_additive_bias.png" alt="Additive bias vs. lead time">
          <figcaption>Additive bias</figcaption>
        </figure>
        <figure>
          <img src="score_vs_lead_time_mean_error.png" alt="Mean absolute error vs. lead time">
          <figcaption>Mean absolute error</figcaption>
        </figure>
        <figure>
          <img src="score_vs_lead_time_mse.png" alt="Mean squared error vs. lead time">
          <figcaption>Mean squared error</figcaption>
        </figure>
        <figure>
          <img src="score_vs_lead_time_nse.png" alt="Nash-Sutcliffe efficiency vs. lead time">
          <figcaption>Nash-Sutcliffe efficiency</figcaption>
        </figure>
      </div>
    </section>

    <section aria-labelledby="forecast-heading">
      <h2 id="forecast-heading">Forecast time series</h2>
      <div class="plots">
        <figure>
          <img src="forecast_timeseries_K01_305_Hopw01.png" alt="Forecast time series for station K01_305_Hopw01">
          <figcaption>K01_305_Hopw01</figcaption>
        </figure>
        <figure>
          <img src="forecast_timeseries_L04_038.png" alt="Forecast time series for station L04_038">
          <figcaption>L04_038</figcaption>
        </figure>
        <figure>
          <img src="forecast_timeseries_L06_342.png" alt="Forecast time series for station L06_342">
          <figcaption>L06_342</figcaption>
        </figure>
        <figure>
          <img src="forecast_timeseries_L10_064.png" alt="Forecast time series for station L10_064">
          <figcaption>L10_064</figcaption>
        </figure>
        <figure>
          <img src="forecast_timeseries_L11_561.png" alt="Forecast time series for station L11_561">
          <figcaption>L11_561</figcaption>
        </figure>
      </div>
    </section>
  </main>
</body>
</html>
"""
with open("results/index.html", "w") as f:
    f.write(index_html_content)


#%%
# 1 locatie
location = "L04_038"
config_file = base_config / f"{location}.yaml"
dt_1 = run_pipeline((config_file, "yaml"))
ds_1 = dt_1.veriflow.get_aligned_input(dt_1.veriflow.verification_pairs[0])["observations"].to_dataset()

stations = ds_1.coords["station"].values
lead_times = ds_1.coords["lead_time"].values

lead_times_hours = [str(lt.astype("timedelta64[h]")) for lt in lead_times]
logging.info(f"Stations: {stations}")
logging.info(f"GDPS Lead times (hours): {lead_times_hours}")

forecast_timeseries_plot(dt_1, station="L04_038")

plot_score_vs_lead_time(dt_1, score_name="continuous_scores", score_var="mae", stations=["L04_038"])

plot_score_vs_lead_time(dt_1, score_name="continuous_scores", score_var="nse", stations=["L04_038"])

plot_score_vs_lead_time(dt_1, score_name="continuous_scores", score_var="additive_bias", stations=["L04_038"])

plot_score_vs_lead_time(dt_1, score_name="continuous_scores", score_var="mse", stations=["L04_038"])


ds = dt.veriflow.get_aligned_input(dt.veriflow.verification_pairs[0])["observations"].to_dataset()

if "station" not in ds.dims:
    ds = ds
if ds.sizes["station"] != 1:
    msg = (
        "forecast_timeseries_plot expects a single station; pass station=... or "
        "pre-select one with ds.sel(station=...) before calling."
    )
    raise ValueError(msg)

ds_without_station = ds.isel(station=0)
ds_without_station = ds_without_station.sortby("forecast_reference_time")
ds_without_station.coords['time']