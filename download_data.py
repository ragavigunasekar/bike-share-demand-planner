"""Download the official UCI Bike Sharing Dataset."""
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
ZIP_PATH = DATA / "bike-sharing-dataset.zip"
URL = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

DATA.mkdir(exist_ok=True)
print("Downloading official UCI Bike Sharing Dataset...")
urlretrieve(URL, ZIP_PATH)
with ZipFile(ZIP_PATH) as archive:
    archive.extractall(DATA)
print(f"Dataset ready: {DATA / 'hour.csv'}")
