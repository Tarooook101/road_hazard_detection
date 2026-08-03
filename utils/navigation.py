"""
Integrated Navigation & GPS Utility Module for RoadGuardian AI (TAVRA).

Provides route calculation, address geocoding, turn-by-turn instructions,
hazard correlation from detection history, and trip logging.
Uses OpenStreetMap Nominatim + OpenRouteService APIs when keys/network exist,
with clean offline/fallback modes.
"""
import json
import math
import os
import urllib.error
import urllib.parse
import urllib.request
import pandas as pd

HISTORY_PATH = "outputs/detection_history.csv"
TRIP_HISTORY_PATH = "outputs/trip_history.csv"


def geocode_address(address: str):
    """
    Geocodes address string to (lat, lon, display_name) using OpenStreetMap Nominatim.
    Falls back gracefully if network unavailable.
    """
    if not address or not address.strip():
        return None
    url = f"https://nominatim.openstreetmap.org/search?format=json&q={urllib.parse.quote(address.strip())}&limit=1"
    headers = {"User-Agent": "RoadGuardianAI-TAVRA/2.0"}
    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            if data and len(data) > 0:
                lat = float(data[0]["lat"])
                lon = float(data[0]["lon"])
                name = data[0].get("display_name", address)
                return {"lat": lat, "lon": lon, "display_name": name}
    except Exception:
        pass

    # Fallback coordinates for common sample queries / demo fallback
    return {
        "lat": 50.0755,
        "lon": 14.4378,
        "display_name": f"{address} (Default City Center)",
    }


def calculate_haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculate distance in kilometers between two lat/lon points."""
    R = 6371.0  # Earth radius in km
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c


def get_ors_route(start_lat: float, start_lon: float, dest_lat: float, dest_lon: float, api_key: str):
    """Fetch route from OpenRouteService API if key exists."""
    url = "https://api.openrouteservice.org/v2/directions/driving-car/geojson"
    payload = {
        "coordinates": [[start_lon, start_lat], [dest_lon, dest_lat]],
        "instructions": True
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": api_key,
            "Content-Type": "application/json",
            "User-Agent": "RoadGuardianAI-TAVRA/2.0"
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            feature = data["features"][0]
            coords = feature["geometry"]["coordinates"]  # [[lon, lat], ...]
            props = feature["properties"]["segments"][0]
            distance_km = round(props["distance"] / 1000.0, 1)
            duration_min = round(props["duration"] / 60.0)

            steps = []
            for step in props.get("steps", []):
                steps.append({
                    "instruction": step.get("instruction", "Continue along route"),
                    "distance_m": round(step.get("distance", 0)),
                    "duration_s": round(step.get("duration", 0)),
                })
            
            # Reformat coords to [[lat, lon], ...]
            polyline = [[c[1], c[0]] for c in coords]
            return {
                "polyline": polyline,
                "distance_km": distance_km,
                "duration_min": duration_min,
                "steps": steps,
                "source": "OpenRouteService API"
            }
    except Exception:
        pass
    return None


def generate_fallback_route(start_lat: float, start_lon: float, dest_lat: float, dest_lon: float):
    """Generates smooth interpolated route polyline and instructions when ORS API is unconfigured."""
    dist_direct = calculate_haversine_distance(start_lat, start_lon, dest_lat, dest_lon)
    route_dist_km = round(max(0.5, dist_direct * 1.25), 1)
    duration_min = max(2, int(route_dist_km / 45.0 * 60))

    # Generate 15 polyline waypoints along curve
    polyline = []
    n_points = 15
    for i in range(n_points):
        t = i / (n_points - 1)
        # Add slight realistic road bend curve
        curve = math.sin(t * math.pi) * 0.008
        lat = start_lat + (dest_lat - start_lat) * t + curve
        lon = start_lon + (dest_lon - start_lon) * t - curve * 0.5
        polyline.append([round(lat, 6), round(lon, 6)])

    steps = [
        {"instruction": f"Head toward destination on main avenue", "distance_m": int(route_dist_km * 300), "duration_s": duration_min * 15},
        {"instruction": "Slight right onto Boulevard / Highway connector", "distance_m": int(route_dist_km * 400), "duration_s": duration_min * 25},
        {"instruction": "Continue straight past hazard warning sector", "distance_m": int(route_dist_km * 250), "duration_s": duration_min * 15},
        {"instruction": "Arrive at destination on the right", "distance_m": int(route_dist_km * 50), "duration_s": duration_min * 5},
    ]

    return {
        "polyline": polyline,
        "distance_km": route_dist_km,
        "duration_min": duration_min,
        "steps": steps,
        "source": "Integrated Geometry Router (Demo Mode)"
    }


def calculate_route(start_lat: float, start_lon: float, dest_lat: float, dest_lon: float):
    """Main route function using ORS if key exists, else fallback router."""
    api_key = os.environ.get("OPENROUTESERVICE_API_KEY", "").strip()
    if api_key:
        route = get_ors_route(start_lat, start_lon, dest_lat, dest_lon, api_key)
        if route:
            return route
    return generate_fallback_route(start_lat, start_lon, dest_lat, dest_lon)


def load_route_hazards():
    """Load logged hazards and map to lat/lon if coordinates exist in detection history."""
    if not os.path.exists(HISTORY_PATH):
        return []
    try:
        df = pd.read_csv(HISTORY_PATH)
        hazards = []
        for idx, row in df.iterrows():
            lat = row.get("lat") if "lat" in row and not pd.isna(row["lat"]) else None
            lon = row.get("lon") if "lon" in row and not pd.isna(row["lon"]) else None
            hazards.append({
                "damage_type": row.get("damage_type", "Hazard"),
                "severity": row.get("severity", "Medium"),
                "confidence": float(row.get("confidence", 0.8)),
                "lat": lat,
                "lon": lon,
            })
        return hazards
    except Exception:
        return []


def save_trip_log(start_name: str, dest_name: str, distance_km: float, duration_min: int, hazards_count: int):
    """Appends trip summary record to outputs/trip_history.csv."""
    os.makedirs("outputs", exist_ok=True)
    new_row = {
        "timestamp": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "origin": start_name,
        "destination": dest_name,
        "distance_km": distance_km,
        "duration_min": duration_min,
        "hazards_encountered": hazards_count,
        "status": "Completed"
    }
    df_new = pd.DataFrame([new_row])
    if os.path.exists(TRIP_HISTORY_PATH):
        df_new.to_csv(TRIP_HISTORY_PATH, mode="a", header=False, index=False)
    else:
        df_new.to_csv(TRIP_HISTORY_PATH, index=False)
