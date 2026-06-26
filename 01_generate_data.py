"""
=======================================================
Phase 1: Realistic Data Generation
=======================================================
Accurate physical simulation of routes in Rome with:
  - Simplified but realistic road network (real coordinates)
  - Realistic elevation profiles based on Roman topography
  - Physical model of EV battery consumption (Mercedes EQE 350+, 90.6 kWh)
  - Simulated OBD-II logs as in real datasets

Vehicle parameters:
  battery_capacity_kwh = 90.6  | mass_kg      = 2355.0
  Cd                   = 0.22  | A_frontal_m2 = 2.51
  Cr                   = 0.011 | eta_motor    = 0.92
  eta_regen            = 0.60  | aux_power_kw = 0.50

"""

import numpy as np
import pandas as pd
from dataclasses import dataclass
from scipy.ndimage import gaussian_filter1d

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. ROME ROAD NETWORK (real coordinates)
# ─────────────────────────────────────────────
NODES = {
    0:  (41.9029, 12.4964, "Colosseo", 30),
    1:  (41.8952, 12.4822, "Circo_Massimo", 16),
    2:  (41.9000, 12.4833, "Testaccio", 13),
    3:  (41.8933, 12.4756, "Trastevere_S", 18),
    4:  (41.9007, 12.4639, "Trastevere_N", 22),
    5:  (41.9061, 12.4733, "Campo_dei_Fiori", 17),
    6:  (41.9023, 12.4534, "Prati", 28),
    7:  (41.9097, 12.4534, "Castel_S_Angelo", 13),
    8:  (41.9109, 12.4764, "Pantheon", 14),
    9:  (41.9054, 12.4826, "Largo_Argentina", 14),
    10: (41.9143, 12.4906, "Termini", 49),
    11: (41.9205, 12.5113, "Tiburtina", 55),
    12: (41.9341, 12.5197, "Montesacro", 64),
    13: (41.9268, 12.4831, "Nomentana", 72),
    14: (41.9187, 12.4731, "Castro_Pretorio", 52),
    15: (41.9150, 12.5020, "Pigneto", 45),
    16: (41.8982, 12.5155, "Appio_Latino", 62),
    17: (41.8831, 12.4893, "EUR_N", 45),
    18: (41.8703, 12.5041, "EUR_S", 36),
    19: (41.9054, 12.4534, "Borgo", 24),
    20: (41.9182, 12.4534, "Trionfale", 80),
    21: (41.9248, 12.4584, "Monte_Mario", 139),
    22: (41.9318, 12.4741, "Vigna_Clara", 74),
    23: (41.9358, 12.4900, "Parioli_N", 67),
    24: (41.9241, 12.4900, "Parioli_S", 78),
    25: (41.9268, 12.5113, "Salario", 55),
    26: (41.9054, 12.4900, "Gianicolo_base", 25),
    27: (41.8894, 12.4702, "Gianicolense", 65),
    28: (41.8771, 12.4811, "Laurentina", 38),
    29: (41.9143, 12.4534, "Lungotevere", 13),
}

EDGES = [
    (0,  9,  "Via_Sacra", 800, 'primary'),
    (0,  1,  "Viale_Aventino", 1200, 'primary'),
    (1,  2,  "Via_Marmorata", 700, 'secondary'),
    (1,  3,  "Viale_Trastevere_S", 900, 'primary'),
    (2,  3,  "Via_Trastevere", 800, 'secondary'),
    (3,  4,  "Viale_Trastevere", 1100, 'primary'),
    (4,  5,  "Ponte_Sisto", 900, 'secondary'),
    (4,  6,  "Via_della_Lungara", 1500, 'secondary'),
    (5,  8,  "Corso_Vittorio", 800, 'primary'),
    (5,  9,  "Via_del_Gesu", 600, 'secondary'),
    (6,  7,  "Lungotevere_Prati", 1300, 'primary'),
    (6, 19,  "Via_della_Conciliazione", 700, 'primary'),
    (7,  8,  "Lungotevere_N", 1100, 'primary'),
    (7, 20,  "Via_Trionfale", 1200, 'secondary'),
    (8,  9,  "Via_del_Corso_S", 900, 'primary'),
    (8, 14,  "Via_del_Corso_N", 1300, 'primary'),
    (9,  0,  "Via_dei_Fori", 800, 'primary'),
    (9, 10,  "Via_Nazionale", 1500, 'primary'),
    (10, 11, "Via_Tiburtina", 2200, 'primary'),
    (10, 13, "Via_Nomentana_S", 1800, 'primary'),
    (10, 14, "Via_Castro_Pretorio", 700, 'secondary'),
    (10, 15, "Via_Casilina_W", 1900, 'secondary'),
    (11, 12, "Via_Tiburtina_N", 2100, 'secondary'),
    (11, 25, "Via_Salaria_E", 1500, 'secondary'),
    (12, 23, "Via_Nomentana_N", 2400, 'secondary'),
    (13, 23, "Via_Nomentana_N2", 1900, 'secondary'),
    (13, 24, "Via_Parioli", 1200, 'secondary'),
    (14, 24, "Viale_B_Buozzi", 1800, 'secondary'),
    (16,  0, "Via_Appia_N", 2200, 'primary'),
    (16, 17, "Via_Cristoforo_Colombo",  3100, 'primary'),
    (17, 18, "Via_Cristoforo_Colombo_S", 1800, 'primary'),
    (17,  1, "Via_Ostiense_N", 3200, 'primary'),
    (20, 21, "Via_di_Monte_Mario",  1100, 'secondary'),
    (21, 22, "Via_Cassia_S", 1900, 'secondary'),
    (22, 23, "Via_Flaminia_S", 1800, 'secondary'),
    (23, 24, "Via_Salaria_W", 900, 'secondary'),
    (24, 14, "Viale_Regina_Margherita", 1400, 'primary'),
    (25, 23, "Via_Salaria_N", 1200, 'secondary'),
    (26,  4, "Lungotevere_Ripa", 1200, 'secondary'),
    (26,  5, "Ponte_Garibaldi", 600, 'secondary'),
    (27,  3, "Via_Gianicolense_N", 1500, 'secondary'),
    (27, 28, "Via_Gianicolense_S", 1800, 'secondary'),
    (29,  6, "Lungotevere_N2", 1000, 'primary'),
    (29, 20, "Via_Trionfale_S", 700, 'secondary'),
    # Missing edges added because they are used by simulated routes
    # (referenced in ROUTE_TRUE_PATHS)
    (19, 29, "Via_della_Stazione_Vaticana", 990, 'secondary'),  
    (17, 28, "Via_Laurentina", 950, 'secondary'),  
    (11, 15, "Via_Casilina_Vecchia", 980, 'secondary'),  
    (29,  7, "Lungotevere_Castello", 510, 'secondary'),  
    (6,   5, "Via_Giulia", 1700, 'secondary'),  
]

# Edge dictionary for lookup

_EDGE_DIST = {}
for _e in EDGES:
    _EDGE_DIST[(_e[0], _e[1])] = _e[3]
    _EDGE_DIST[(_e[1], _e[0])] = _e[3]

# ─────────────────────────────────────────────
# 2. INTERPOLATED ELEVATION FUNCTION
# ─────────────────────────────────────────────

# Pre-calculated once at module level: avoids recreating the dictionary at every call to get_elevation
_ELEV_COORDS = np.array([(v[0], v[1]) for v in NODES.values()])
_ELEV_VALS = np.array([v[3] for v in NODES.values()], dtype=float)

def get_elevation(lat: float, lon: float) -> float:
    """IDW (Inverse Distance Weighting) interpolation from known nodes."""
    dists = np.sqrt((_ELEV_COORDS[:, 0] - lat)**2 + (_ELEV_COORDS[:, 1] - lon)**2)
    min_d = dists.min()
    if min_d < 1e-6:
        return float(_ELEV_VALS[dists.argmin()])
    weights = 1.0 / dists**2
    base = float(np.dot(weights, _ELEV_VALS) / weights.sum())
    return max(5.0, base + np.random.normal(0, 0.5))


def interpolate_edge_elevations(node_a: int, node_b: int,n_points: int = 10) -> np.ndarray:
    """Elevation profile along an edge with Gaussian smoothing."""
    lat_a, lon_a, _, elev_a = NODES[node_a]
    lat_b, lon_b, _, elev_b = NODES[node_b]
    lats = np.linspace(lat_a, lat_b, n_points)
    lons = np.linspace(lon_a, lon_b, n_points)
    # Vectorized: computes all elevations
    elevations = np.array([get_elevation(la, lo)
                           for la, lo in zip(lats, lons)])
    elevations[0] = elev_a   # force known values at endpoints
    elevations[-1] = elev_b
    elevations = gaussian_filter1d(elevations, sigma=1.5)
    elevations[0] = elev_a
    elevations[-1] = elev_b
    return elevations


# ─────────────────────────────────────────────
# 3. PHYSICAL MODEL OF EV BATTERY CONSUMPTION Mercedes EQE 350+
# ─────────────────────────────────────────────
@dataclass
class EVParams:
    """
    Physical parameters Mercedes EQE 350+.
    """
    battery_capacity_kwh: float = 90.6
    mass_kg: float = 2355.0
    Cd: float = 0.22
    A_frontal_m2: float = 2.51
    Cr: float = 0.011
    eta_motor: float = 0.92
    eta_regen: float = 0.60
    aux_power_kw: float = 0.50
    g: float = 9.81
    rho_air: float = 1.225

EV = EVParams()

def compute_power_kw(speed_ms: float, accel_ms2: float, slope_pct: float, ev: EVParams = EV) -> float:
    """
    Instantaneous power in kW. Positive = consumption, Negative = regeneration.
    Model: P = P_aero + P_roll + P_grade + P_accel + P_aux
    """
    if speed_ms < 0.1:
        return ev.aux_power_kw
    slope_rad = np.arctan(slope_pct / 100.0)
    F_aero = 0.5 * ev.rho_air * ev.Cd * ev.A_frontal_m2 * speed_ms**2
    F_roll = ev.Cr * ev.mass_kg * ev.g * np.cos(slope_rad)
    F_grade = ev.mass_kg * ev.g * np.sin(slope_rad)
    F_accel = ev.mass_kg * accel_ms2
    P_mech = (F_aero + F_roll + F_grade + F_accel) * speed_ms / 1000.0
    P_electric = P_mech / ev.eta_motor if P_mech >= 0 else P_mech * ev.eta_regen
    return P_electric + ev.aux_power_kw


# ─────────────────────────────────────────────
# 4. ROUTE DEFINITION
# ─────────────────────────────────────────────
ROUTES = [
    {"id":"R01","name":"Colosseo→Monte_Mario", "path":[0,9,8,7,6,19,29,20,21],"start_soc":85.0,"avg_speed_kmh":28.0},
    {"id":"R02","name":"Termini→EUR", "path":[10,9,0,1,17,18],        "start_soc":78.0,"avg_speed_kmh":35.0},
    {"id":"R03","name":"Trastevere→Parioli", "path":[3,4,5,8,14,24,23],      "start_soc":92.0,"avg_speed_kmh":25.0},
    {"id":"R04","name":"Tiburtina→Montesacro", "path":[11,12,23,22],            "start_soc":65.0,"avg_speed_kmh":40.0},
    {"id":"R05","name":"Centro_Loop", "path":[0,9,8,5,4,26,5,9,0],    "start_soc":70.0,"avg_speed_kmh":22.0},
    {"id":"R06","name":"EUR→Gianicolense", "path":[18,17,28,27,3],          "start_soc":88.0,"avg_speed_kmh":38.0},
    {"id":"R07","name":"Parioli→Tiburtina", "path":[24,23,25,11,15,10],      "start_soc":55.0,"avg_speed_kmh":32.0},
    {"id":"R08","name":"MonteMario→CampoFiori", "path":[21,20,29,7,6,5],         "start_soc":80.0,"avg_speed_kmh":24.0},
]


# ─────────────────────────────────────────────
# 5. TRIP SIMULATION
# ─────────────────────────────────────────────
def simulate_trip(route: dict, dt_seconds: float = 5.0) -> pd.DataFrame:
    path = route["path"]
    avg_speed = route["avg_speed_kmh"] / 3.6
    current_soc = route["start_soc"]
    records = []
    t = cumulative_energy = 0.0

    for seg_idx in range(len(path) - 1):
        node_a, node_b = path[seg_idx], path[seg_idx + 1]

        # O(1) lookup with pre-built dictionary
        edge_dist = _EDGE_DIST.get((node_a, node_b))
        if edge_dist is None:
            lat1, lon1 = NODES[node_a][0], NODES[node_a][1]
            lat2, lon2 = NODES[node_b][0], NODES[node_b][1]
            edge_dist = np.sqrt(((lat2-lat1)*111000)**2 + ((lon2-lon1)*80000)**2)

        n_elev_pts = max(5, int(edge_dist / 100))
        elevations = interpolate_edge_elevations(node_a, node_b, n_elev_pts)
        lat_a, lon_a = NODES[node_a][0], NODES[node_a][1]
        lat_b, lon_b = NODES[node_b][0], NODES[node_b][1]
        sub_dist = edge_dist / (n_elev_pts - 1)

        n_steps = max(3, int(edge_dist / (avg_speed * dt_seconds)))
        v_max = min(avg_speed * np.random.uniform(0.85, 1.15), 50.0/3.6)
        acc_steps = max(2, n_steps // 6)
        dec_steps = max(2, n_steps // 6)
        cr_steps = max(1, n_steps - acc_steps - dec_steps)

        # Building v_profile with np.concatenate, avoiding list.append in loop
        v_acc = np.linspace(v_max / acc_steps, v_max, acc_steps)
        v_cr = np.clip(v_max + v_max * np.random.normal(0, 0.05, cr_steps), 0.5, 60.0/3.6)
        v_dec = np.linspace(v_max * (dec_steps-1)/dec_steps, 0, dec_steps)
        parts = [v_acc, v_cr]
        if np.random.random() < 0.2:
            parts.append(np.zeros(2))   # traffic light
        parts.append(v_dec)
        v_profile = np.concatenate(parts)

        n_v = len(v_profile)
        for i in range(n_v):
            speed = float(v_profile[i])
            progress = i / max(1, n_v - 1)
            lat = float(lat_a + progress * (lat_b - lat_a))
            lon = float(lon_a + progress * (lon_b - lon_a))
            elev_idx = int(progress * (n_elev_pts - 1))
            elev_idx = min(elev_idx, n_elev_pts - 1)
            elevation = float(elevations[elev_idx])

            if i > 0 and sub_dist > 0:
                prev_idx = max(0, elev_idx - 1)
                delta_elev = float(elevations[elev_idx] - elevations[prev_idx])
                slope = (delta_elev / sub_dist) * 100.0
            else:
                slope = 0.0

            accel = (v_profile[i] - v_profile[i-1]) / dt_seconds if i > 0 else 0.0
            power = compute_power_kw(speed, accel, slope) * (1 + np.random.uniform(-0.02, 0.05))
            energy_kwh = power * (dt_seconds / 3600.0)
            cumulative_energy += energy_kwh
            delta_soc = (energy_kwh / EV.battery_capacity_kwh) * 100.0
            current_soc = max(0.0, min(100.0, current_soc - delta_soc))
            soc_meas = max(0.0, min(100.0, current_soc + np.random.normal(0, 0.3)))

            records.append({
                "route_id": route["id"],
                "route_name": route["name"],
                "timestamp_s": round(t, 1),
                "latitude_deg": round(lat, 6),
                "longitude_deg": round(lon, 6),
                "elevation_m": round(elevation, 1),
                "slope_pct_true": round(slope, 2),
                "speed_kmh": round(speed * 3.6, 1),
                "acceleration_ms2": round(accel, 3),
                "power_kw_true": round(power, 3),
                "soc_pct_measured": round(soc_meas, 2),
                "soc_pct_true": round(current_soc, 3),
                "energy_kwh_cumul": round(cumulative_energy, 4),
                "segment_node_a": node_a,
                "segment_node_b": node_b,
                "segment_name": f"{NODES[node_a][2]}→{NODES[node_b][2]}",
            })
            t += dt_seconds

    return pd.DataFrame(records)


# ─────────────────────────────────────────────
# 6. MAIN
# ─────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 60)
    print("Phase 1: Rome Dataset Generation")
    print("=" * 60)

    all_trips = []
    trip_summary = []

    for route in ROUTES:
        print(f"\nSimulating: [{route['id']}] {route['name']}")
        df = simulate_trip(route)
        all_trips.append(df)

        soc_consumed = route['start_soc'] - df['soc_pct_measured'].iloc[-1]
        print(f"  Samples: {len(df):,} | SOC consumed: {soc_consumed:.1f}% | "
              f"Average slope: {df['slope_pct_true'].abs().mean():.2f}% | "
              f"max: {df['slope_pct_true'].abs().max():.2f}%")

        trip_summary.append({
            "route_id": route["id"],
            "route_name": route["name"],
            "n_samples": len(df),
            "soc_start_pct": route["start_soc"],
            "soc_end_pct": round(df['soc_pct_measured'].iloc[-1], 1),
            "soc_consumed_pct": round(soc_consumed, 1),
            "elevation_start_m": NODES[route['path'][0]][3],
            "elevation_end_m": NODES[route['path'][-1]][3],
            "avg_abs_slope_pct": round(df['slope_pct_true'].abs().mean(), 2),
            "max_abs_slope_pct": round(df['slope_pct_true'].abs().max(), 2),
        })

    df_all = pd.concat(all_trips, ignore_index=True)
    df_all.to_csv('./dataset_trips_rome.csv', index=False)
    pd.DataFrame(trip_summary).to_csv('./dataset_summary.csv', index=False)

    pd.DataFrame([
        {"node_id": k, "lat": v[0], "lon": v[1], "name": v[2], "elevation_m": v[3]}
        for k, v in NODES.items()
    ]).to_csv('./road_network_nodes.csv', index=False)

    pd.DataFrame([
        {"node_a": e[0], "node_b": e[1], "name": e[2], "distance_m": e[3], "type": e[4],
         "elev_a": NODES[e[0]][3], "elev_b": NODES[e[1]][3],
         "slope_pct": round((NODES[e[1]][3] - NODES[e[0]][3]) / e[3] * 100, 2)}
        for e in EDGES
    ]).to_csv('./road_network_edges.csv', index=False)

    print(f"\n{'='*60}")
    print("Datasets saved successfully")
    print("="*60)