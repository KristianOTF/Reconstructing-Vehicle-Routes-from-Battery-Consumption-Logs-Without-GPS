"""
=======================================================
Phase 2: Slope Inference from Battery
=======================================================
Segment-level approach: integrates consumption over ~600m to
reduce sensor noise and estimate the average slope of each
road segment.

Vehicle parameters (Mercedes EQE 350+):
  BATTERY_KWH=90.6, MASS_KG=2355.0, Cd=0.22, A_FRONT=2.51,
  Cr=0.011, ETA_MOTOR=0.92, ETA_REGEN=0.60, AUX_KW=0.50
"""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
import warnings; warnings.filterwarnings('ignore')

# Physical parameters Mercedes EQE 350+ 
BATTERY_KWH = 90.6    # kWh  
MASS_KG = 2355.0  # kg   
Cd = 0.22    #      
A_FRONT = 2.51    # m^2   
Cr = 0.011   #      
ETA_MOTOR = 0.92    #      
ETA_REGEN = 0.60    #      
AUX_KW = 0.50    # kW   
G = 9.81    # m/s^2 
RHO_AIR = 1.225   # kg/m^3


def preprocess_logs(df: pd.DataFrame) -> pd.DataFrame:
    """
    Prepares raw logs: SOC smoothing and delta calculation per segment.

    accel_est computed with groupby to avoid spurious diff() between last
    sample of one route and first of the next.
    """
    df = df.copy().sort_values(['route_id', 'timestamp_s']).reset_index(drop=True)

    # Raw SOC delta (for diagnostics)
    df['delta_soc'] = df.groupby('route_id')['soc_pct_measured'].diff().fillna(0)

    # Estimated acceleration
    def _accel(g):
        v_ms = g['speed_kmh'] / 3.6
        dt   = g['timestamp_s'].diff().fillna(5.0).replace(0, 5.0)
        return (v_ms.diff().fillna(0) / dt).clip(-4, 4)

    df['accel_est'] = df.groupby('route_id', group_keys=False).apply(_accel)

    # Smoothed SOC with rolling window (19 samples, ~95 s)
    # Window increased from 9 to 19: sweep test on 5-31 shows monotonic
    # reduction of slope MAE (2.97% -> 1.85%) with stable correlation
    # (~0.45-0.50). Beyond 19-21 marginal gain flattens out.
    df['soc_smooth'] = df.groupby('route_id')['soc_pct_measured'].transform(
        lambda x: x.rolling(19, center=True, min_periods=1).mean()
    )
    df['delta_soc_s'] = df.groupby('route_id')['soc_smooth'].diff().fillna(0)
    return df


def estimate_segment_slopes(df_route: pd.DataFrame, seg_len_m: float = 600.0, dt: float = 5.0) -> list:
    """
    Estimates the average slope per segments of ~600 m by integrating
    the energy balance and subtracting known contributions
    (aerodynamics, rolling resistance, auxiliaries).
    """
    speed_arr = df_route['speed_kmh'].values
    delta_soc_arr = df_route['delta_soc_s'].values
    has_true = 'slope_pct_true' in df_route.columns
    slope_true_arr = df_route['slope_pct_true'].values if has_true else None
    node_a_arr = df_route['segment_node_a'].values
    node_b_arr = df_route['segment_node_b'].values
    n = len(df_route)

    v_ms = speed_arr / 3.6
    d_arr = v_ms * dt
    e_arr = (-delta_soc_arr / 100.0) * BATTERY_KWH
    ae_arr = 0.5 * RHO_AIR * Cd * A_FRONT * v_ms**2 * d_arr / (ETA_MOTOR * 1e6)

    # Prefix sums: allows range sums [a,b] in O(1)
    cum_d = np.concatenate([[0.0], np.cumsum(d_arr)])
    cum_e = np.concatenate([[0.0], np.cumsum(e_arr)])
    cum_ae = np.concatenate([[0.0], np.cumsum(ae_arr)])
    cum_sp = np.concatenate([[0.0], np.cumsum(speed_arr)])
    cum_tr = (np.concatenate([[0.0], np.cumsum(slope_true_arr)]) if has_true else None)

    segments = []
    seg_start_idx = 0

    for i in range(n):
        seg_dist = cum_d[i + 1] - cum_d[seg_start_idx]

        if seg_dist >= seg_len_m:
            n_samp = i - seg_start_idx + 1
            c_d = seg_dist
            c_e = cum_e[i + 1]  - cum_e[seg_start_idx]
            c_ae = cum_ae[i + 1] - cum_ae[seg_start_idx]
            E_aux = AUX_KW * n_samp * dt / 3600.0
            E_roll = Cr * MASS_KG * G * c_d / (ETA_MOTOR * 1000.0 * 3600.0)
            E_grade_est = c_e - E_aux - c_ae - E_roll
            h_est = E_grade_est * ETA_MOTOR * 1000.0 * 3600.0 / (MASS_KG * G)
            slope_est = (h_est / max(c_d, 1.0)) * 100.0
            avg_speed = (cum_sp[i + 1] - cum_sp[seg_start_idx]) / n_samp
            true_sl = (float((cum_tr[i + 1] - cum_tr[seg_start_idx]) / n_samp) if has_true else np.nan)

            segments.append({
                'dist_m': c_d,
                'slope_est': slope_est,
                'slope_true': true_sl,
                'energy_kwh': c_e,
                'speed_kmh': avg_speed,
                'sample_start': seg_start_idx,
                'sample_end': i,
                'node_a_true': int(node_a_arr[seg_start_idx]),
                'node_b_true': int(node_b_arr[i]),
            })
            seg_start_idx = i + 1

    # Residual segment (if long enough)
    i = n - 1
    c_d = cum_d[n] - cum_d[seg_start_idx]
    if c_d > 200 and (i - seg_start_idx) >= 3:
        n_samp = i - seg_start_idx + 1
        c_e = cum_e[n]  - cum_e[seg_start_idx]
        c_ae = cum_ae[n] - cum_ae[seg_start_idx]
        E_aux = AUX_KW * n_samp * dt / 3600.0
        E_roll = Cr * MASS_KG * G * c_d / (ETA_MOTOR * 1000.0 * 3600.0)
        E_grade_est = c_e - E_aux - c_ae - E_roll
        h_est = E_grade_est * ETA_MOTOR * 1000.0 * 3600.0 / (MASS_KG * G)
        slope_est = (h_est / max(c_d, 1.0)) * 100.0
        avg_speed = (cum_sp[n] - cum_sp[seg_start_idx]) / n_samp
        true_sl = (float((cum_tr[n] - cum_tr[seg_start_idx]) / n_samp) if has_true else np.nan)
        segments.append({
            'dist_m': c_d,
            'slope_est': slope_est,
            'slope_true': true_sl,
            'energy_kwh': c_e,
            'speed_kmh': avg_speed,
            'sample_start': seg_start_idx,
            'sample_end': i,
            'node_a_true': int(node_a_arr[seg_start_idx]),
            'node_b_true': int(node_b_arr[-1]),
        })

    return segments


def run_slope_inference(df_all: pd.DataFrame, seg_len_m: float = 600.0) -> tuple:
    """
    Executes Phase 2 on all routes and returns
    (df_segments, per-route dictionary).
    """
    df = preprocess_logs(df_all)
    all_segs = []
    per_route = {}

    for rid, df_r in df.groupby('route_id'):
        df_r = df_r.reset_index(drop=True)
        segs = estimate_segment_slopes(df_r, seg_len_m=seg_len_m)
        rname = df_r['route_name'].iloc[0]
        for s in segs:
            s['route_id'] = rid
            s['route_name'] = rname
        all_segs.extend(segs)
        per_route[rid] = segs

    df_segs = pd.DataFrame(all_segs)
    valid = df_segs['slope_true'].notna()
    mae = mean_absolute_error(df_segs.loc[valid, 'slope_true'], df_segs.loc[valid, 'slope_est'])
    corr = np.corrcoef(df_segs.loc[valid, 'slope_true'], df_segs.loc[valid, 'slope_est'])[0, 1]

    print(f"\n  Total segments: {len(df_segs)}")
    print(f" Slope MAE:      {mae:.3f}%")
    print(f" Correlation:    {corr:.3f}")
    print(f" Estimated range: [{df_segs['slope_est'].min():.1f}%, " f"{df_segs['slope_est'].max():.1f}%]")

    df_segs.to_csv('./slope_segments.csv', index=False)
    return df_segs, per_route


if __name__ == "__main__":
    print("=" * 60)
    print("Phase 2: Slope Inference")
    print("=" * 60)
    df_all = pd.read_csv('./dataset_trips_rome.csv')
    print(f"Data: {len(df_all):,} samples, {df_all['route_id'].nunique()} routes")

    df_segs, per_route = run_slope_inference(df_all, seg_len_m=600.0)

    print("\nPer route:")
    valid = df_segs['slope_true'].notna()
    for rid, grp in df_segs.groupby('route_id'):
        v = grp['slope_true'].notna()
        mae = mean_absolute_error(grp.loc[v, 'slope_true'], grp.loc[v, 'slope_est'])
        print(f" {rid}: {len(grp)} segments | MAE={mae:.2f}% | "
              f"slope_est=[{grp['slope_est'].min():.1f}, "
              f"{grp['slope_est'].max():.1f}]%")

    print(f"\nSaved: slope_segments.csv")
    print("=" * 60)