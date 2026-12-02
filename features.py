import numpy as np

def add_features(d):
    d = d.copy()
    d["temp_diff"] = d["process_temp"] - d["air_temp"]
    d["power"] = d["torque"] * d["rot_speed"] * 2 * np.pi / 60
    return d
