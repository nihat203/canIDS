import numpy as np
import pandas as pd

def gen_periodic_ids():

    return {
        0x120: 0.010,
        0x121: 0.020,
        0x220: 0.020,
        0x221: 0.050,
        0x320: 0.100,
        0x420: 0.050,
        0x700: 0.200,
    }

def payload_benign(can_id, state):

    speed = state["speed"]
    rpm = state["rpm"]
    soc = state["soc"]

    speed = np.clip(speed + np.random.normal(0, 0.2), 0, 160)
    rpm = np.clip(rpm + 15*(speed/160) + np.random.normal(0, 20), 600, 4500)
    soc = np.clip(soc - 0.0005*speed + np.random.normal(0, 0.01), 0.1, 0.95)

    state.update({"speed": speed, "rpm": rpm, "soc": soc})

    b0 = int(speed) & 0xFF
    b1 = int(rpm) & 0xFF
    b2 = (int(rpm) >>8) & 0xFF
    b3 = int(soc * 255) & 0xFF

    b4 = np.random.randint(0, 256)
    b5 = np.random.randint(0, 256)
    b6 = np.random.randint(0, 256)
    b7 = np.random.randint(0, 256)

    return np.array([b0, b1, b2, b3, b4, b5, b6, b7], dtype=np.uint8), state

def inject_attack_frames(t, attack_type, benign_ids):

    if attack_type == "injection":

        can_id = np.random.choice(list(range(0x600, 0x7FF)))
        payload = np.random.randint(0, 256, size=8, dtype=np.uint8)
    elif attack_type == "spoofing":

        can_id = np.random.choice(benign_ids)
        payload = np.full(8, 0x7F, dtype=np.uint8)
    elif attack_type == "flooding":

        can_id = 0x000
        payload = np.zeros(8, dtype=np.uint8)
    elif attack_type == "replay":

        can_id = np.random.choice(benign_ids)
        payload = np.random.randint(0, 256, size=8, dtype=np.uint8)
    else:
        raise ValueError("Unknown attack_type")
    return can_id, payload

def generate_synthetic_can(duration_s=3600, seed=7):
    np.random.seed(seed)

    periodic = gen_periodic_ids()
    benign_ids = list(periodic.keys())

    attacks = [
        (310, 370, "injection", 120),
        (450, 540, "spoofing", 40),
        (610, 655, "flooding", 1800),
        (900, 960, "replay", 80),
    ]

    state = {"speed": 30.0, "rpm": 1200.0, "soc": 0.75}

    events = []
    for can_id, period in periodic.items():
        times = np.arange(0, duration_s, period)
        events.append(pd.DataFrame({"t": times, "can_id": can_id}))
    base = pd.concat(events, ignore_index=True).sort_values("t").reset_index(drop=True)

    payloads = []
    for _, row in base.iterrows():
        p, state = payload_benign(int(row["can_id"]), state)
        payloads.append(p)
    base["dlc"] = 8
    base["payload"] = payloads
    base["label"] = 0
    base["attack_type"] = "benign"

    injected_rows = []
    for (a0, a1, atype, rate_hz) in attacks:
        count = int((a1 - a0) * rate_hz)
        ts = np.random.uniform(a0, a1, size=count)
        for t in ts:
            cid, p = inject_attack_frames(t, atype, benign_ids)
            injected_rows.append((t, cid, 8, p, 1, atype))

    inj = pd.DataFrame(injected_rows, columns=["t", "can_id", "dlc", "payload", "label", "attack_type"])

    replay_src = base[(base["t"] >= 120) & (base["t"] < 150)].sample(5000, random_state=seed)
    replay = replay_src.copy()
    replay["t"] = replay["t"] + 800
    replay["label"] = 1
    replay["attack_type"] = "replay"

    df = pd.concat([base, inj, replay], ignore_index=True).sort_values("t").reset_index(drop=True)

    df["data_hex"] = df["payload"].apply(lambda b: " ".join(f"{item:02X}" for item in b))
    df = df.drop(columns=["payload"])

    return df
