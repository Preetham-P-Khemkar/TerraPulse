"""TerraPulse - FastAPI backend (Early Landslide Warning System)."""

import csv
import glob
import json
import os
import shutil
import threading
import time
from datetime import datetime

import joblib
import pandas as pd
import serial
import serial.tools.list_ports
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# _label is the SAME rule set the ML model was trained on -> single source of truth
from train_model import retrain_from_csv, _label

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "model.pkl")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")
DATA_DIR = os.path.join(BASE_DIR, "data")
STATIC_DIR = os.path.join(BASE_DIR, "static")
INDEX_PATH = os.path.join(BASE_DIR, "index.html")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

FEATURES = ["moisture_pct", "tilt_deg", "tilt_rate", "vibration_g"]
STATUS_TEXT = {0: "Normal", 1: "Watch", 2: "Warning", 3: "Alert"}
BAUD = 115200
STALE_AFTER_S = 3      # LIVE mode: no valid line for this long -> "NO DATA"
RESEND_EVERY_S = 5     # re-send the alert level so a rebooted ESP32 catches up
SIM_CREEP_MIN_RATE = 0.8   # simulator: tilt angle only accumulates when rate >= this (deg/min);
                           # below it the rate is treated as sensor noise, so "Safe" never drifts

app = FastAPI(title="TerraPulse API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)
# Chart.js is served locally from ./static so the dashboard works without internet
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

lock = threading.RLock()

state = {
    "mode": "SIMULATION",
    "port": "SIMULATION",
    "moisture_pct": 20.0,
    "tilt_deg": 1.0,
    "tilt_rate": 0.0,
    "vibration_g": 0.02,
    "ml_level": 0,
    "rule_level": 0,
    "final_level": 0,
    "ml_confidence": 0.0,
    "last_rx": 0.0,
}

recording = {"active": False, "file": None, "writer": None, "filename": "",
             "rows": 0, "condition": ""}

model = None
ser = None
last_sent_level = None


# ---------- Model & safety logic ----------
def load_model():
    global model
    with open(MODEL_PATH, "rb") as f:
        new_model = joblib.load(f)
    with lock:
        model = new_model


def rule_level(m, tilt, rate, vib):
    """Rule-based level. Uses the exact thresholds from train_model._label."""
    return int(_label(m, rate, vib, tilt))


def evaluate():
    """Recompute ml/rule/final levels from current state (call with lock held)."""
    m, t, tr, v = (state[k] for k in FEATURES)
    ml_level, conf = 0, 0.0
    try:
        if model is not None:
            # DataFrame with column names = same format the model was trained on (no sklearn warnings)
            x = pd.DataFrame([[m, t, tr, v]], columns=FEATURES)
            proba = model.predict_proba(x)[0]
            idx = int(proba.argmax())
            ml_level = int(model.classes_[idx])
            conf = float(proba[idx]) * 100.0
    except Exception as e:
        print(f"[model] prediction error: {e}")
    rl = rule_level(m, t, tr, v)
    state["ml_level"] = ml_level
    state["ml_confidence"] = round(conf, 2)
    state["rule_level"] = rl
    state["final_level"] = max(ml_level, rl)


# ---------- Serial helpers ----------
def close_serial():
    global ser, last_sent_level
    if ser is not None:
        try:
            ser.close()
        except Exception:
            pass
    ser = None
    last_sent_level = None


def parse_line(line: str):
    parts = line.strip().split(",")
    if len(parts) != 4:
        return None
    try:
        return [float(p) for p in parts]
    except ValueError:
        return None


# ---------- Recording ----------
def write_row():
    """Write one CSV row (call with lock held)."""
    if not recording["active"] or recording["writer"] is None:
        return
    try:
        recording["writer"].writerow([
            datetime.now().isoformat(timespec="seconds"),
            state["moisture_pct"], state["tilt_deg"],
            state["tilt_rate"], state["vibration_g"],
            state["final_level"],
            state["mode"], recording["condition"],
        ])
        recording["file"].flush()
        recording["rows"] += 1
    except Exception as e:
        print(f"[record] write error: {e}")


# ---------- Background worker ----------
def worker():
    global last_sent_level
    last_log = 0.0
    last_tx = 0.0
    while True:
        try:
            with lock:
                live = state["mode"] == "LIVE" and ser is not None
                port = ser

            if live:
                try:
                    raw = port.readline().decode("utf-8", errors="ignore")
                    values = parse_line(raw) if raw else None
                    if values:
                        with lock:
                            # ignore the line if the port was swapped while we were reading
                            if state["mode"] == "LIVE" and ser is port:
                                (state["moisture_pct"], state["tilt_deg"],
                                 state["tilt_rate"], state["vibration_g"]) = values
                                state["last_rx"] = time.time()
                                evaluate()
                                lvl = state["final_level"]
                                if lvl != last_sent_level or time.time() - last_tx > RESEND_EVERY_S:
                                    port.write(f"{lvl}\n".encode())
                                    last_sent_level = lvl
                                    last_tx = time.time()
                except (serial.SerialException, OSError) as e:
                    print(f"[serial] disconnected: {e}")
                    with lock:
                        # only drop the port if it is still the active one
                        if ser is port:
                            close_serial()
                            state["mode"] = "SIMULATION"
                            state["port"] = "SIMULATION"
                            evaluate()
            else:
                time.sleep(0.05)

            now = time.time()
            if now - last_log >= 1.0:
                last_log = now
                with lock:
                    # Simulation only: tilt angle = tilt angle + rate (deg/min) / 60 each second,
                    # so a high tilt rate makes the slope visibly tilt more (capped at 45 deg)
                    if state["mode"] == "SIMULATION" and state["tilt_rate"] >= SIM_CREEP_MIN_RATE:
                        state["tilt_deg"] = min(45.0, round(state["tilt_deg"] + state["tilt_rate"] / 60.0, 3))
                        evaluate()
                    write_row()

        except Exception as e:
            print(f"[worker] error: {e}")
            time.sleep(0.5)


# ---------- Schemas ----------
class ConnectReq(BaseModel):
    port: str


class SimReq(BaseModel):
    moisture_pct: float
    tilt_deg: float
    tilt_rate: float
    vibration_g: float


class RecReq(BaseModel):
    condition: str = "unlabelled"


# ---------- Startup ----------
@app.on_event("startup")
def startup():
    try:
        load_model()
    except Exception as e:
        print(f"[startup] could not load model: {e}")
    with lock:
        evaluate()
    threading.Thread(target=worker, daemon=True).start()


# ---------- Endpoints ----------
@app.get("/")
def index():
    return FileResponse(INDEX_PATH)


@app.get("/api/ports")
def list_ports():
    found = {p.device for p in serial.tools.list_ports.comports()}
    # macOS: CH340 / CP210x / native USB-CDC boards show up under these names
    for pattern in ("/dev/cu.usb*", "/dev/cu.wch*", "/dev/cu.SLAB*"):
        found.update(glob.glob(pattern))
    skip = ("Bluetooth", "debug-console", "/dev/tty.")
    return {"ports": sorted(p for p in found if not any(s in p for s in skip))}


@app.post("/api/connect")
def connect(req: ConnectReq):
    global ser, last_sent_level

    with lock:
        close_serial()
        state["mode"] = "SIMULATION"
        state["port"] = "SIMULATION"
        if req.port.upper() == "SIMULATION":
            evaluate()
            return {"status": "connected", "mode": "SIMULATION", "port": "SIMULATION"}
    if not req.port:
        raise HTTPException(status_code=400, detail="No USB port selected")

    # Open the port OUTSIDE the lock so the dashboard keeps updating meanwhile
    try:
        new_ser = serial.Serial(req.port, BAUD, timeout=1)
        time.sleep(2)                 # ESP32-S3 may reset when the port opens
        new_ser.reset_input_buffer()  # drop boot-log garbage
    except (serial.SerialException, OSError) as e:
        raise HTTPException(
            status_code=400,
            detail=f"Cannot open {req.port}: {e}. Close Arduino Serial Monitor and try again.")

    with lock:
        close_serial()
        ser = new_ser
        last_sent_level = None
        state["mode"] = "LIVE"
        state["port"] = req.port
        state["last_rx"] = time.time()
    return {"status": "connected", "mode": "LIVE", "port": req.port}


@app.get("/api/live")
def live():
    with lock:
        is_live = state["mode"] == "LIVE"
        return {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "moisture_pct": state["moisture_pct"],
            "tilt_deg": state["tilt_deg"],
            "tilt_rate": state["tilt_rate"],
            "vibration_g": state["vibration_g"],
            "ml_level": state["ml_level"],
            "rule_level": state["rule_level"],
            "final_level": state["final_level"],
            "status_text": STATUS_TEXT[state["final_level"]],
            "ml_confidence": state["ml_confidence"],
            "is_recording": recording["active"],
            "mode": state["mode"],
            "port": state["port"],
            "stale": is_live and (time.time() - state["last_rx"] > STALE_AFTER_S),
        }


@app.post("/api/simulate")
def simulate(req: SimReq):
    with lock:
        if state["mode"] == "LIVE":
            raise HTTPException(status_code=409, detail="Switch to SIMULATION first")
        state["mode"] = "SIMULATION"
        state["moisture_pct"] = req.moisture_pct
        state["tilt_deg"] = req.tilt_deg
        state["tilt_rate"] = req.tilt_rate
        state["vibration_g"] = req.vibration_g
        evaluate()
        return {"status": "ok", "final_level": state["final_level"]}


@app.post("/api/record/start")
def record_start(req: RecReq = RecReq()):
    with lock:
        if recording["active"]:
            return {"status": "recording", "filename": recording["filename"]}
        name = f"trial_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        f = open(os.path.join(DATA_DIR, name), "w", newline="")
        w = csv.writer(f)
        w.writerow(["timestamp", *FEATURES, "alert_level", "mode", "condition"])
        recording.update(active=True, file=f, writer=w, filename=name, rows=0,
                         condition=(req.condition or "unlabelled")[:40])
        return {"status": "recording", "filename": name}


@app.post("/api/record/stop")
def record_stop():
    with lock:
        name, rows = recording["filename"], recording["rows"]
        if recording["file"]:
            try:
                recording["file"].close()
            except Exception:
                pass
        recording.update(active=False, file=None, writer=None)
        return {"status": "stopped", "filename": name, "rows_saved": rows}


@app.get("/api/metrics")
def metrics():
    try:
        with open(METRICS_PATH) as f:
            data = json.load(f)
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"metrics.json unavailable: {e}")
    data.pop("trained_at", None)   # training date/time is intentionally not shown anywhere
    return data


# plain "def" (not async): FastAPI runs it in a thread, so /api/live keeps answering while training
@app.post("/api/retrain")
def retrain(file: UploadFile = File(...)):
    name = f"upload_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    path = os.path.join(DATA_DIR, name)
    with open(path, "wb") as f:
        f.write(file.file.read())
    # keep a one-time backup of the baseline model + metrics so a bad retrain can be undone
    for p in (MODEL_PATH, METRICS_PATH):
        if os.path.exists(p) and not os.path.exists(p + ".baseline"):
            shutil.copy(p, p + ".baseline")
    try:
        result = retrain_from_csv(path)
        load_model()
        with lock:
            evaluate()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Retrain failed: {e}")
    result.pop("trained_at", None)
    return result


if __name__ == "__main__":
    import uvicorn
    # 127.0.0.1 = only this laptop can reach the API (safer on a shared college network)
    uvicorn.run("server:app", host="127.0.0.1", port=8000, reload=False)
