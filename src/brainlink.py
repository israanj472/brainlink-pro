"""
Connexion Bluetooth Low Energy au casque BrainLink Pro
======================================================

Le casque expose un service UART Nordic :

- service  : ``6E400001-B5A3-F393-E0A9-E50E24DCCA9E``
- notify   : ``6E400003-B5A3-F393-E0A9-E50E24DCCA9E``

Ce module utilise `bleak` (Windows 10/11, macOS, Linux) pour recevoir les
paquets ThinkGear décodés par :mod:`src.thinkgear`, puis maintient des tampons
glissants consultables par le tableau de bord web et l'interface Tkinter.

Aucune donnée n'est simulée : si le casque n'est pas connecté, les tampons
restent vides et le tableau de bord l'indique clairement.

Utilisation en ligne de commande (diagnostic) :

    python -m src.brainlink --scan
    python -m src.brainlink --monitor
    python -m src.brainlink --monitor --address CC3616327DD4
"""
from __future__ import annotations

import argparse
import asyncio
import threading
import time
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

from src.config import FS_RAW
from src.thinkgear import ThinkGearParser

SERVICE_UUID = "6E400001-B5A3-F393-E0A9-E50E24DCCA9E"
TX_CHARACTERISTIC_UUID = "6E400003-B5A3-F393-E0A9-E50E24DCCA9E"
RX_CHARACTERISTIC_UUID = "6E400002-B5A3-F393-E0A9-E50E24DCCA9E"
DEFAULT_DEVICE_NAME = "brainlink"

RAW_BUFFER_SECONDS = 15
MAX_RAW_POINTS = 900
POWER_BUFFER = 180
INDICATOR_BUFFER = 600


def _quality_label(value: Optional[int]) -> str:
    if value is None:
        return "En attente"
    if value == 0:
        return "Excellent"
    if value <= 25:
        return "Bon"
    if value <= 50:
        return "Moyen"
    if value <= 100:
        return "Faible"
    return "Signal perdu"


class BrainLinkClient:
    """Client BLE non bloquant, utilisable depuis Flask ou Tkinter."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._loop_thread: Optional[threading.Thread] = None
        self._client = None
        self._connect_future = None
        self._session = 0
        self._parser = ThinkGearParser()
        self._stopping = False

        self._status = "disconnected"
        self._error: Optional[str] = None
        self._device_name: Optional[str] = None
        self._address: Optional[str] = None
        self._connected_at: Optional[float] = None
        self._last_data_at: Optional[float] = None

        self._raw: Deque[int] = deque(maxlen=FS_RAW * RAW_BUFFER_SECONDS)
        self._power: Deque[Tuple[float, List[int]]] = deque(maxlen=POWER_BUFFER)
        self._attention: Deque[Tuple[float, int]] = deque(maxlen=INDICATOR_BUFFER)
        self._meditation: Deque[Tuple[float, int]] = deque(maxlen=INDICATOR_BUFFER)
        self._quality: Deque[Tuple[float, int]] = deque(maxlen=INDICATOR_BUFFER)
        self._battery: Optional[int] = None
        self._blink: Optional[int] = None
        self._heart_rate: Optional[int] = None

    # ------------------------------------------------------------------
    # Boucle asyncio dédiée
    # ------------------------------------------------------------------
    def _ensure_loop(self) -> asyncio.AbstractEventLoop:
        with self._lock:
            if self._loop is not None and self._loop.is_running():
                return self._loop
            loop = asyncio.new_event_loop()
            ready = threading.Event()

            def runner() -> None:
                asyncio.set_event_loop(loop)
                loop.call_soon(ready.set)
                loop.run_forever()

            thread = threading.Thread(target=runner, name="BrainLinkBLE", daemon=True)
            thread.start()
            ready.wait(timeout=5)
            self._loop = loop
            self._loop_thread = thread
            return loop

    def _run(self, coro, timeout: Optional[float] = None):
        loop = self._ensure_loop()
        future = asyncio.run_coroutine_threadsafe(coro, loop)
        return future.result(timeout=timeout) if timeout else future.result()

    def _spawn(self, coro) -> None:
        loop = self._ensure_loop()
        self._connect_future = asyncio.run_coroutine_threadsafe(coro, loop)

    # ------------------------------------------------------------------
    # État
    # ------------------------------------------------------------------
    @property
    def status(self) -> str:
        return self._status

    @property
    def is_connected(self) -> bool:
        client = self._client
        return bool(client is not None and getattr(client, "is_connected", False))

    def _set_status(self, status: str, error: Optional[str] = None) -> None:
        with self._lock:
            self._status = status
            self._error = error

    def _reset_buffers(self) -> None:
        with self._lock:
            self._raw.clear()
            self._power.clear()
            self._attention.clear()
            self._meditation.clear()
            self._quality.clear()
            self._parser.reset()
            self._battery = None
            self._blink = None
            self._heart_rate = None
            self._connected_at = None
            self._last_data_at = None

    # ------------------------------------------------------------------
    # Scan
    # ------------------------------------------------------------------
    def scan(self, timeout: float = 8.0) -> List[Dict]:
        """Scanne les périphériques BLE et retourne nom/adresse/RSSI."""
        if self.is_connected:
            return []

        async def _scan() -> List[Dict]:
            previous = self._status
            if previous == "disconnected":
                self._set_status("scanning")
            try:
                from bleak import BleakScanner

                discovered = await BleakScanner.discover(timeout=timeout, return_adv=True)
            finally:
                if not self.is_connected and self._status == "scanning":
                    self._set_status("disconnected")
            found: List[Dict] = []
            for address, item in discovered.items():
                device, adv = item if isinstance(item, tuple) else (item, None)
                name = (
                    getattr(adv, "local_name", None)
                    or getattr(device, "name", None)
                    or ""
                )
                found.append({
                    "name": name,
                    "address": getattr(device, "address", address),
                    "rssi": getattr(adv, "rssi", None) if adv is not None else None,
                    "brainlink": DEFAULT_DEVICE_NAME in name.lower(),
                })
            found.sort(key=lambda d: (not d["brainlink"], -(d["rssi"] or -999), d["name"].lower()))
            return found

        try:
            with self._lock:
                self._error = None
            return self._run(_scan(), timeout=timeout + 20)
        except Exception as exc:  # Bluetooth désactivé, droits, etc.
            self._set_status("disconnected", str(exc))
            return []

    # ------------------------------------------------------------------
    # Connexion / déconnexion
    # ------------------------------------------------------------------
    def start(self, address: Optional[str] = None, name_contains: str = DEFAULT_DEVICE_NAME,
              scan_timeout: float = 10.0) -> None:
        """Lance la connexion en arrière-plan (non bloquant pour Flask)."""
        with self._lock:
            if self._status in ("connecting", "scanning"):
                return
        self._stopping = False
        self._reset_buffers()
        with self._lock:
            self._session += 1
            session = self._session
            self._status = "scanning" if not address else "connecting"
            self._error = None
            self._address = address
            self._device_name = None
        self._spawn(self._connect(address, name_contains, scan_timeout, session))

    async def _find_device(self, name_contains: str, timeout: float):
        from bleak import BleakScanner

        discovered = await BleakScanner.discover(timeout=timeout, return_adv=True)
        devices = []
        for address, item in discovered.items():
            device, adv = item if isinstance(item, tuple) else (item, None)
            local_name = getattr(adv, "local_name", None) if adv is not None else None
            name = local_name or getattr(device, "name", None) or ""
            rssi = getattr(adv, "rssi", None) if adv is not None else None
            devices.append((name, getattr(device, "address", address), rssi, device))
        wanted = name_contains.lower()
        exact = [d for d in devices if d[0].lower() == "brainlink_pro"]
        matches = [d for d in devices if wanted in d[0].lower()]
        candidates = exact or matches
        if not candidates:
            return None
        candidates.sort(key=lambda d: -(d[2] or -999))
        return candidates[0][3]

    async def _connect(self, address: Optional[str], name_contains: str, scan_timeout: float,
                       session: int) -> None:
        from bleak import BleakClient

        try:
            if not address:
                device = await self._find_device(name_contains, scan_timeout)
                if session != self._session:
                    return
                if device is None:
                    raise RuntimeError(
                        "Casque BrainLink Pro introuvable. Allumez le casque, "
                        "activez le Bluetooth Windows et fermez toute autre application connectée."
                    )
                address = device.address
                self._device_name = getattr(device, "name", None)

            with self._lock:
                if session != self._session:
                    return
                self._status = "connecting"
                self._address = address

            client = BleakClient(
                address,
                disconnected_callback=self._on_disconnected,
                timeout=30,
            )
            await client.connect()
            if session != self._session:
                try:
                    await client.disconnect()
                except Exception:
                    pass
                return
            await client.start_notify(TX_CHARACTERISTIC_UUID, self._on_notify)

            with self._lock:
                if session != self._session:
                    return
                self._client = client
                self._status = "connected"
                self._error = None
                self._connected_at = time.time()
                self._last_data_at = None
                if not self._device_name:
                    self._device_name = "BrainLink Pro"
            await asyncio.sleep(0.1)

        except Exception as exc:
            with self._lock:
                if session != self._session:
                    return
                self._client = None
                self._status = "error"
                self._error = str(exc)

    def stop(self) -> None:
        """Déconnecte proprement le casque."""
        self._stopping = True
        with self._lock:
            self._session += 1
            future = self._connect_future
        if future is not None:
            try:
                future.cancel()
            except Exception:
                pass
        try:
            if self._loop is not None:
                future = asyncio.run_coroutine_threadsafe(self._disconnect(), self._loop)
                try:
                    future.result(timeout=8)
                except Exception:
                    pass
        finally:
            with self._lock:
                self._client = None
                self._status = "disconnected"
                self._connected_at = None
            self._stopping = False

    async def _disconnect(self) -> None:
        client = self._client
        if client is None:
            return
        try:
            await client.stop_notify(TX_CHARACTERISTIC_UUID)
        except Exception:
            pass
        try:
            await client.disconnect()
        except Exception:
            pass

    def _on_disconnected(self, _client) -> None:
        if self._stopping:
            return
        with self._lock:
            if self._status == "connected":
                self._status = "disconnected"
                self._error = "Connexion Bluetooth interrompue"
            self._client = None

    # ------------------------------------------------------------------
    # Réception
    # ------------------------------------------------------------------
    def _on_notify(self, _characteristic, data: bytearray) -> None:
        events = self._parser.feed(bytes(data))
        now = time.time()
        with self._lock:
            if events["raw"]:
                self._raw.extend(int(v) for v in events["raw"])
            for row in events["power"]:
                self._power.append((now, [int(v) for v in row]))
            for v in events["attention"]:
                self._attention.append((now, int(v)))
            for v in events["meditation"]:
                self._meditation.append((now, int(v)))
            for v in events["quality"]:
                self._quality.append((now, int(v)))
            if events["battery"]:
                self._battery = int(events["battery"][-1])
            if events["blink"]:
                self._blink = int(events["blink"][-1])
            if events["heart_rate"]:
                self._heart_rate = int(events["heart_rate"][-1])
            if any(events.values()):
                self._last_data_at = now

    # ------------------------------------------------------------------
    # Lecture d'état
    # ------------------------------------------------------------------
    def _latest(self, buf: Deque[Tuple[float, int]]) -> Optional[int]:
        return buf[-1][1] if buf else None

    def snapshot(self) -> Dict:
        """Photographie cohérente des tampons, pour l'API ou l'interface."""
        now = time.time()
        with self._lock:
            raw = list(self._raw)
            power = list(self._power)
            attention = list(self._attention)
            meditation = list(self._meditation)
            quality = list(self._quality)
            status = self._status
            error = self._error
            device = self._device_name
            address = self._address
            connected_at = self._connected_at
            last_data_at = self._last_data_at
            packets = self._parser.packets
            invalid = self._parser.invalid_packets
            battery = self._battery
            blink = self._blink
            heart = self._heart_rate

        if status == "connected" and self._client is not None and not self.is_connected:
            status = "disconnected"

        stride = max(1, len(raw) // MAX_RAW_POINTS)
        raw_ds = raw[::stride]
        raw_t = [round((i * stride - len(raw)) / FS_RAW, 3) for i in range(len(raw_ds))]

        power_t = [round(t - now, 2) for t, _ in power]
        attention_t = [round(t - now, 2) for t, _ in attention]
        meditation_t = [round(t - now, 2) for t, _ in meditation]

        return {
            "ok": True,
            "status": status,
            "connected": status == "connected",
            "error": error,
            "device": device,
            "address": address,
            "connected_seconds": round(now - connected_at, 1) if connected_at else None,
            "last_data_age": round(now - last_data_at, 2) if last_data_at else None,
            "quality": self._latest(quality),
            "quality_label": _quality_label(self._latest(quality)),
            "attention": self._latest(attention),
            "meditation": self._latest(meditation),
            "battery": battery,
            "blink": blink,
            "heart_rate": heart,
            "packets": packets,
            "invalid_packets": invalid,
            "samples": len(raw),
            "power_packets": len(power),
            "fs": FS_RAW,
            "raw": raw_ds,
            "raw_time": raw_t,
            "raw_stride": stride,
            "power": [row for _, row in power],
            "power_time": power_t,
            "attention_series": {
                "time": attention_t,
                "values": [v for _, v in attention],
            },
            "meditation_series": {
                "time": meditation_t,
                "values": [v for _, v in meditation],
            },
        }

    def window(self, seconds: float = 10.0) -> Dict[str, List]:
        """Retourne les paquets de puissance et indicateurs de la fenêtre."""
        now = time.time()
        with self._lock:
            power = [row for t, row in self._power if now - t <= seconds]
            attention = [v for t, v in self._attention if now - t <= seconds]
            meditation = [v for t, v in self._meditation if now - t <= seconds]
            raw = list(self._raw)
        return {
            "power": power,
            "attention": attention,
            "meditation": meditation,
            "raw": raw,
            "seconds": seconds,
        }


# Singleton utilisé par le tableau de bord web (et réutilisable par Tkinter).
client = BrainLinkClient()


# ----------------------------------------------------------------------
# CLI de diagnostic
# ----------------------------------------------------------------------
def _cli() -> int:
    parser = argparse.ArgumentParser(description="Connexion BLE BrainLink Pro")
    parser.add_argument("--scan", action="store_true", help="Scanner les périphériques BLE")
    parser.add_argument("--monitor", action="store_true", help="Afficher les données en direct")
    parser.add_argument("--address", default=None, help="Adresse BLE du casque")
    parser.add_argument("--duration", type=float, default=30.0, help="Durée du monitorage")
    args = parser.parse_args()

    if args.scan:
        print("Scan BLE (8 s)…")
        for d in client.scan(8.0):
            mark = "  ← BrainLink" if d["brainlink"] else ""
            print(f"  {d['address']:<24} {d['name'] or '(sans nom)':<28} RSSI={d['rssi']}{mark}")
        return 0

    if args.monitor:
        client.start(address=args.address)
        t0 = time.time()
        try:
            while time.time() - t0 < args.duration:
                snap = client.snapshot()
                if snap["status"] == "error":
                    print("Erreur :", snap["error"])
                    return 1
                line = (
                    f"statut={snap['status']:<12} "
                    f"qualité={snap['quality']} "
                    f"attention={snap['attention']} "
                    f"méditation={snap['meditation']} "
                    f"échantillons={snap['samples']} "
                    f"paquets={snap['packets']}"
                )
                print(line, flush=True)
                time.sleep(1.0)
        except KeyboardInterrupt:
            pass
        finally:
            client.stop()
        return 0

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
