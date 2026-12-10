"""
Décodage des paquets ThinkGear du casque BrainLink Pro
======================================================

Le casque envoie sur sa caractéristique BLE des trames binaires ThinkGear :

    AA AA <longueur> <charge utile> <checksum>

Le checksum vaut ``255 - (somme(charge utile) mod 256)``. La charge utile est
une suite de couples « code / valeur » :

- ``0x02`` qualité du signal (0 = parfait, 200 = perdu)
- ``0x04`` score Attention (0–100)
- ``0x05`` score Méditation (0–100)
- ``0x16`` force du clignement
- ``0x80`` échantillon(s) EEG brut
- ``0x83`` puissances des 8 bandes (24 octets, 3 octets par bande)
- ``0x01`` niveau de batterie

Ce module est volontairement sans dépendance : il peut être testé hors ligne.
Il est utilisé par :mod:`src.brainlink` pour la connexion temps réel.
"""
from __future__ import annotations

from typing import Dict, List

SYNC_BYTE = 0xAA
MAX_PAYLOAD = 169

# Codes ThinkGear
CODE_BATTERY = 0x01
CODE_POOR_SIGNAL = 0x02
CODE_HEART_RATE = 0x03
CODE_ATTENTION = 0x04
CODE_MEDITATION = 0x05
CODE_BLINK = 0x16
CODE_RAW_EEG = 0x80
CODE_EEG_POWER = 0x83


def _signed16(hi: int, lo: int) -> int:
    value = (hi << 8) | lo
    return value - 65536 if value >= 32768 else value


def _signed24(b0: int, b1: int, b2: int) -> int:
    value = (b0 << 16) | (b1 << 8) | b2
    return value - 16777216 if value >= 8388608 else value


def checksum(payload: bytes) -> int:
    """Checksum ThinkGear d'une charge utile."""
    return (255 - (sum(payload) & 0xFF)) & 0xFF


class ThinkGearParser:
    """Analyseur incrémental robuste aux trames incomplètes ou corrompues.

    Exemple ::

        parser = ThinkGearParser()
        events = parser.feed(données_brutes)
        events["raw"]        # échantillons EEG
        events["power"]      # lignes de 8 puissances de bandes
        events["attention"]  # scores Attention
        events["meditation"] # scores Méditation
    """

    def __init__(self) -> None:
        self._buffer = bytearray()
        self.packets = 0
        self.invalid_packets = 0

    def reset(self) -> None:
        self._buffer.clear()
        self.packets = 0
        self.invalid_packets = 0

    # ------------------------------------------------------------------
    def feed(self, data: bytes | bytearray) -> Dict[str, List]:
        """Ajoute des octets reçus et retourne les événements décodés."""
        self._buffer.extend(data)
        events: Dict[str, List] = {
            "raw": [],
            "power": [],
            "attention": [],
            "meditation": [],
            "quality": [],
            "blink": [],
            "battery": [],
            "heart_rate": [],
        }

        # Sécurité mémoire si le flux n'est pas du ThinkGear.
        if len(self._buffer) > 65536:
            del self._buffer[:-4096]

        while True:
            start = self._buffer.find(b"\xaa\xaa")
            if start < 0:
                # Conserver le dernier octet : l'en-tête peut être coupé.
                if len(self._buffer) > 1:
                    del self._buffer[:-1]
                break
            if start > 0:
                del self._buffer[:start]
            if len(self._buffer) < 3:
                break

            payload_len = self._buffer[2]
            if payload_len > MAX_PAYLOAD:
                del self._buffer[0]
                self.invalid_packets += 1
                continue

            total = 3 + payload_len + 1
            if len(self._buffer) < total:
                break

            payload = bytes(self._buffer[3:3 + payload_len])
            received = self._buffer[3 + payload_len]
            if received != checksum(payload):
                del self._buffer[0]
                self.invalid_packets += 1
                continue

            del self._buffer[:total]
            self.packets += 1
            self._decode_payload(payload, events)

        return events

    # ------------------------------------------------------------------
    def _decode_payload(self, payload: bytes, events: Dict[str, List]) -> None:
        i = 0
        n = len(payload)
        while i < n:
            code = payload[i]
            i += 1

            if code < 0x80:
                if i >= n:
                    break
                value = payload[i]
                i += 1
                if code == CODE_POOR_SIGNAL:
                    events["quality"].append(value)
                elif code == CODE_ATTENTION:
                    events["attention"].append(value)
                elif code == CODE_MEDITATION:
                    events["meditation"].append(value)
                elif code == CODE_BLINK:
                    events["blink"].append(value)
                elif code == CODE_BATTERY:
                    events["battery"].append(value)
                elif code == CODE_HEART_RATE:
                    events["heart_rate"].append(value)
                continue

            # Code avec longueur explicite
            if i >= n:
                break
            length = payload[i]
            i += 1
            if i + length > n:
                break
            value = payload[i:i + length]
            i += length

            if code == CODE_RAW_EEG:
                if length == 2:
                    events["raw"].append(_signed16(value[0], value[1]))
                elif length >= 3 and length % 3 == 0:
                    for k in range(0, length, 3):
                        events["raw"].append(_signed24(value[k], value[k + 1], value[k + 2]))

            elif code == CODE_EEG_POWER:
                if length == 24:
                    row = []
                    for band in range(8):
                        p = band * 3
                        row.append((value[p] << 16) | (value[p + 1] << 8) | value[p + 2])
                    events["power"].append(row)


def build_packet(payload: bytes) -> bytes:
    """Construit une trame ThinkGear valide (utile pour les tests)."""
    return b"\xaa\xaa" + bytes([len(payload)]) + payload + bytes([checksum(payload)])


def encode_power(values: List[int]) -> bytes:
    """Encode 8 puissances de bandes en charge utile ThinkGear 0x83."""
    body = bytearray([CODE_EEG_POWER, 24])
    for v in values:
        body.extend(int(v).to_bytes(3, "big"))
    return bytes(body)


def encode_metric(code: int, value: int) -> bytes:
    """Encode un indicateur simple (Attention, Méditation, qualité...)."""
    return bytes([code, int(value) & 0xFF])
