"""Non-blocking MQTT IoT bridge for VisionDraw edge telemetry and remote control (LO4)."""

from datetime import datetime, timezone
import json
import queue
from typing import Any, Callable, Dict, List, Optional

try:
    import paho.mqtt.client as mqtt  # type: ignore

    HAS_MQTT = True
except ImportError:
    mqtt = None
    HAS_MQTT = False

try:
    import psutil  # type: ignore

    HAS_PSUTIL = True
except ImportError:
    psutil = None
    HAS_PSUTIL = False

VALID_ACTIONS = {"clear_canvas", "toggle_smart_shapes"}


class IoTBridge:
    """Asynchronous MQTT publisher/subscriber that never blocks the CV/webcam loop."""

    def __init__(
        self,
        broker: str = "broker.hivemq.com",
        port: int = 1883,
        device_id: str = "edge01",
        enabled: bool = False,
        client_factory: Optional[Callable[[], Any]] = None,
    ) -> None:
        self.broker = broker
        self.port = int(port)
        self.device_id = device_id
        self.enabled = bool(enabled)

        self.events_topic = f"visiondraw/{device_id}/events"
        self.telemetry_topic = f"visiondraw/{device_id}/telemetry"
        self.cmd_topic = f"visiondraw/{device_id}/cmd"

        self._cmd_queue: "queue.Queue[Dict[str, Any]]" = queue.Queue()
        self.connected = False
        self._client: Any = None
        self._process = psutil.Process() if HAS_PSUTIL else None
        if HAS_PSUTIL:
            # Prime cpu_percent so subsequent non-blocking calls return a real delta.
            psutil.cpu_percent(interval=None)

        if not self.enabled:
            return

        if client_factory is None and not HAS_MQTT:
            print("[IoT] paho-mqtt is not installed; continuing with IoT bridge disabled.")
            self.enabled = False
            return

        try:
            if client_factory is not None:
                client = client_factory()
            elif hasattr(mqtt, "CallbackAPIVersion"):
                client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
            else:
                client = mqtt.Client()

            client.on_connect = self._on_connect
            client.on_disconnect = self._on_disconnect
            client.on_message = self._on_message
            client.connect_async(self.broker, self.port, keepalive=30)
            client.loop_start()
            self._client = client
            print(
                f"[IoT] MQTT bridge started -> {self.broker}:{self.port} "
                f"(device={self.device_id})"
            )
        except Exception as exc:
            print(f"[IoT] Offline or unable to start MQTT bridge ({exc}); continuing locally.")
            self._client = None
            self.connected = False

    def _on_connect(self, client: Any, userdata: Any, flags: Any, reason_code: Any, properties: Any = None) -> None:
        is_ok = getattr(reason_code, "is_failure", None)
        failed = bool(is_ok) if is_ok is not None else (reason_code != 0)
        if not failed:
            self.connected = True
            try:
                client.subscribe(self.cmd_topic, qos=0)
            except Exception:
                pass
        else:
            self.connected = False

    def _on_disconnect(
        self,
        client: Any,
        userdata: Any,
        disconnect_flags: Any = None,
        reason_code: Any = None,
        properties: Any = None,
    ) -> None:
        self.connected = False

    def _on_message(self, client: Any, userdata: Any, msg: Any) -> None:
        try:
            raw = msg.payload.decode("utf-8") if isinstance(msg.payload, (bytes, bytearray)) else str(msg.payload)
            payload = json.loads(raw)
        except Exception:
            return
        if not isinstance(payload, dict):
            return
        action = payload.get("action")
        if action in VALID_ACTIONS:
            self._cmd_queue.put({"action": action, "payload": payload})

    @staticmethod
    def _utc_timestamp() -> str:
        return datetime.now(timezone.utc).isoformat(timespec="milliseconds")

    def format_event_payload(
        self,
        shape: str,
        confidence: float,
        edge_density: float,
        fill_ratio: float,
        inference_ms: float,
        backend: str,
    ) -> Dict[str, Any]:
        return {
            "timestamp": self._utc_timestamp(),
            "device_id": self.device_id,
            "shape": str(shape),
            "confidence": round(float(confidence), 4),
            "edge_density": round(float(edge_density), 4),
            "fill_ratio": round(float(fill_ratio), 4),
            "inference_ms": round(float(inference_ms), 2),
            "backend": str(backend),
        }

    def format_telemetry_payload(
        self,
        fps: float,
        smart_shapes: bool,
        backend: str,
    ) -> Dict[str, Any]:
        if HAS_PSUTIL and self._process is not None:
            cpu_pct = float(psutil.cpu_percent(interval=None))
            ram_mb = float(self._process.memory_info().rss) / (1024.0 * 1024.0)
        else:
            cpu_pct = 0.0
            ram_mb = 0.0

        return {
            "timestamp": self._utc_timestamp(),
            "device_id": self.device_id,
            "fps": round(float(fps), 1),
            "cpu_pct": round(cpu_pct, 1),
            "ram_mb": round(ram_mb, 1),
            "smart_shapes": bool(smart_shapes),
            "backend": str(backend),
        }

    def _publish(self, topic: str, payload: Dict[str, Any]) -> bool:
        if not self.enabled or self._client is None:
            return False
        try:
            self._client.publish(topic, json.dumps(payload), qos=0)
            return True
        except Exception:
            return False

    def publish_event(
        self,
        shape: str,
        confidence: float,
        edge_density: float,
        fill_ratio: float,
        inference_ms: float,
        backend: str,
    ) -> bool:
        if not self.enabled or self._client is None:
            return False
        payload = self.format_event_payload(
            shape=shape,
            confidence=confidence,
            edge_density=edge_density,
            fill_ratio=fill_ratio,
            inference_ms=inference_ms,
            backend=backend,
        )
        return self._publish(self.events_topic, payload)

    def publish_telemetry(
        self,
        fps: float,
        smart_shapes: bool,
        backend: str,
    ) -> bool:
        if not self.enabled or self._client is None:
            return False
        payload = self.format_telemetry_payload(
            fps=fps,
            smart_shapes=smart_shapes,
            backend=backend,
        )
        return self._publish(self.telemetry_topic, payload)

    def poll_commands(self) -> List[Dict[str, Any]]:
        commands: List[Dict[str, Any]] = []
        while True:
            try:
                commands.append(self._cmd_queue.get_nowait())
            except queue.Empty:
                break
        return commands

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.loop_stop()
            except Exception:
                pass
            try:
                self._client.disconnect()
            except Exception:
                pass
            self._client = None
        self.connected = False
