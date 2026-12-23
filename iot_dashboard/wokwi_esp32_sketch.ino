/*
 * VisionDraw Virtual ESP32 Actuator (Wokwi Simulator)
 *
 * Wiring:
 *   GPIO 13 -> Red LED    (HEART)
 *   GPIO 12 -> Blue LED   (CIRCLE)
 *   GPIO 14 -> Green LED  (RECTANGLE / SQUARE)
 *   GPIO 27 -> Yellow LED (TRIANGLE)
 * Each LED connects through a 220-ohm resistor to GND.
 *
 * Libraries (Wokwi Library Manager):
 *   - PubSubClient
 *   - ArduinoJson
 */

#include <WiFi.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>

const char* WIFI_SSID = "Wokwi-GUEST";
const char* WIFI_PASS = "";
const char* MQTT_BROKER = "broker.hivemq.com";
const int MQTT_PORT = 1883;
const char* EVENT_TOPIC = "visiondraw/edge01/events";

const int LED_HEART = 13;
const int LED_CIRCLE = 12;
const int LED_SQUARE = 14;
const int LED_TRIANGLE = 27;

WiFiClient espClient;
PubSubClient mqtt(espClient);

void clearLeds() {
  digitalWrite(LED_HEART, LOW);
  digitalWrite(LED_CIRCLE, LOW);
  digitalWrite(LED_SQUARE, LOW);
  digitalWrite(LED_TRIANGLE, LOW);
}

void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  StaticJsonDocument<256> doc;
  DeserializationError err = deserializeJson(doc, payload, length);
  if (err) return;

  const char* shape = doc["shape"] | "";
  clearLeds();

  if (strcmp(shape, "HEART") == 0) {
    digitalWrite(LED_HEART, HIGH);
  } else if (strcmp(shape, "CIRCLE") == 0) {
    digitalWrite(LED_CIRCLE, HIGH);
  } else if (strcmp(shape, "RECTANGLE") == 0 || strcmp(shape, "SQUARE") == 0) {
    digitalWrite(LED_SQUARE, HIGH);
  } else if (strcmp(shape, "TRIANGLE") == 0) {
    digitalWrite(LED_TRIANGLE, HIGH);
  }

  Serial.print("[MQTT] Shape received: ");
  Serial.println(shape);
}

void ensureMqtt() {
  while (!mqtt.connected()) {
    String clientId = "visiondraw-esp32-" + String(random(0xffff), HEX);
    if (mqtt.connect(clientId.c_str())) {
      mqtt.subscribe(EVENT_TOPIC);
      Serial.println("[MQTT] Subscribed to visiondraw/edge01/events");
    } else {
      delay(2000);
    }
  }
}

void setup() {
  Serial.begin(115200);
  pinMode(LED_HEART, OUTPUT);
  pinMode(LED_CIRCLE, OUTPUT);
  pinMode(LED_SQUARE, OUTPUT);
  pinMode(LED_TRIANGLE, OUTPUT);
  clearLeds();

  WiFi.begin(WIFI_SSID, WIFI_PASS);
  while (WiFi.status() != WL_CONNECTED) {
    delay(300);
  }
  Serial.println("[WiFi] Connected");

  mqtt.setServer(MQTT_BROKER, MQTT_PORT);
  mqtt.setCallback(onMqttMessage);
}

void loop() {
  if (!mqtt.connected()) {
    ensureMqtt();
  }
  mqtt.loop();
}
