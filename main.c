/*
  RIO - Groq voice assistant   (ESP32-C3 Super Mini + INMP441 mic + MAX98357A amp + OLED)
  ---------------------------------------------------------------------------------
  Say  "Hey Rio, what's the weather like on Mars?"   (or "Rio" first, then your question)

  mic -> Groq Whisper (speech to text) -> wake word check ("Rio" + look-alikes)
      -> Groq LLM (short spoken-style reply) -> Groq Orpheus TTS -> speaker
  The OLED shows animated faces, plus your question and Rio's answer.

  NO extra libraries needed. Only the "esp32 by Espressif" board package (3.0 or newer).
  Board: ESP32C3 Dev Module | USB CDC On Boot: Enabled | Serial Monitor: 115200

  WIRING
  ------
  INMP441    : VDD->3V3, GND->GND, SCK->GPIO4, WS->GPIO5, SD->GPIO6, L/R->GND
  MAX98357A  : VIN->5V pin, GND->GND, BCLK->GPIO4, LRC->GPIO5, DIN->GPIO7
               (SD unconnected). For LOUDER sound connect GAIN -> GND (12 dB).
               Speaker (4-8 ohm, 3 W) on the amp's + and -.
  OLED       : SDA->GPIO8, SCL->GPIO9, VCC->3V3, GND->GND
*/

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <ESP_I2S.h>
#include <Wire.h>
#define OLED_SDA 8
#define OLED_SCL 9

// ================= USER SETTINGS =================
const char* WIFI_SSID    = "wifi name";
const char* WIFI_PASS    = "wifi password";
const char* GROQ_API_KEY = "enter your API key";   // create a NEW key at console.groq.com/keys
const char* STT_MODEL = "whisper-large-v3-turbo";
const char* STT_LANG  = "en";
const char* TTS_MODEL = "canopylabs/orpheus-v1-english";
const char* TTS_VOICE = "hannah";   // autumn, diana, hannah (female) | austin, daniel, troy (male)

// LLM models are tried in this order; the first one your key can use is kept.
const char* LLM_MODELS[] = {
  "openai/gpt-oss-20b",
  "openai/gpt-oss-120b",
  "llama-3.3-70b-versatile",
  "llama-3.1-8b-instant"
};
#define LLM_MODEL_COUNT (sizeof(LLM_MODELS) / sizeof(LLM_MODELS[0]))
int llmModelIdx = 0;

// The assistant's personality. Replies are SPOKEN, so they must be short and plain.
const char* SYSTEM_PROMPT =
  "You are Rio, a friendly voice assistant living in a small ESP32 device. People wake you by saying \"Hey Rio\". "
  "Everything you write is spoken aloud, so talk like a relaxed person: "
  "at most two short sentences, under 200 characters in total. "
  "Use plain words only: no emojis, no markdown, no lists, no brackets, no links. "
  "Say numbers and symbols the way you would speak them. "
  "If a question is unclear, ask one short question. If you do not know, say so briefly.";

// --- wake word ---
#define GREETING_ON_BOOT   1       // 1 = Rio introduces itself after start-up
#define STARTUP_GREETING   "Hi, I'm Rio! Say, Hey Rio, any time you want to wake me up."
#define WAKE_WORD_ENABLED  1       // 0 = answer everything you say (no wake word needed)
#define SESSION_MS         20000   // after "Rio", keep chatting this long without saying Rio again
#define WAKE_ACK_VOICE     0       // 0 = short chime when Rio hears its name, 1 = Rio says "Yes?"
#define USE_STT_PROMPT     0       // 1 = hint Whisper to expect the name "Rio" (try if Rio is often missed)

// --- audio ---
#define MAX_RECORD_SEC     3       // max length of one utterance (lower to 2 if you get "Low memory")
#define SPEAKER_VOLUME     3.0f    // software gain. 1.0 = original, 2.0-4.0 = louder (lower it if sound distorts)
#define MIC_SHIFT          15      // lower = louder mic (try 10..14)
#define MIC_CHANNEL        0       // 0 = left (L/R pin to GND), 1 = right (L/R to 3V3)
#define TTS_MAX_CHARS      200     // Orpheus limit per request
#define SPEAKER_TEST_ON_BOOT 1     // 1 = three beeps after WiFi connects

// --- display timing ---
#define QA_PAGE_MS         8000    // how long each page of a long answer stays on screen (ms)
#define QA_HOLD_MS         300000  // how long the question+answer stays on screen after speaking (5 minutes)

// --- WiFi ---
#define WIFI_TX_POWER_RUN  WIFI_POWER_11dBm   // radio power after connecting (8_5dBm = quieter mic, 15dBm = stronger signal)
#define KEEPALIVE_MS       20000              // ping the internet this often while idle (hotspots go stale)

// --- speech detection tuning ---
#define DEBUG_LEVELS       1       // 1 = print mic level every second (set 0 when happy)
#define VAD_MULTIPLIER     3.0f    // speech must be this many times louder than background
#define VAD_MIN_DELTA      60      // ...and at least this much above background
#define END_SILENCE_MS     800     // silence that ends your sentence
// =================================================

#define PIN_I2S_BCLK 4
#define PIN_I2S_WS   5
#define PIN_MIC_DIN  6
#define PIN_AMP_DOUT 7

#define SAMPLE_RATE   16000
#define BLOCK_FRAMES  256                                  // 16 ms per block
#define END_BLOCKS    (END_SILENCE_MS * SAMPLE_RATE / 1000 / BLOCK_FRAMES)
#define PREROLL       6                                    // ~100 ms kept from before speech starts
#define HEAP_RESERVE  60000                                // memory kept free for TLS

const char* STT_URL    = "https://api.groq.com/openai/v1/audio/transcriptions";
const char* LLM_URL    = "https://api.groq.com/openai/v1/chat/completions";
const char* TTS_URL    = "https://api.groq.com/openai/v1/audio/speech";
const char* MODELS_URL = "https://api.groq.com/openai/v1/models";

I2SClass i2s;
static int32_t rawBuf[BLOCK_FRAMES * 2];
static int16_t samples[BLOCK_FRAMES];
static int16_t preBuf[PREROLL][BLOCK_FRAMES];

struct Msg { String role; String text; };
#define MAX_HIST 6
Msg hist[MAX_HIST];
int histCount = 0;

unsigned long sessionUntil = 0;     // while millis() < this, no wake word is needed

// clamp a gained sample to 16-bit range
static inline int16_t applyGain(int16_t s) {
  int32_t v = (int32_t)((float)s * SPEAKER_VOLUME);
  if (v > 32767) v = 32767;
  if (v < -32768) v = -32768;
  return (int16_t)v;
}

// ===== PURE_LOGIC_BEGIN (text handling: wake word, cleaning, chunking) =====
String sanitize(const String& in) {
  String out;
  size_t n = in.length();
  for (size_t i = 0; i < n; i++) {
    uint8_t c = (uint8_t)in[i];
    if (c < 0x80) out += (c == '\n' || c == '\r' || c == '\t') ? ' ' : (char)c;
    else if (c == 0xE2 && i + 2 < n) {
      uint8_t c2 = (uint8_t)in[i + 1], c3 = (uint8_t)in[i + 2];
      if (c2 == 0x80) {
        if (c3 == 0x98 || c3 == 0x99) out += '\'';
        else if (c3 == 0x9C || c3 == 0x9D) out += '"';
        else if (c3 == 0x90 || c3 == 0x91 || c3 == 0x92 || c3 == 0x93 || c3 == 0x94) out += '-';
        else if (c3 == 0xA6) out += "...";
      }
      i += 2;
    } else if (c >= 0xF0) i += 3;
    else if (c >= 0xE0) i += 2;
    else if (c >= 0xC0) i += 1;
  }
  out.trim();
  return out;
}

String jsonEscape(const String& s) {
  String o;
  o.reserve(s.length() + 8);
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == '"') o += "\\\"";
    else if (c == '\\') o += "\\\\";
    else if (c == '\n' || c == '\r' || c == '\t') o += ' ';
    else if ((uint8_t)c >= 0x20) o += c;
  }
  return o;
}

String jsonGetString(const String& j, const char* key, int from = 0) {
  if (from < 0) from = 0;
  String pat = String("\"") + key + "\"";
  int p = j.indexOf(pat, from);
  if (p < 0) return "";
  p += pat.length();
  int n = j.length();
  while (p < n && (j[p] == ' ' || j[p] == ':' || j[p] == '\n' || j[p] == '\r' || j[p] == '\t')) p++;
  if (p >= n || j[p] != '"') return "";
  p++;
  String out;
  while (p < n) {
    char c = j[p++];
    if (c == '"') break;
    if (c == '\\' && p < n) {
      char e = j[p++];
      if (e == 'n' || e == 'r' || e == 't') out += ' ';
      else if (e == 'u' && p + 4 <= n) {
        long cp = strtol(j.substring(p, p + 4).c_str(), NULL, 16);
        p += 4;
        if (cp < 0x80) out += (char)cp;
        else if (cp == 0x2018 || cp == 0x2019) out += '\'';
        else if (cp == 0x201C || cp == 0x201D) out += '"';
        else if (cp >= 0x2010 && cp <= 0x2015) out += '-';
        else if (cp == 0x2026) out += "...";
      } else out += e;
    } else out += c;
  }
  return out;
}

// ---- wake word: "Rio" and words Whisper tends to write when it hears it ----
static const char* WAKE_VARIANTS[] = {
  "rio", "rhio", "reo", "ryo", "ria", "rea", "rhea", "riyo", "reeo", "rheo",
  "rayo", "reyo", "rioh", "ryoh", "rhyo", "riyoh", "reyoh", "rheeo"
};
static const char* GREETINGS[] = { "hey", "hi", "hello", "ok", "okay", "hay", "hai", "yo", "hei" };

static bool isLetter(char c) { return (c >= 'a' && c <= 'z'); }

static bool isVariantExact(const String& w) {
  for (size_t i = 0; i < sizeof(WAKE_VARIANTS) / sizeof(WAKE_VARIANTS[0]); i++)
    if (w.equals(WAKE_VARIANTS[i])) return true;
  return false;
}

static bool isWakeWord(String w) {
  if (w.endsWith("'s")) w = w.substring(0, w.length() - 2);          // "rio's"
  if (isVariantExact(w)) return true;
  for (size_t g = 0; g < sizeof(GREETINGS) / sizeof(GREETINGS[0]); g++) {   // "heyrio", "okrio"
    size_t gl = strlen(GREETINGS[g]);
    if (w.length() > gl && w.startsWith(GREETINGS[g]) && isVariantExact(w.substring(gl))) return true;
  }
  return false;
}

static String cleanCommand(const String& s) {
  String out;
  bool lastSpace = true;
  for (size_t i = 0; i < s.length(); i++) {
    char c = s[i];
    if (c == ' ') { if (!lastSpace) { out += ' '; lastSpace = true; } }
    else { out += c; lastSpace = false; }
  }
  out.trim();
  while (out.length() && !isalnum((unsigned char)out[0])) out.remove(0, 1);   // strip leading ", . ?"
  return out;
}

// True if the wake word is in 'text'. 'command' = what is left after removing "(hey) rio".
static bool findWake(const String& text, String& command) {
  String lower = text;
  lower.toLowerCase();
  int n = lower.length();
  int ts[48], te[48];
  int tc = 0, i = 0;
  while (i < n && tc < 48) {
    while (i < n && !isLetter(lower[i])) i++;
    if (i >= n) break;
    int s = i;
    while (i < n && (isLetter(lower[i]) || lower[i] == '\'')) i++;
    ts[tc] = s; te[tc] = i; tc++;
  }
  int found = -1;
  for (int t = 0; t < tc; t++) {
    if (isWakeWord(lower.substring(ts[t], te[t]))) { found = t; break; }
  }
  if (found < 0) return false;

  int cutStart = ts[found], cutEnd = te[found];
  if (found > 0) {                                                    // also remove "hey" / "ok" before it
    String prev = lower.substring(ts[found - 1], te[found - 1]);
    for (size_t g = 0; g < sizeof(GREETINGS) / sizeof(GREETINGS[0]); g++)
      if (prev.equals(GREETINGS[g])) { cutStart = ts[found - 1]; break; }
  }
  command = cleanCommand(text.substring(0, cutStart) + " " + text.substring(cutEnd));
  return true;
}

// lowercase, letters/digits/apostrophes only
static String normText(const String& in) {
  String o;
  for (size_t i = 0; i < in.length(); i++) {
    char c = in[i];
    if (c >= 'A' && c <= 'Z') c = c - 'A' + 'a';
    if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '\'') o += c;
    else o += ' ';
  }
  return cleanCommand(o);
}

// Whisper often "hears" these when there is only noise
static bool isNoiseText(const String& t) {
  String n = normText(t);
  return n.length() < 2 || n == "you" || n == "thank you" || n == "thanks for watching" ||
         n == "thank you for watching" || n == "oh" || n == "uh" || n == "um" || n == "hmm";
}

static bool isGoodbye(const String& t) {
  String n = normText(t);
  return n == "bye" || n == "goodbye" || n == "bye bye" || n == "stop" || n == "that's all" ||
         n == "never mind" || n == "nevermind" || n == "go to sleep" || n == "thanks" ||
         n == "thank you" || n == "that's it";
}

// Make a reply safe for the TTS (no [bracket] "vocal directions", no markdown symbols)
static String speechClean(const String& in) {
  String o;
  for (size_t i = 0; i < in.length(); i++) {
    char c = in[i];
    if (c == '[' || c == ']' || c == '*' || c == '#' || c == '_' || c == '`' || c == '~' || c == '^' ||
        c == '<' || c == '>' || c == '{' || c == '}' || c == '|' || c == '\\') continue;
    if (c == '&') o += " and ";
    else if (c == '%') o += " percent";
    else if (c == '/') o += ' ';
    else if (c == '@') o += " at ";
    else o += c;
  }
  return cleanCommand(o);
}

// Cuts the next TTS-sized piece (<= maxLen chars, ending at a sentence end if possible) off 'text'
static String nextChunk(String& text, int maxLen) {
  text.trim();
  if ((int)text.length() <= maxLen) { String c = text; text = ""; return c; }
  int cut = -1;
  for (int i = maxLen - 1; i >= 40; i--) {
    char c = text[i];
    if (c == '.' || c == '!' || c == '?') { cut = i; break; }
  }
  if (cut < 0) {
    cut = text.lastIndexOf(' ', maxLen - 1);
    if (cut < 20) cut = maxLen - 1;
  }
  String c = text.substring(0, cut + 1);
  text = text.substring(cut + 1);
  c.trim();
  text.trim();
  return c;
}
// ===== PURE_LOGIC_END =====

// ---------------- OLED (no library, SSD1306 / SH1106 over I2C) ----------------
#define OLED_ADDR    0x3C    // some screens use 0x3D
#define OLED_SH1106  0       // 1 if you have a 1.3" screen that shows garbage / shifted pixels

static uint8_t oledBuf[1024];            // 128 x 64 pixels
String oledLast = "";

static const uint8_t FONT5x7[95][5] = {
  {0x00,0x00,0x00,0x00,0x00},{0x00,0x00,0x5F,0x00,0x00},{0x00,0x07,0x00,0x07,0x00},{0x14,0x7F,0x14,0x7F,0x14},
  {0x24,0x2A,0x7F,0x2A,0x12},{0x23,0x13,0x08,0x64,0x62},{0x36,0x49,0x55,0x22,0x50},{0x00,0x05,0x03,0x00,0x00},
  {0x00,0x1C,0x22,0x41,0x00},{0x00,0x41,0x22,0x1C,0x00},{0x14,0x08,0x3E,0x08,0x14},{0x08,0x08,0x3E,0x08,0x08},
  {0x00,0x50,0x30,0x00,0x00},{0x08,0x08,0x08,0x08,0x08},{0x00,0x60,0x60,0x00,0x00},{0x20,0x10,0x08,0x04,0x02},
  {0x3E,0x51,0x49,0x45,0x3E},{0x00,0x42,0x7F,0x40,0x00},{0x42,0x61,0x51,0x49,0x46},{0x21,0x41,0x45,0x4B,0x31},
  {0x18,0x14,0x12,0x7F,0x10},{0x27,0x45,0x45,0x45,0x39},{0x3C,0x4A,0x49,0x49,0x30},{0x01,0x71,0x09,0x05,0x03},
  {0x36,0x49,0x49,0x49,0x36},{0x06,0x49,0x49,0x29,0x1E},{0x00,0x36,0x36,0x00,0x00},{0x00,0x56,0x36,0x00,0x00},
  {0x08,0x14,0x22,0x41,0x00},{0x14,0x14,0x14,0x14,0x14},{0x00,0x41,0x22,0x14,0x08},{0x02,0x01,0x51,0x09,0x06},
  {0x32,0x49,0x79,0x41,0x3E},{0x7E,0x11,0x11,0x11,0x7E},{0x7F,0x49,0x49,0x49,0x36},{0x3E,0x41,0x41,0x41,0x22},
  {0x7F,0x41,0x41,0x22,0x1C},{0x7F,0x49,0x49,0x49,0x41},{0x7F,0x09,0x09,0x09,0x01},{0x3E,0x41,0x49,0x49,0x7A},
  {0x7F,0x08,0x08,0x08,0x7F},{0x00,0x41,0x7F,0x41,0x00},{0x20,0x40,0x41,0x3F,0x01},{0x7F,0x08,0x14,0x22,0x41},
  {0x7F,0x40,0x40,0x40,0x40},{0x7F,0x02,0x0C,0x02,0x7F},{0x7F,0x04,0x08,0x10,0x7F},{0x3E,0x41,0x41,0x41,0x3E},
  {0x7F,0x09,0x09,0x09,0x06},{0x3E,0x41,0x51,0x21,0x5E},{0x7F,0x09,0x19,0x29,0x46},{0x46,0x49,0x49,0x49,0x31},
  {0x01,0x01,0x7F,0x01,0x01},{0x3F,0x40,0x40,0x40,0x3F},{0x1F,0x20,0x40,0x20,0x1F},{0x3F,0x40,0x38,0x40,0x3F},
  {0x63,0x14,0x08,0x14,0x63},{0x07,0x08,0x70,0x08,0x07},{0x61,0x51,0x49,0x45,0x43},{0x00,0x7F,0x41,0x41,0x00},
  {0x02,0x04,0x08,0x10,0x20},{0x00,0x41,0x41,0x7F,0x00},{0x04,0x02,0x01,0x02,0x04},{0x40,0x40,0x40,0x40,0x40},
  {0x00,0x01,0x02,0x04,0x00},{0x20,0x54,0x54,0x54,0x78},{0x7F,0x48,0x44,0x44,0x38},{0x38,0x44,0x44,0x44,0x20},
  {0x38,0x44,0x44,0x48,0x7F},{0x38,0x54,0x54,0x54,0x18},{0x08,0x7E,0x09,0x01,0x02},{0x0C,0x52,0x52,0x52,0x3E},
  {0x7F,0x08,0x04,0x04,0x78},{0x00,0x44,0x7D,0x40,0x00},{0x20,0x40,0x44,0x3D,0x00},{0x7F,0x10,0x28,0x44,0x00},
  {0x00,0x41,0x7F,0x40,0x00},{0x7C,0x04,0x18,0x04,0x78},{0x7C,0x08,0x04,0x04,0x78},{0x38,0x44,0x44,0x44,0x38},
  {0x7C,0x14,0x14,0x14,0x08},{0x08,0x14,0x14,0x18,0x7C},{0x7C,0x08,0x04,0x04,0x08},{0x48,0x54,0x54,0x54,0x20},
  {0x04,0x3F,0x44,0x40,0x20},{0x3C,0x40,0x40,0x20,0x7C},{0x1C,0x20,0x40,0x20,0x1C},{0x3C,0x40,0x30,0x40,0x3C},
  {0x44,0x28,0x10,0x28,0x44},{0x0C,0x50,0x50,0x50,0x3C},{0x44,0x64,0x54,0x4C,0x44},{0x00,0x08,0x36,0x41,0x00},
  {0x00,0x00,0x7F,0x00,0x00},{0x00,0x41,0x36,0x08,0x00},{0x10,0x08,0x08,0x10,0x08}
};

static void oledCmd(uint8_t c) {
  Wire.beginTransmission(OLED_ADDR);
  Wire.write((uint8_t)0x00);
  Wire.write(c);
  Wire.endTransmission();
}

static void oledFlush() {
  uint8_t colOff = OLED_SH1106 ? 2 : 0;
  for (uint8_t p = 0; p < 8; p++) {
    oledCmd(0xB0 | p);
    oledCmd(0x00 | (colOff & 0x0F));
    oledCmd(0x10 | (colOff >> 4));
    for (int x = 0; x < 128; x += 16) {
      Wire.beginTransmission(OLED_ADDR);
      Wire.write((uint8_t)0x40);
      Wire.write(oledBuf + p * 128 + x, 16);
      Wire.endTransmission();
    }
  }
}

static void oledClear() { memset(oledBuf, 0, sizeof(oledBuf)); }

static void oledPixel(int x, int y) {
  if (x < 0 || x > 127 || y < 0 || y > 63) return;
  oledBuf[(y >> 3) * 128 + x] |= (1 << (y & 7));
}

static void oledChar(int x, int y, char c, int scale) {
  if (c < 32 || c > 126) c = '?';
  const uint8_t* g = FONT5x7[c - 32];
  for (int col = 0; col < 5; col++)
    for (int row = 0; row < 7; row++)
      if (g[col] & (1 << row))
        for (int dx = 0; dx < scale; dx++)
          for (int dy = 0; dy < scale; dy++)
            oledPixel(x + col * scale + dx, y + row * scale + dy);
}

static void oledText(int x, int y, const String& s, int scale) {
  for (size_t i = 0; i < s.length(); i++) oledChar(x + i * 6 * scale, y, s[i], scale);
}

// Splits text into lines of 'cols' characters without cutting words. Returns the line count.
static int wrapText(const String& t, int cols, String* lines, int maxLines) {
  int n = 0, i = 0, len = t.length();
  String cur = "";
  while (i < len) {
    int sp = t.indexOf(' ', i);
    if (sp < 0) sp = len;
    String w = t.substring(i, sp);
    i = sp + 1;
    while ((int)w.length() > cols) {
      if (cur.length()) { if (n < maxLines) lines[n] = cur; n++; cur = ""; }
      if (n < maxLines) lines[n] = w.substring(0, cols);
      n++;
      w = w.substring(cols);
    }
    if (w.length() == 0) continue;
    if (cur.length() == 0) cur = w;
    else if ((int)(cur.length() + 1 + w.length()) <= cols) cur += " " + w;
    else { if (n < maxLines) lines[n] = cur; n++; cur = w; }
  }
  if (cur.length()) { if (n < maxLines) lines[n] = cur; n++; }
  return n;
}

void oledBegin() {
  Wire.begin(OLED_SDA, OLED_SCL);
  Wire.setClock(400000);
  static const uint8_t init[] = {
    0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14,
    0xA1, 0xC8, 0xDA, 0x12, 0x81, 0xCF, 0xD9, 0xF1, 0xDB, 0x40,
    0xA4, 0xA6, 0xAF
  };
  for (size_t i = 0; i < sizeof(init); i++) oledCmd(init[i]);
  oledClear();
  oledFlush();
  oledLast = "";
}

// Small header (optional) + wrapped text body. Skips redrawing if nothing changed.
void oledShow(const String& header, const String& body) {
  String key = header + "|" + body;
  if (key == oledLast) return;
  oledLast = key;
  oledClear();
  int firstLine = 0;
  if (header.length()) {
    oledText(0, 0, header.substring(0, 21), 1);
    for (int x = 0; x < 128; x++) oledPixel(x, 10);
    firstLine = 2;                                       // body starts at y = 16
  }
  String lines[10];
  int maxL = 8 - firstLine;
  int n = wrapText(body, 21, lines, 10);
  if (n > maxL) {
    n = maxL;
    String& l = lines[maxL - 1];
    if (l.length() > 18) l = l.substring(0, 18);
    l += "...";
  }
  for (int i = 0; i < n; i++) oledText(0, (firstLine + i) * 8, lines[i], 1);
  oledFlush();
}

// ================= FACES + Q&A SCREEN =================
#define F_IDLE   0
#define F_LISTEN 1
#define F_THINK  2
#define F_HAPPY  3
#define F_SAD    4
#define F_SLEEP  5
#define QA_ROWS  5

static void oledPixelOff(int x, int y) {
  if (x < 0 || x > 127 || y < 0 || y > 63) return;
  oledBuf[(y >> 3) * 128 + x] &= ~(1 << (y & 7));
}

static void oledRect(int x, int y, int w, int h, bool on) {
  for (int j = 0; j < h; j++)
    for (int i = 0; i < w; i++) {
      if (on) oledPixel(x + i, y + j); else oledPixelOff(x + i, y + j);
    }
}

static void oledEllipse(int cx, int cy, int rx, int ry, bool on) {
  if (ry < 1) ry = 1;
  for (int dy = -ry; dy <= ry; dy++) {
    float t = 1.0f - (float)(dy * dy) / (float)(ry * ry);
    if (t < 0) t = 0;
    int hw = (int)(rx * sqrtf(t) + 0.5f);
    for (int dx = -hw; dx <= hw; dx++) {
      if (on) oledPixel(cx + dx, cy + dy); else oledPixelOff(cx + dx, cy + dy);
    }
  }
}

// sign -1 = smile (edges go up), +1 = frown
static void oledCurve(int cx, int cy, int half, int div, int sign, int thick) {
  for (int dx = -half; dx <= half; dx++) {
    int y = cy + sign * ((dx * dx) / div);
    for (int t = 0; t < thick; t++) oledPixel(cx + dx, y + t);
  }
}

static void oledLine(int x0, int y0, int x1, int y1) {
  int dx = abs(x1 - x0), sx = x0 < x1 ? 1 : -1;
  int dy = -abs(y1 - y0), sy = y0 < y1 ? 1 : -1;
  int err = dx + dy;
  while (true) {
    oledPixel(x0, y0); oledPixel(x0, y0 + 1);
    if (x0 == x1 && y0 == y1) break;
    int e2 = 2 * err;
    if (e2 >= dy) { err += dy; x0 += sx; }
    if (e2 <= dx) { err += dx; y0 += sy; }
  }
}

static void drawFace(int f, bool blink) {
  const int LX = 34, RX = 94, EY = 24;
  oledClear();
  switch (f) {
    case F_IDLE:
      if (blink) { oledRect(LX - 11, EY, 23, 3, true); oledRect(RX - 11, EY, 23, 3, true); }
      else { oledEllipse(LX, EY, 11, 14, true); oledEllipse(RX, EY, 11, 14, true); }
      oledCurve(64, 48, 14, 28, -1, 2);                       // small smile
      break;
    case F_LISTEN:
      oledEllipse(LX, EY, 13, 16, true); oledEllipse(RX, EY, 13, 16, true);
      oledEllipse(LX, EY, 5, 5, false);  oledEllipse(RX, EY, 5, 5, false);   // pupils
      oledEllipse(64, 50, 5, 5, true);   oledEllipse(64, 50, 2, 2, false);   // small "o" mouth
      break;
    case F_THINK:
      oledEllipse(LX + 5, EY - 3, 10, 12, true); oledEllipse(RX + 5, EY - 3, 10, 12, true);
      oledEllipse(LX + 9, EY - 8, 4, 4, false);  oledEllipse(RX + 9, EY - 8, 4, 4, false);  // looking up
      oledRect(50, 50, 24, 2, true);                          // flat mouth
      oledRect(96, 50, 3, 3, true); oledRect(104, 50, 3, 3, true); oledRect(112, 50, 3, 3, true);  // ...
      break;
    case F_HAPPY:
      for (int dx = -11; dx <= 11; dx++) {                    // ^ ^ eyes
        int y = EY - 6 + (dx * dx) / 10;
        for (int t = 0; t < 3; t++) { oledPixel(LX + dx, y + t); oledPixel(RX + dx, y + t); }
      }
      oledCurve(64, 44, 22, 40, -1, 4);                       // big smile
      break;
    case F_SAD:
      oledEllipse(LX, EY + 2, 9, 11, true); oledEllipse(RX, EY + 2, 9, 11, true);
      oledLine(LX - 12, EY - 6, LX + 10, EY - 14);            // sad eyebrows
      oledLine(RX - 10, EY - 14, RX + 12, EY - 6);
      oledCurve(64, 46, 14, 28, +1, 2);                       // frown
      break;
    case F_SLEEP:
      oledRect(LX - 10, EY + 4, 21, 3, true); oledRect(RX - 10, EY + 4, 21, 3, true);
      oledRect(58, 48, 12, 2, true);
      oledText(98, 6, "Z", 2); oledText(114, 2, "z", 1);
      break;
  }
}

static void oledShowFace(int f, bool blink) {
  if (f != F_IDLE) blink = false;
  String key = String("#f") + f + (blink ? "b" : "");
  if (key == oledLast) return;
  oledLast = key;
  drawFace(f, blink);
  oledFlush();
}

// ---- Question + answer screen (auto-pages long answers) ----
bool qaActive = false;
unsigned long qaHoldUntil = 0, qaNext = 0;
String qaQ[2];  int qaQn = 0;
String qaA[24]; int qaAn = 0;
int qaPage = 0;

static int qaPages() { int p = (qaAn + QA_ROWS - 1) / QA_ROWS; return p < 1 ? 1 : p; }

static void oledQADraw() {
  oledClear();
  for (int i = 0; i < qaQn; i++) oledText(0, i * 8, qaQ[i], 1);
  for (int x = 0; x < 128; x++) oledPixel(x, 17);
  for (int r = 0; r < QA_ROWS; r++) {
    int idx = qaPage * QA_ROWS + r;
    if (idx < qaAn) oledText(0, 20 + r * 8, qaA[idx], 1);
  }
  int pages = qaPages();
  if (pages > 1)                                          // page dots, bottom right
    for (int p = 0; p < pages; p++) {
      int x = 128 - (pages - p) * 5;
      if (p == qaPage) oledRect(x, 61, 3, 2, true); else oledPixel(x + 1, 62);
    }
  oledFlush();
}

void oledQAStart(const String& q, const String& a) {
  String tmp[4];
  int n = wrapText(String("Q: ") + q, 21, tmp, 4);
  qaQn = n > 2 ? 2 : n;
  for (int i = 0; i < qaQn; i++) qaQ[i] = tmp[i];
  if (n > 2) { if (qaQ[1].length() > 18) qaQ[1] = qaQ[1].substring(0, 18); qaQ[1] += "..."; }
  int m = wrapText(a, 21, qaA, 24);
  qaAn = m > 24 ? 24 : m;
  qaPage = 0;
  qaActive = true;
  qaNext = millis() + QA_PAGE_MS;
  qaHoldUntil = millis() + QA_HOLD_MS;
  oledLast = "#qa0";
  oledQADraw();
}

void oledQATick() {
  if (!qaActive) return;
  if (qaPages() > 1 && (long)(millis() - qaNext) >= 0) {
    qaPage = (qaPage + 1) % qaPages();
    qaNext = millis() + QA_PAGE_MS;
    oledLast = String("#qa") + qaPage;
    oledQADraw();
  }
}

// Called while idle/listening: shows the right face, blinks, and keeps the Q&A page flipping
unsigned long nextBlink = 0, blinkEnd = 0;
bool blinking = false;

void oledIdleTick() {
  unsigned long now = millis();
  if (qaActive) {
    if ((long)(now - qaHoldUntil) >= 0) qaActive = false;
    else { oledQATick(); return; }
  }
  int f = (WAKE_WORD_ENABLED && now >= sessionUntil) ? F_IDLE : F_LISTEN;
  if (nextBlink == 0) nextBlink = now + 3000;
  if (blinking && now >= blinkEnd) { blinking = false; nextBlink = now + random(2500, 5500); }
  else if (!blinking && now >= nextBlink) { blinking = true; blinkEnd = now + 140; }
  oledShowFace(f, blinking);
}

// ---------------- WiFi / internet ----------------
IPAddress DNS_A[3] = { IPAddress(8, 8, 8, 8), IPAddress(9, 9, 9, 9), IPAddress(8, 8, 4, 4) };
IPAddress DNS_B[3] = { IPAddress(1, 1, 1, 1), IPAddress(208, 67, 222, 222), IPAddress(1, 0, 0, 1) };
int dnsIdx = -1;                             // -1 = use the hotspot's own DNS, 0..2 = public DNS pairs
unsigned long dnsGiveUpUntil = 0;
IPAddress leaseIP, leaseGW, leaseMask;       // the address the hotspot gave us

static bool validIp(const IPAddress& ip) { return ip[0] != 0 && ip[0] != 127; }   // rejects 0.0.0.0 / 127.x

// Looks up api.groq.com. Returns false for failures AND for fake answers like 0.0.0.0
bool resolveGroq(IPAddress& ip) {
  bool ok = WiFi.hostByName("api.groq.com", ip);
  return ok && validIp(ip);
}

bool wifiConnect(unsigned long timeoutMs) {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);                      // no WiFi power-saving: steadier connection
  WiFi.setAutoReconnect(true);
  WiFi.setTxPower(WIFI_POWER_8_5dBm);        // low power only while joining (Super Mini quirk)
  if (dnsIdx >= 0) WiFi.config(leaseIP, leaseGW, leaseMask, DNS_A[dnsIdx], DNS_B[dnsIdx]);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < timeoutMs) { delay(250); Serial.print("."); }
  if (WiFi.status() != WL_CONNECTED) return false;
  WiFi.setTxPower(WIFI_TX_POWER_RUN);
  if (dnsIdx < 0) { leaseIP = WiFi.localIP(); leaseGW = WiFi.gatewayIP(); leaseMask = WiFi.subnetMask(); }
  return true;
}

// Drop and re-join the hotspot (phone hotspots sometimes silently forget idle devices)
void kickWifi() {
  Serial.println("Re-joining WiFi (hotspots can go stale)...");
  WiFi.disconnect();
  delay(400);
  wifiConnect(15000);
  Serial.println();
}

// Makes sure WiFi is up AND that api.groq.com resolves to a real address.
// If the hotspot's DNS gives a bad answer, switches to public DNS servers automatically.
bool internetOk() {
  if (WiFi.status() != WL_CONNECTED) {
    Serial.println("WiFi lost - reconnecting...");
    if (!wifiConnect(15000)) { Serial.println("\nWiFi still down."); return false; }
    Serial.println();
  }
  IPAddress ip;
  if (resolveGroq(ip)) return true;
  if (millis() < dnsGiveUpUntil) return false;

  Serial.printf("DNS gave a bad answer for api.groq.com: %s (DNS server %s)\n",
                ip.toString().c_str(), WiFi.dnsIP().toString().c_str());
  for (int k = 0; k < 3; k++) {
    dnsIdx = (dnsIdx + 1) % 3;
    Serial.printf("Trying public DNS %s ...\n", DNS_A[dnsIdx].toString().c_str());
    WiFi.disconnect();
    delay(400);
    wifiConnect(15000);
    Serial.println();
    if (WiFi.status() == WL_CONNECTED && resolveGroq(ip)) {
      Serial.printf("DNS OK: api.groq.com -> %s\n", ip.toString().c_str());
      return true;
    }
  }
  dnsGiveUpUntil = millis() + 60000;
  Serial.println("No DNS server gives a usable address for api.groq.com on this network.");
  return false;
}

// One quick HTTPS request, returns the HTTP code (or a negative error) and prints the reason
int httpProbe(const char* url, bool withKey) {
  WiFiClientSecure client;
  client.setInsecure();
  HTTPClient http;
  http.setConnectTimeout(12000);
  http.setTimeout(12000);
  if (!http.begin(client, url)) return -100;
  if (withKey) http.addHeader("Authorization", String("Bearer ") + GROQ_API_KEY);
  int code = http.GET();
  if (code <= 0) {
    char tls[100] = {0};
    client.lastError(tls, sizeof(tls));
    Serial.printf("   error %d (%s) TLS: %s\n", code, HTTPClient::errorToString(code).c_str(), tls);
  }
  http.end();
  return code;
}

// Tells you exactly what is wrong with the network
void selfTest() {
  Serial.printf("WiFi signal: %d dBm (better than -75 is good)\n", WiFi.RSSI());
  Serial.printf("Free heap: %u bytes, largest block: %u\n", (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMaxAllocHeap());
  IPAddress gip;
  if (resolveGroq(gip)) Serial.printf("DNS: api.groq.com -> %s\n", gip.toString().c_str());
  else Serial.printf("DNS: api.groq.com gave a bad answer (%s)\n", gip.toString().c_str());

  Serial.println("Test 1/2: general internet (google.com)...");
  int g = httpProbe("https://www.google.com/generate_204", false);
  Serial.println(g > 0 ? "   -> reachable" : "   -> FAILED");

  Serial.println("Test 2/2: Groq (api.groq.com)...");
  int q = httpProbe(MODELS_URL, true);
  if (q == 200) Serial.println("   -> Groq OK (internet, TLS and API key all work)");
  else if (q == 401) Serial.println("   -> Groq reachable but API KEY REJECTED (401) - create a new key at console.groq.com/keys");
  else if (q > 0) Serial.printf("   -> Groq reachable, HTTP %d\n", q);
  else if (g > 0) {
    Serial.println("   -> VERDICT: the internet works but api.groq.com is BLOCKED/unreachable on THIS network.");
    Serial.println("      Fix: connect to a different WiFi (e.g. home router) or another phone's hotspot.");
  } else {
    Serial.println("   -> VERDICT: this WiFi/hotspot has NO working internet.");
    Serial.println("      Fix: check mobile data is ON in the phone, hotspot is 2.4 GHz, or use another network.");
  }
}

// ---------------- I2S ----------------
bool i2sStartRecord() {
  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, -1, PIN_MIC_DIN);
  return i2s.begin(I2S_MODE_STD, SAMPLE_RATE, I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO);
}

bool i2sStartPlay(uint32_t rate) {
  i2s.setPins(PIN_I2S_BCLK, PIN_I2S_WS, PIN_AMP_DOUT, -1);
  return i2s.begin(I2S_MODE_STD, rate, I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_STEREO);
}

// A beep, played straight from the chip (no internet needed)
void playTone(int freq, int ms) {
  const int RATE = 16000;
  if (!i2sStartPlay(RATE)) { Serial.println("I2S play start failed"); return; }
  int16_t buf[256];                                   // 128 stereo frames
  int total = RATE * ms / 1000, done = 0;
  float ph = 0, inc = 2.0f * PI * freq / RATE;
  while (done < total) {
    int k = min(128, total - done);
    for (int i = 0; i < k; i++) {
      float amp = 14000.0f * SPEAKER_VOLUME;
      if (amp > 30000.0f) amp = 30000.0f;             // avoid clipping on loud settings
      int16_t v = (int16_t)(sinf(ph) * amp);
      ph += inc;
      buf[2 * i] = v;
      buf[2 * i + 1] = v;
    }
    i2s.write((uint8_t*)buf, k * 4);
    done += k;
  }
  memset(buf, 0, sizeof(buf));
  for (int i = 0; i < 6; i++) i2s.write((uint8_t*)buf, sizeof(buf));   // silence tail
  i2s.end();
}

void chimeWake() { playTone(880, 110); playTone(1320, 140); }
void chimeBye()  { playTone(660, 110); playTone(440, 160); }

// Reads one 16 ms block into samples[] and returns its loudness (mean absolute deviation)
float readBlock() {
  size_t got = i2s.readBytes((char*)rawBuf, sizeof(rawBuf));
  int frames = got / 8;
  long sum = 0;
  for (int f = 0; f < BLOCK_FRAMES; f++) {
    int32_t s = 0;
    if (f < frames) {
      s = rawBuf[f * 2 + MIC_CHANNEL] >> MIC_SHIFT;
      if (s > 32767) s = 32767;
      if (s < -32768) s = -32768;
    }
    samples[f] = (int16_t)s;
    sum += s;
  }
  int mean = sum / BLOCK_FRAMES;
  float dev = 0;
  for (int f = 0; f < BLOCK_FRAMES; f++) dev += abs(samples[f] - mean);
  return dev / BLOCK_FRAMES;
}

// Waits for you to start talking, records until you stop. Returns bytes of 16-bit PCM.
size_t recordWithVad(uint8_t* dst, size_t maxBytes) {
  pinMode(PIN_AMP_DOUT, OUTPUT);                         // hold the amp's data line LOW while recording
  digitalWrite(PIN_AMP_DOUT, LOW);                       // (stops hiss from the speaker)
  if (!i2sStartRecord()) { Serial.println("I2S record start failed"); delay(1000); return 0; }
  for (int i = 0; i < 8; i++) readBlock();               // discard start-up noise

  float noise = 0;                                       // measure background noise ~0.5 s
  const int CAL = 30;
  for (int i = 0; i < CAL; i++) noise += readBlock();
  noise /= CAL;
  float thr = max(noise * VAD_MULTIPLIER, noise + VAD_MIN_DELTA);
  if (noise > 2000)
    Serial.println("  WARNING: mic background is very noisy (normal: under ~300). Check wiring - see notes.");
  if (WAKE_WORD_ENABLED && millis() >= sessionUntil)
    Serial.printf("\n>>> Waiting for \"Hey Rio\"... (background=%.0f, trigger above=%.0f)\n", noise, thr);
  else
    Serial.printf("\n>>> Listening... speak now! (background=%.0f, trigger above=%.0f)\n", noise, thr);

  int preIdx = 0, preCount = 0, above = 0;
  unsigned long lastPrint = millis(), lastKeep = millis();
  float peak = 0;
  while (true) {
    float lvl = readBlock();
    oledIdleTick();                                      // face / Q&A on screen
    if (lvl > peak) peak = lvl;
    if (millis() - lastKeep > KEEPALIVE_MS) {            // keep the hotspot connection alive while idle
      IPAddress kip;
      WiFi.hostByName("api.groq.com", kip);
      lastKeep = millis();
    }
    if (DEBUG_LEVELS && millis() - lastPrint > 1000) {
      Serial.printf("   mic level now=%.0f  peak=%.0f  (need > %.0f)\n", lvl, peak, thr);
      lastPrint = millis();
      peak = 0;
    }
    memcpy(preBuf[preIdx], samples, sizeof(samples));
    preIdx = (preIdx + 1) % PREROLL;
    if (preCount < PREROLL) preCount++;
    if (lvl > thr) above++; else above = 0;
    if (above >= 3) break;                               // ~48 ms of loud sound = speech
  }
  Serial.println(">>> Speech detected, recording...");
  qaActive = false;  blinking = false;
  oledShowFace(F_LISTEN, false);

  size_t out = 0;                                        // copy pre-roll so the first syllable isn't cut
  for (int k = 0; k < preCount; k++) {
    int idx = (preIdx - preCount + k + PREROLL * 2) % PREROLL;
    memcpy(dst + out, preBuf[idx], sizeof(samples));
    out += sizeof(samples);
  }

  int quiet = 0;                                         // record until silence
  while (out + sizeof(samples) <= maxBytes) {
    float lvl = readBlock();
    memcpy(dst + out, samples, sizeof(samples));
    out += sizeof(samples);
    if (lvl > thr * 0.7f) quiet = 0; else quiet++;
    if (quiet >= END_BLOCKS) break;
  }
  i2s.end();
  return out;
}

// ---------------- WAV ----------------
static void put16(uint8_t* p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }
static void put32(uint8_t* p, uint32_t v) { p[0] = v; p[1] = v >> 8; p[2] = v >> 16; p[3] = v >> 24; }

void writeWavHeader(uint8_t* h, uint32_t dataBytes) {
  memcpy(h, "RIFF", 4);
  put32(h + 4, 36 + dataBytes);
  memcpy(h + 8, "WAVEfmt ", 8);
  put32(h + 16, 16);
  put16(h + 20, 1);
  put16(h + 22, 1);
  put32(h + 24, SAMPLE_RATE);
  put32(h + 28, SAMPLE_RATE * 2);
  put16(h + 32, 2);

  put16(h + 34, 16);
  memcpy(h + 36, "data", 4);
  put32(h + 40, dataBytes);
}

// Receives the TTS WAV stream, reads its header and plays the PCM on the amp while it downloads
class WavToI2S : public Stream {
 public:
  bool opened = false;
  uint32_t pcmBytes = 0;

  void reset() { hlen = 0; started = false; hasCarry = false; ch = 1; rate = 24000; opened = false; pcmBytes = 0; }

  size_t write(uint8_t c) override { return write(&c, 1); }

  size_t write(const uint8_t* b, size_t n) override {
    size_t i = 0;
    while (i < n && !started) {
      if (hlen < sizeof(hdr)) hdr[hlen++] = b[i];
      i++;
      bool found = (hlen >= 16 && memcmp(hdr + hlen - 8, "data", 4) == 0);
      if (found || hlen >= sizeof(hdr)) {
        if (!found) {
          Serial.println("WAV header not recognised. First bytes:");
          for (int k = 0; k < 48 && k < (int)hlen; k++) Serial.printf("%02X ", hdr[k]);
          Serial.println();
        }
        if (found) {
          ch = hdr[22] | (hdr[23] << 8);
          rate = hdr[24] | (hdr[25] << 8) | (hdr[26] << 16) | ((uint32_t)hdr[27] << 24);
        }
        if (rate < 8000 || rate > 48000) rate = 24000;
        if (ch != 1 && ch != 2) ch = 1;
        opened = i2sStartPlay(rate);
        started = true;
        qaNext = millis() + QA_PAGE_MS;                  // restart page timer when audio really begins
        Serial.printf("TTS: playing %u Hz, %u ch (speaker output %s)\n", (unsigned)rate, (unsigned)ch, opened ? "started" : "FAILED");
      }
    }
    if (started && opened && i < n) pushPcm(b + i, n - i);
    return n;
  }

  void finish() {
    Serial.printf("Audio played: %u bytes (%.1f s at %u Hz)\n", (unsigned)pcmBytes,
                  pcmBytes / (2.0f * rate * (ch ? ch : 1)), (unsigned)rate);
    if (!opened) return;
    int16_t z[256] = {0};
    int loops = (int)(rate * 2 * 0.2f / 256) + 1;        // ~200 ms of silence so the tail isn't cut
    for (int k = 0; k < loops; k++) i2s.write((uint8_t*)z, sizeof(z));
    i2s.end();
    opened = false;
  }

  int available() override { return 0; }
  int read() override { return -1; }
  int peek() override { return -1; }

 private:
  uint8_t hdr[256];
  size_t hlen = 0;
  bool started = false;
  uint16_t ch = 1;
  uint32_t rate = 24000;
  uint8_t carry = 0;
  bool hasCarry = false;

  void pushPcm(const uint8_t* p, size_t n) {
    oledQATick();                                        // flip answer pages while speaking (slowly)
    pcmBytes += n;
    int16_t out[256];
    int o = 0;
    size_t i = 0;
    while (i < n) {
      int16_t s;
      if (hasCarry) { s = (int16_t)(carry | (p[i] << 8)); i++; hasCarry = false; }
      else if (i + 1 < n) { s = (int16_t)(p[i] | (p[i + 1] << 8)); i += 2; }
      else { carry = p[i]; hasCarry = true; break; }
      s = applyGain(s);                                  // louder, with clipping protection
      out[o++] = s;
      if (ch == 1) out[o++] = s;                         // mono -> stereo
      if (o >= 254) { i2s.write((uint8_t*)out, o * 2); o = 0; }
    }
    if (o) i2s.write((uint8_t*)out, o * 2);
  }
};

WavToI2S wavSink;

// ---------------- Groq: speech to text ----------------
String transcribe(uint8_t* body, size_t totalLen, const String& boundary) {
  for (int attempt = 1; attempt <= 4; attempt++) {
    if (!internetOk()) { delay(1500); continue; }

    WiFiClientSecure client;
    client.setInsecure();
    HTTPClient http;
    http.setConnectTimeout(15000);
    http.setTimeout(30000);
    http.setReuse(false);
    if (!http.begin(client, STT_URL)) { Serial.println("STT: http.begin() failed"); delay(500); continue; }
    http.addHeader("Authorization", String("Bearer ") + GROQ_API_KEY);
    http.addHeader("Content-Type", String("multipart/form-data; boundary=") + boundary);

    Serial.printf("STT attempt %d: sending %u bytes (free heap %u, largest block %u, WiFi %d dBm)\n",
                  attempt, (unsigned)totalLen, (unsigned)ESP.getFreeHeap(), (unsigned)ESP.getMaxAllocHeap(), WiFi.RSSI());
    int code = http.POST(body, totalLen);

    if (code <= 0) {
      char tls[100] = {0};
      client.lastError(tls, sizeof(tls));
      Serial.printf("STT network error %d (%s) TLS: %s\n", code, HTTPClient::errorToString(code).c_str(), tls);
      http.end();
      if (attempt >= 2) kickWifi();                      // 2nd failure in a row: re-join the hotspot
      delay(800 * attempt);
      continue;                                          // retry
    }
    String resp = http.getString();
    http.end();

    if (code == 200) {
      String t = jsonGetString(resp, "text");
      t.trim();
      return sanitize(t);
    }
    Serial.printf("STT HTTP %d: %s\n", code, resp.c_str());
    if (code >= 400 && code < 500 && code != 429) return "";   // bad request/key: retrying won't help
    delay(1500 * attempt);                                    // 429 / 5xx: wait and retry
  }
  Serial.println("STT failed after 4 tries. Check the VERDICT lines printed at startup (network problem).");
  return "";
}

// ---------------- Groq: LLM ----------------
void addHistory(const String& role, const String& text) {
  if (histCount >= MAX_HIST) {
    for (int i = 2; i < MAX_HIST; i++) hist[i - 2] = hist[i];
    histCount -= 2;
  }
  hist[histCount].role = role;
  hist[histCount].text = text;
  histCount++;
}

String askLLM(const String& userText) {
  String msgs = String("[{\"role\":\"system\",\"content\":\"") + jsonEscape(SYSTEM_PROMPT) + "\"}";
  for (int i = 0; i < histCount; i++) {
    msgs += ",{\"role\":\"" + hist[i].role + "\",\"content\":\"" + jsonEscape(hist[i].text) + "\"}";
  }
  msgs += ",{\"role\":\"user\",\"content\":\"" + jsonEscape(userText) + "\"}]";

  for (int attempt = 0; attempt < (int)LLM_MODEL_COUNT; attempt++) {
    const char* model = LLM_MODELS[llmModelIdx];
    bool isGptOss = (strncmp(model, "openai/gpt-oss", 14) == 0);

    // gpt-oss "thinks" first and thinking uses tokens, so give it room and keep thinking short
    String body = String("{\"model\":\"") + model + "\",\"max_tokens\":" + (isGptOss ? "600" : "120")
                  + ",\"temperature\":0.7,"
                  + (isGptOss ? "\"reasoning_effort\":\"low\"," : "")
                  + "\"messages\":" + msgs + "}";

    int code = -1;
    String resp;
    for (int t = 0; t < 2 && code <= 0; t++) {           // retry once on a network error
      if (!internetOk()) break;
      WiFiClientSecure client;
      client.setInsecure();
      HTTPClient http;
      http.setConnectTimeout(15000);
      http.setTimeout(25000);
      http.setReuse(false);
      http.begin(client, LLM_URL);
      http.addHeader("Authorization", String("Bearer ") + GROQ_API_KEY);
      http.addHeader("Content-Type", "application/json");
      code = http.POST(body);
      if (code > 0) resp = http.getString();
      else Serial.printf("LLM network error %d (%s)\n", code, HTTPClient::errorToString(code).c_str());
      http.end();
      if (code <= 0) { if (t == 0) kickWifi(); delay(700); }
    }
    if (code <= 0) return "";

    if (code == 200) {
      String reply = sanitize(jsonGetString(resp, "content", resp.indexOf("\"message\"")));
      if (reply.length() == 0) {
        Serial.println("LLM returned an empty reply. Raw response:");
        Serial.println(resp);
        return "";
      }
      Serial.printf("(LLM model: %s)\n", model);
      addHistory("user", userText);
      addHistory("assistant", reply);
      return reply;
    }

    Serial.printf("LLM error %d (model %s): %s\n", code, model, resp.c_str());
    if (code == 404 || code == 400 || code == 403) {     // model not available -> try the next one
      llmModelIdx = (llmModelIdx + 1) % LLM_MODEL_COUNT;
      Serial.printf("Trying next model: %s\n", LLM_MODELS[llmModelIdx]);
      continue;
    }
    return "";                                           // 401 bad key, 429 rate limit, etc.
  }
  return "";
}

// ---------------- Groq: text to speech ----------------
// Speaks ONE piece of text (<= 200 chars). Plays while downloading.
bool speakChunk(String text) {
  if ((int)text.length() > TTS_MAX_CHARS) text = text.substring(0, TTS_MAX_CHARS);
  String body = String("{\"model\":\"") + TTS_MODEL + "\",\"voice\":\"" + TTS_VOICE
                + "\",\"input\":\"" + jsonEscape(text) + "\",\"response_format\":\"wav\"}";

  for (int attempt = 1; attempt <= 2; attempt++) {
    if (!internetOk()) return false;
    WiFiClientSecure client;
    client.setInsecure();
    HTTPClient http;
    http.setConnectTimeout(15000);
    http.setTimeout(20000);
    http.setReuse(false);
    http.begin(client, TTS_URL);
    http.addHeader("Authorization", String("Bearer ") + GROQ_API_KEY);
    http.addHeader("Content-Type", "application/json");

    Serial.println("TTS: requesting voice...");
    int code = http.POST(body);
    if (code == 200) {
      Serial.println("TTS: audio is arriving, playing...");
      qaNext = millis() + QA_PAGE_MS;                    // don't let the slow download use up the page time
      wavSink.reset();
      int got = http.writeToStream(&wavSink);
      wavSink.finish();
      http.end();
      if (wavSink.pcmBytes == 0) Serial.printf("TTS gave no audio (stream result %d)\n", got);
      return wavSink.pcmBytes > 0;
    }
    if (code <= 0) {
      char tls[100] = {0};
      client.lastError(tls, sizeof(tls));
      Serial.printf("TTS network error %d (%s) TLS: %s\n", code, HTTPClient::errorToString(code).c_str(), tls);
      http.end();
      if (attempt == 1) kickWifi();
      delay(700);
      continue;                                          // retry once
    }
    String err = http.getString();
    http.end();
    Serial.printf("TTS error %d: %s\n", code, err.c_str());
    if (err.indexOf("terms") >= 0 || err.indexOf("Terms") >= 0) {
      Serial.println("=====================================================================");
      Serial.println(" NO VOICE YET: Groq needs you to accept the Orpheus terms ONE time:");
      Serial.println(" 1) Open https://console.groq.com/playground?model=canopylabs%2Forpheus-v1-english");
      Serial.println(" 2) Sign in with the Groq account that owns your API key");
      Serial.println(" 3) Click Accept / Agree (try generating one sample if you see no prompt)");
      Serial.println(" 4) Just talk to Rio again - no restart needed. (Text replies work meanwhile.)");
      Serial.println("=====================================================================");
    }
    return false;
  }
  return false;
}

// Speaks a whole reply: cleans it, cuts it into <=200-char pieces at sentence ends, speaks each
bool speakAll(const String& reply) {
  String text = speechClean(reply);
  bool allOk = true;
  while (text.length() > 0) {
    String chunk = nextChunk(text, TTS_MAX_CHARS);
    if (chunk.length() == 0) continue;
    if (!speakChunk(chunk)) { allOk = false; break; }
  }
  return allOk;
}

// ---------------- one conversation turn ----------------
void handleTurn() {
  const String boundary = "----esp32groqboundary";
  String prefix =
    "--" + boundary + "\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n" + STT_MODEL + "\r\n"
    "--" + boundary + "\r\nContent-Disposition: form-data; name=\"language\"\r\n\r\n" + STT_LANG + "\r\n"
    "--" + boundary + "\r\nContent-Disposition: form-data; name=\"response_format\"\r\n\r\njson\r\n";
  if (USE_STT_PROMPT)
    prefix += "--" + boundary + "\r\nContent-Disposition: form-data; name=\"prompt\"\r\n\r\nHey Rio.\r\n";
  prefix +=
    "--" + boundary + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\n"
    "Content-Type: audio/wav\r\n\r\n";
  String suffix = "\r\n--" + boundary + "--\r\n";

  size_t overhead = prefix.length() + 44 + suffix.length();
  size_t freeMax = ESP.getMaxAllocHeap();
  if (freeMax < overhead + HEAP_RESERVE + 16000) {
    Serial.printf("Low memory (%u) - set MAX_RECORD_SEC to 2 or restart the board.\n", (unsigned)freeMax);
    delay(2000);
    return;
  }
  size_t maxPcm = (size_t)MAX_RECORD_SEC * SAMPLE_RATE * 2;
  if (overhead + maxPcm + HEAP_RESERVE > freeMax) maxPcm = freeMax - overhead - HEAP_RESERVE;

  uint8_t* body = (uint8_t*)malloc(overhead + maxPcm);
  if (!body) { Serial.println("Memory allocation failed"); delay(1000); return; }

  size_t pcmBytes = recordWithVad(body + prefix.length() + 44, maxPcm);
  Serial.printf("Recorded %.1f s\n", pcmBytes / (SAMPLE_RATE * 2.0f));

  if (pcmBytes < (size_t)(SAMPLE_RATE * 2 * 0.5)) {
    free(body);
    Serial.println("Too short - ignored (probably a click or noise).");
    return;
  }

  memcpy(body, prefix.c_str(), prefix.length());
  writeWavHeader(body + prefix.length(), pcmBytes);
  memcpy(body + prefix.length() + 44 + pcmBytes, suffix.c_str(), suffix.length());
  size_t total = overhead + pcmBytes;

  oledShowFace(F_THINK, false);
  Serial.println("Transcribing...");
  String heard = transcribe(body, total, boundary);
  free(body);                                            // free RAM before the next HTTPS calls

  if (heard.length() == 0) {
    Serial.println("Didn't get any text. Try again.");
    oledShowFace(F_SAD, false); delay(1500);
    return;
  }
  Serial.println("HEARD: " + heard);

  // ---- wake word logic ----
  bool inSession = (!WAKE_WORD_ENABLED) || (millis() < sessionUntil);
  String command = heard;
  bool wakeHeard = false;
  if (WAKE_WORD_ENABLED) {
    String rest;
    if (findWake(heard, rest)) { wakeHeard = true; command = rest; }
    else if (!inSession) {
      Serial.println("(no wake word - ignored)");
      oledShow("Heard (no 'Rio'):", heard);              // shows what Whisper understood
      delay(2000);
      return;
    }
  }

  if (wakeHeard && command.length() < 2) {               // just "Hey Rio"
    Serial.println(">>> Yes? I'm listening.");
    sessionUntil = millis() + SESSION_MS;
    oledShowFace(F_HAPPY, false);
    if (WAKE_ACK_VOICE) speakAll("Yes? I'm listening."); else chimeWake();
    delay(600);
    return;
  }
  if (isGoodbye(command)) {
    Serial.println(">>> Okay, going back to sleep. Say \"Hey Rio\" to wake me.");
    sessionUntil = 0;
    oledShowFace(F_SLEEP, false);
    chimeBye();
    delay(1200);
    return;
  }
  if (isNoiseText(command)) { Serial.println("(noise - ignored)"); return; }

  Serial.println("YOU : " + command);
  Serial.println("Thinking...");
  oledShowFace(F_THINK, false);
  String reply = askLLM(command);
  if (reply.length() == 0) {
    Serial.println("LLM failed - see error above.");
    oledShowFace(F_SAD, false); delay(2000);
    return;
  }
  Serial.println("RIO : " + reply);
  oledQAStart(command, reply);                           // question + answer on the OLED

  Serial.println("Speaking...");
  if (!speakAll(reply)) {
    Serial.println("(No voice this time - read the TTS message above.)");
    chimeBye();                                          // so you still hear that a reply arrived
  }

  // After speaking: go back to page 1 and keep the answer on screen for QA_HOLD_MS (5 minutes)
  qaPage = 0;
  qaActive = true;
  qaNext = millis() + QA_PAGE_MS;
  qaHoldUntil = millis() + QA_HOLD_MS;
  oledLast = "#qa0";
  oledQADraw();

  sessionUntil = millis() + SESSION_MS;                  // keep the conversation open
  delay(400);                                            // let the speaker echo die down
}

// ---------------- Arduino ----------------
void setup() {
  Serial.begin(115200);
  delay(1500);
  Serial.println("\n=== Rio voice assistant ===");
  oledBegin();
  oledShow("RIO", "Connecting to WiFi...");
  Serial.println("Connecting to WiFi...");
  while (!wifiConnect(20000)) Serial.println("\nWiFi failed - check name/password (2.4 GHz only). Retrying...");
  Serial.println("\nWiFi connected: " + WiFi.localIP().toString());
  internetOk();
  selfTest();

  if (SPEAKER_TEST_ON_BOOT) {
    Serial.println("Speaker test: you should hear 3 beeps...");
    playTone(660, 250); delay(80);
    playTone(880, 250); delay(80);
    playTone(1100, 250);
  }
  oledShowFace(F_HAPPY, false);
  if (GREETING_ON_BOOT) {
    Serial.println("RIO : " STARTUP_GREETING);
    speakAll(STARTUP_GREETING);
  }
  Serial.println(WAKE_WORD_ENABLED ? "Ready! Say \"Hey Rio\"." : "Ready! Just talk.");
}

void loop() {
  handleTurn();
}