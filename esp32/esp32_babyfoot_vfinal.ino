// ============================================================
// ESP32-S3 BABYFOOT : exécute les moteurs, le Raspberry Pi décide.
//
//   Pi  --(USB, trames binaires)-->  ESP32 : consignes 4 barres (translation + rotation)
//   ESP32 --(USB, 200 fois/s)----->  Pi    : positions (pas, encodeurs), capteurs Hall
//
// Ce que fait l'ESP32 :
//   - TRANSLATION (4 TB6600, PUL/DIR) : rampe d'accélération vers une position en pas,
//     impulsions générées par un timer à 40 kHz (20 000 pas/s maxi par moteur) ;
//   - ROTATION (4 moteurs DC sur L298N, 2 entrées chacun) : soit PWM direct, soit
//     asservissement en position sur l'encodeur (PD), avec PWM maxi réglable ;
//   - ENCODEURS : 4 compteurs matériels (PCNT), quadrature x4, rien ne se perd ;
//   - CAPTEURS HALL : valeur analogique brute (0-4095) ;
//   - SÉCURITÉ : plus de message du Pi pendant 150 ms -> tout s'arrête.
//
// Arduino IDE : carte « ESP32S3 Dev Module », core esp32 3.x,
//   Outils > USB CDC On Boot : Enabled   (le Pi parle sur le port USB « natif »)
//   Outils > USB Mode : Hardware CDC and JTAG
// Le Pi voit alors l'ESP32 en /dev/ttyACM0.
// ============================================================
#include <Arduino.h>
#if !ARDUINO_USB_CDC_ON_BOOT
#error "Dans l'Arduino IDE : Outils > USB CDC On Boot doit être sur Enabled (sinon le Pi ne reçoit rien)"
#endif
#include "driver/pulse_cnt.h"
#include "driver/gpio.h"
#include "soc/gpio_reg.h"

// ==================== BROCHES (tout est ici) ====================
// Ordre des barres partout : 0 = gardien, 1 = défense, 2 = milieu, 3 = attaque
// Si un fil change de place : modifier UNIQUEMENT ces tableaux.
const int DC_IN[4][2] = {         // câblage vérifié le 14/11 (commande « broche » de test_esp32.py)
  {21, 47},   // 1 gardien
  {13, 14},   // 2 défense
  {48, 45},   // 3 milieu
  {11, 12},   // 4 attaque
};
const int PAS_DIR[4] = { 1, 38, 41, 42};   // DIR courroie gardien, défense, milieu, attaque
const int PAS_PUL[4] = {10, 39, 40,  2};   // PUL courroie gardien, défense, milieu, attaque
const int ENC_C1[4]  = {46, 18,  7,  5};   // encodeur 1..4, fil vert
const int ENC_C2[4]  = { 9,  8, 16,  6};   // encodeur 1..4, fil jaune
const int HALL[4]    = { 3, 17, 15,  4};   // capteur Hall 1..4 (analogique)
// Sens des encodeurs : +1 ou -1 pour que « PWM positif » donne « comptes qui augmentent »
// (indispensable pour l'asservissement en position). Mesuré avec test_esp32.py, commande dc N 300.
const int SENS_ENC[4] = { 1,  1, -1,  1};   // encodeur 3 : inversé (mesuré le 12/11)

// ==================== RÉGLAGES ====================
const uint32_t TICK_HZ = 40000;            // timer des impulsions (période 25 µs)
const float    V_PAS_MAX = 19000.0f;       // pas/s : limite matérielle (TICK_HZ / 2, moins une marge)
float    accel_pas = 60000.0f;             // pas/s² (modifiable par le Pi : trame REGLAGES)
float    rot_kp = 2.0f;                    // PWM (‰) par compte d'erreur
float    rot_kd = 0.05f;                   // PWM (‰) par (compte/s)
const uint32_t PWM_DC_HZ = 2000;           // L298N : rester sous ~5 kHz
const uint8_t  PWM_DC_BITS = 10;
const uint32_t CHIEN_GARDE_MS = 150;       // sans message du Pi -> arrêt
const uint32_t PERIODE_ETAT_US = 5000;     // état envoyé 200 fois/s
const int      LIMITE_PCNT = 30000;

// ==================== PROTOCOLE ====================
// Trame : A5 5A | type (1) | longueur n (1) | données (n) | CRC8 (poly 0x07, sur type+n+données)
// Entiers en little-endian (ordre natif de l'ESP32 et du Pi).
enum : uint8_t {
  T_CONSIGNE = 0x01,   // seq u16 + 4 x {lin_cible i32, lin_vmax u16, rot_mode u8, rot_valeur i32, rot_pwm_max u16}
  T_STOP     = 0x02,   // (rien) : arrêt immédiat de tout
  T_ZERO     = 0x03,   // masque u8 : bits 0-3 = translation 1..4 à 0, bits 4-7 = encodeur 1..4 à 0
  T_REGLAGES = 0x04,   // accel u32 (pas/s²), kp f32, kd f32
  T_PING     = 0x05,   // u32 renvoyé tel quel dans T_PONG
  T_BROCHE   = 0x06,   // TEST de câblage : broche u8, fréquence u16 (Hz), rapport u16 (‰), durée u16 (ms)
  T_ETAT     = 0x81,   // t_us u32, seq u16, drapeaux u8, 4 x {lin_pos i32, rot_pos i32, rot_pwm i16, hall u16}
  T_PONG     = 0x85,
};
enum : uint8_t { ROT_LIBRE = 0, ROT_PWM = 1, ROT_POSITION = 2 };
// drapeaux de T_ETAT
const uint8_t D_ARRET_GARDE = 0x01;   // chien de garde déclenché (plus de consigne)
const uint8_t D_ERREUR_CRC  = 0x02;   // au moins une trame reçue avec un mauvais CRC
const uint8_t D_ARRET_PI    = 0x04;   // arrêt demandé par le Pi (T_STOP), jusqu'à la consigne suivante

#pragma pack(push, 1)
struct ConsBarre { int32_t lin_cible; uint16_t lin_vmax; uint8_t rot_mode; int32_t rot_valeur; uint16_t rot_pwm_max; };
struct Consigne  { uint16_t seq; ConsBarre b[4]; };
struct EtatBarre { int32_t lin_pos; int32_t rot_pos; int16_t rot_pwm; uint16_t hall; };
struct Etat      { uint32_t t_us; uint16_t seq; uint8_t drapeaux; EtatBarre b[4]; };
struct Reglages  { uint32_t accel; float kp; float kd; };
#pragma pack(pop)

// ==================== ÉTAT PARTAGÉ AVEC L'INTERRUPTION ====================
volatile int32_t lin_pos[4] = {0, 0, 0, 0};    // position en pas (comptée par l'interruption)
volatile int32_t vit_q16[4] = {0, 0, 0, 0};    // vitesse en pas/tick, virgule fixe 16 bits
static uint32_t  phase[4] = {0, 0, 0, 0};
static int8_t    dir_act[4] = {0, 0, 0, 0};
static bool      pul_haut[4] = {false, false, false, false};
portMUX_TYPE     verrou = portMUX_INITIALIZER_UNLOCKED;
hw_timer_t*      timer_pas = nullptr;

static inline void IRAM_ATTR ecrire_broche(int pin, bool haut) {
  if (pin < 32) REG_WRITE(haut ? GPIO_OUT_W1TS_REG : GPIO_OUT_W1TC_REG, 1UL << pin);
  else          REG_WRITE(haut ? GPIO_OUT1_W1TS_REG : GPIO_OUT1_W1TC_REG, 1UL << (pin - 32));
}

// Toutes les 25 µs : une impulsion de pas quand la phase déborde (oscillateur numérique).
void IRAM_ATTR isr_pas() {
  portENTER_CRITICAL_ISR(&verrou);
  for (int i = 0; i < 4; i++) {
    if (pul_haut[i]) {                       // fin de l'impulsion (25 µs, TB6600 : > 2,5 µs)
      ecrire_broche(PAS_PUL[i], false);
      pul_haut[i] = false;
      continue;
    }
    int32_t v = vit_q16[i];
    int8_t d = (v > 0) - (v < 0);
    if (d == 0) continue;
    if (d != dir_act[i]) {                   // changement de sens : DIR d'abord, pas au tick suivant
      ecrire_broche(PAS_DIR[i], d > 0);
      dir_act[i] = d;
      continue;
    }
    phase[i] += (uint32_t)(v > 0 ? v : -v);
    if (phase[i] >= 65536u) {
      phase[i] -= 65536u;
      ecrire_broche(PAS_PUL[i], true);
      pul_haut[i] = true;
      lin_pos[i] += d;
    }
  }
  portEXIT_CRITICAL_ISR(&verrou);
}

// ==================== ÉTAT DE LA BOUCLE ====================
Consigne cons;                 // dernière consigne reçue
float    v_lin[4] = {0, 0, 0, 0};          // vitesse commandée (pas/s)
pcnt_unit_handle_t pcnt[4];
int32_t  rot_zero[4] = {0, 0, 0, 0};
int32_t  rot_prec[4] = {0, 0, 0, 0};
float    rot_vit[4] = {0, 0, 0, 0};        // comptes/s filtrés
int16_t  rot_pwm[4] = {0, 0, 0, 0};
uint32_t t_dernier_msg = 0;
uint8_t  drapeaux = D_ARRET_GARDE;
bool     consigne_valide = false;

// ==================== CRC / ENVOI ====================
uint8_t crc8(const uint8_t* d, size_t n, uint8_t crc = 0) {
  for (size_t i = 0; i < n; i++) {
    crc ^= d[i];
    for (int k = 0; k < 8; k++) crc = (crc & 0x80) ? (uint8_t)((crc << 1) ^ 0x07) : (uint8_t)(crc << 1);
  }
  return crc;
}

void envoyer(uint8_t type, const void* donnees, uint8_t n) {
  uint8_t trame[4 + 255 + 1];
  trame[0] = 0xA5; trame[1] = 0x5A; trame[2] = type; trame[3] = n;
  memcpy(trame + 4, donnees, n);
  trame[4 + n] = crc8(trame + 2, n + 2);
  if (Serial.availableForWrite() >= n + 5) Serial.write(trame, n + 5);   // jamais bloquant
}

// ==================== MOTEURS DC ====================
// ---------- Test d'une broche (identifier ce qui y est branché) ----------
// Signal carré sur UNE sortie pendant un temps court : un moteur DC tourne (dans un sens),
// un moteur pas à pas avance si c'est son PUL, rien ne bouge si c'est un DIR.
const int BROCHES_TESTABLES[] = {1, 2, 10, 11, 12, 13, 14, 21, 38, 39, 40, 41, 42, 43, 45, 47, 48};
int      broche_test = -1;
uint32_t fin_test = 0;
bool     test_logiciel = false;         // broche hors moteurs DC : signal fait à la main (plus de canal LEDC libre)
uint32_t test_t0 = 0, test_periode_us = 5000, test_haut_us = 2000;

bool est_broche_dc(int pin) {
  for (int i = 0; i < 4; i++) if (DC_IN[i][0] == pin || DC_IN[i][1] == pin) return true;
  return false;
}

void finir_test_broche() {
  if (broche_test < 0) return;
  int pin = broche_test;
  broche_test = -1;
  if (!test_logiciel) ledcDetach(pin);
  pinMode(pin, OUTPUT);
  digitalWrite(pin, LOW);
  if (est_broche_dc(pin)) { ledcAttach(pin, PWM_DC_HZ, PWM_DC_BITS); ledcWrite(pin, 0); }
}

void demarrer_test_broche(int pin, uint32_t freq, uint32_t rapport, uint32_t duree_ms) {
  bool ok = false;
  for (int b : BROCHES_TESTABLES) ok |= (b == pin);
  if (!ok || freq < 1 || freq > 20000) return;
  finir_test_broche();
  rapport = min<uint32_t>(rapport, 1000);
  if (est_broche_dc(pin)) {
    // les 8 canaux LEDC sont pris par les moteurs DC : on réutilise celui de la broche
    test_logiciel = false;
    ledcDetach(pin);
    ledcAttach(pin, freq, 10);
    ledcWrite(pin, rapport * 1023 / 1000);
  } else {
    test_logiciel = true;                     // signal carré fait dans loop()
    test_periode_us = 1000000UL / freq;
    test_haut_us = test_periode_us * rapport / 1000;
    test_t0 = micros();
    pinMode(pin, OUTPUT);
  }
  broche_test = pin;
  fin_test = millis() + min<uint32_t>(duree_ms, 3000);
}

void appliquer_pwm(int i, int pwm) {          // pwm en ‰ : -1000..1000, 0 = roue libre
  pwm = constrain(pwm, -1000, 1000);
  rot_pwm[i] = pwm;
  uint32_t duty = (uint32_t)abs(pwm) * ((1u << PWM_DC_BITS) - 1) / 1000;
  if (DC_IN[i][0] != broche_test) ledcWrite(DC_IN[i][0], pwm > 0 ? duty : 0);   // broche en test : on n'y touche pas
  if (DC_IN[i][1] != broche_test) ledcWrite(DC_IN[i][1], pwm < 0 ? duty : 0);
}

int32_t lire_encodeur(int i) {
  int c = 0;
  pcnt_unit_get_count(pcnt[i], &c);           // compte cumulé (accum_count)
  return SENS_ENC[i] * (c - rot_zero[i]);
}

void init_encodeur(int i) {
  pcnt_unit_config_t cu = {};
  cu.low_limit = -LIMITE_PCNT;
  cu.high_limit = LIMITE_PCNT;
  cu.flags.accum_count = 1;                   // le pilote cumule les débordements
  ESP_ERROR_CHECK(pcnt_new_unit(&cu, &pcnt[i]));
  pcnt_glitch_filter_config_t filtre = {};
  filtre.max_glitch_ns = 1000;
  ESP_ERROR_CHECK(pcnt_unit_set_glitch_filter(pcnt[i], &filtre));

  pcnt_chan_config_t ca = {};
  ca.edge_gpio_num = ENC_C1[i]; ca.level_gpio_num = ENC_C2[i];
  pcnt_channel_handle_t cha, chb;
  ESP_ERROR_CHECK(pcnt_new_channel(pcnt[i], &ca, &cha));
  pcnt_chan_config_t cb = {};
  cb.edge_gpio_num = ENC_C2[i]; cb.level_gpio_num = ENC_C1[i];
  ESP_ERROR_CHECK(pcnt_new_channel(pcnt[i], &cb, &chb));
  // quadrature x4
  pcnt_channel_set_edge_action(cha, PCNT_CHANNEL_EDGE_ACTION_DECREASE, PCNT_CHANNEL_EDGE_ACTION_INCREASE);
  pcnt_channel_set_level_action(cha, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
  pcnt_channel_set_edge_action(chb, PCNT_CHANNEL_EDGE_ACTION_INCREASE, PCNT_CHANNEL_EDGE_ACTION_DECREASE);
  pcnt_channel_set_level_action(chb, PCNT_CHANNEL_LEVEL_ACTION_KEEP, PCNT_CHANNEL_LEVEL_ACTION_INVERSE);
  pcnt_unit_add_watch_point(pcnt[i], LIMITE_PCNT);
  pcnt_unit_add_watch_point(pcnt[i], -LIMITE_PCNT);
  gpio_pullup_en((gpio_num_t)ENC_C1[i]);       // sorties d'encodeur souvent à collecteur ouvert
  gpio_pullup_en((gpio_num_t)ENC_C2[i]);
  ESP_ERROR_CHECK(pcnt_unit_enable(pcnt[i]));
  ESP_ERROR_CHECK(pcnt_unit_clear_count(pcnt[i]));
  ESP_ERROR_CHECK(pcnt_unit_start(pcnt[i]));
}

// ==================== ARRÊTS ====================
void arreter_tout(bool brutal) {
  for (int i = 0; i < 4; i++) {
    appliquer_pwm(i, 0);
    if (brutal) { v_lin[i] = 0; vit_q16[i] = 0; }
  }
  consigne_valide = false;                    // translation : décélère jusqu'à l'arrêt (boucle)
}

// ==================== RÉCEPTION ====================
uint8_t rx[4 + 255 + 1];
size_t  rx_n = 0;

void traiter_trame(uint8_t type, const uint8_t* d, uint8_t n) {
  switch (type) {
    case T_CONSIGNE:
      if (n != sizeof(Consigne)) return;
      memcpy(&cons, d, n);
      consigne_valide = true;
      drapeaux &= ~(D_ARRET_GARDE | D_ARRET_PI);
      t_dernier_msg = millis();
      break;
    case T_STOP:
      arreter_tout(true);
      drapeaux |= D_ARRET_PI;
      break;
    case T_ZERO: {
      if (n != 1) return;
      uint8_t m = d[0];
      portENTER_CRITICAL(&verrou);
      for (int i = 0; i < 4; i++) if (m & (1 << i)) { lin_pos[i] = 0; v_lin[i] = 0; vit_q16[i] = 0; }
      portEXIT_CRITICAL(&verrou);
      for (int i = 0; i < 4; i++) if (m & (0x10 << i)) {
        int c = 0; pcnt_unit_get_count(pcnt[i], &c); rot_zero[i] = c; rot_prec[i] = 0;
      }
      for (int i = 0; i < 4; i++) if (m & (1 << i)) cons.b[i].lin_cible = 0;   // ne repart pas tout seul
      break;
    }
    case T_REGLAGES: {
      if (n != sizeof(Reglages)) return;
      Reglages r; memcpy(&r, d, n);
      accel_pas = constrain((float)r.accel, 1000.0f, 1000000.0f);
      rot_kp = r.kp; rot_kd = r.kd;
      break;
    }
    case T_BROCHE: {
      if (n != 7) return;
      uint16_t f, r, du;
      memcpy(&f, d + 1, 2); memcpy(&r, d + 3, 2); memcpy(&du, d + 5, 2);
      demarrer_test_broche(d[0], f, r, du);
      break;
    }
    case T_PING:
      if (n != 4) return;
      t_dernier_msg = millis();
      envoyer(T_PONG, d, 4);
      break;
  }
}

void lire_serie() {
  while (Serial.available()) {
    uint8_t c = Serial.read();
    if (rx_n == 0 && c != 0xA5) continue;
    if (rx_n == 1 && c != 0x5A) { rx_n = (c == 0xA5) ? 1 : 0; continue; }
    rx[rx_n++] = c;
    if (rx_n >= 4) {
      uint8_t n = rx[3];
      if (rx_n == (size_t)n + 5) {
        if (crc8(rx + 2, n + 2) == rx[4 + n]) traiter_trame(rx[2], rx + 4, n);
        else drapeaux |= D_ERREUR_CRC;
        rx_n = 0;
      }
    }
  }
}

// ==================== BOUCLE DE COMMANDE (1 kHz) ====================
void commander(float dt) {
  // --- Chien de garde
  if (consigne_valide && millis() - t_dernier_msg > CHIEN_GARDE_MS) {
    arreter_tout(false);
    drapeaux |= D_ARRET_GARDE;
  }

  for (int i = 0; i < 4; i++) {
    // --- Translation : rampe trapézoïdale vers la cible
    int32_t pos = lin_pos[i];
    float v_des = 0.0f;
    if (consigne_valide) {
      int32_t e = cons.b[i].lin_cible - pos;
      if (e != 0) {
        float vmax = min((float)cons.b[i].lin_vmax, V_PAS_MAX);
        float v_frein = sqrtf(2.0f * accel_pas * fabsf((float)e));   // vitesse pour s'arrêter pile
        v_des = (e > 0 ? 1.0f : -1.0f) * min(vmax, v_frein);
      }
    }
    float dv = accel_pas * dt;
    v_lin[i] += constrain(v_des - v_lin[i], -dv, dv);
    if (v_des == 0.0f && fabsf(v_lin[i]) < dv) v_lin[i] = 0.0f;
    vit_q16[i] = (int32_t)(v_lin[i] / TICK_HZ * 65536.0f);

    // --- Rotation
    int32_t r = lire_encodeur(i);
    float v_inst = (r - rot_prec[i]) / dt;
    rot_prec[i] = r;
    rot_vit[i] += 0.2f * (v_inst - rot_vit[i]);                     // vitesse filtrée
    if (!consigne_valide) { appliquer_pwm(i, 0); continue; }
    const ConsBarre& c = cons.b[i];
    int pwm_max = min<int>(c.rot_pwm_max, 1000);
    switch (c.rot_mode) {
      case ROT_PWM:
        appliquer_pwm(i, constrain((int)c.rot_valeur, -pwm_max, pwm_max));
        break;
      case ROT_POSITION: {
        float u = rot_kp * (float)(c.rot_valeur - r) - rot_kd * rot_vit[i];
        appliquer_pwm(i, constrain((int)u, -pwm_max, pwm_max));
        break;
      }
      default:
        appliquer_pwm(i, 0);
    }
  }
}

void envoyer_etat() {
  Etat e;
  e.t_us = micros();
  e.seq = cons.seq;
  e.drapeaux = drapeaux;
  for (int i = 0; i < 4; i++) {
    e.b[i].lin_pos = lin_pos[i];
    e.b[i].rot_pos = lire_encodeur(i);
    e.b[i].rot_pwm = rot_pwm[i];
    e.b[i].hall = (uint16_t)analogRead(HALL[i]);
  }
  envoyer(T_ETAT, &e, sizeof(e));
}

// ==================== DÉMARRAGE ====================
void setup() {
  // Sorties d'abord à 0 : aucun moteur ne bouge au démarrage
  for (int i = 0; i < 4; i++) {
    pinMode(PAS_PUL[i], OUTPUT); digitalWrite(PAS_PUL[i], LOW);
    pinMode(PAS_DIR[i], OUTPUT); digitalWrite(PAS_DIR[i], LOW);
    for (int k = 0; k < 2; k++) {
      pinMode(DC_IN[i][k], OUTPUT); digitalWrite(DC_IN[i][k], LOW);
      ledcAttach(DC_IN[i][k], PWM_DC_HZ, PWM_DC_BITS);
      ledcWrite(DC_IN[i][k], 0);
    }
    pinMode(HALL[i], INPUT);
    init_encodeur(i);
  }
  analogReadResolution(12);
  memset(&cons, 0, sizeof(cons));

  Serial.begin(2000000);                      // USB natif : la vitesse est ignorée
  Serial.setTxTimeoutMs(0);

  timer_pas = timerBegin(1000000);             // 1 MHz
  timerAttachInterrupt(timer_pas, &isr_pas);
  timerAlarm(timer_pas, 1000000 / TICK_HZ, true, 0);
}

void loop() {
  static uint32_t t_cmd = micros(), t_etat = micros();
  lire_serie();
  if (broche_test >= 0 && (int32_t)(millis() - fin_test) >= 0) finir_test_broche();
  if (broche_test >= 0 && test_logiciel)
    digitalWrite(broche_test, ((micros() - test_t0) % test_periode_us) < test_haut_us);
  uint32_t t = micros();
  if (t - t_cmd >= 1000) {                      // 1 kHz
    commander((t - t_cmd) * 1e-6f);
    t_cmd = t;
  }
  if (t - t_etat >= PERIODE_ETAT_US) {          // 200 Hz
    envoyer_etat();
    t_etat = t;
  }
}
