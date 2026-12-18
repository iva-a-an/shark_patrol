# Equipment list — Stage 2 (real hardware at the beach)

Options for each part of the chain, from cheapest to most capable, with a
recommendation for each.

```
 drone (camera) ──video link──► edge node (detector) ──LTE / Wi-Fi──► alert server ──► watch / phone
      ▲                              ▲
 drone batteries + charger      edge battery (+ solar)
```

> Prices are approximate street prices in USD from 2026, for comparison only.
> Check current prices, local availability and import rules before buying.

**Rules used for every choice**

- **Open ecosystem first.** Standard connectors (XT60, barrel, USB-C), standard
  cells, open firmware (ArduPilot / PX4, Linux), parts sold by several vendors.
- **No maintenance traps.** Skip vendors whose kit is cheap but whose spare
  parts, batteries or repairs are single-source and priced well above the market.
- **Salt, sand, sun.** Everything near the water gets IP65+ enclosures or
  conformal coating, and is rinsed with fresh water after use.
- **Matches the code.** The edge service reads RTSP (or RTMP via MediaMTX) and
  runs ONNX Runtime, so hardware that does that needs no code changes.

---

## 1. Edge compute

Load: one 720p–1080p stream at 5–15 FPS through YOLO11n/s at 640 px, plus the
tracker and MQTT. Stage 1 benchmarks (`eval/benchmark.py`) decide the final size.

| Option | AI performance | Power | Approx. price | Runs our ONNX model as-is? | Notes |
|---|---|---|---|---|---|
| **NVIDIA Jetson Orin Nano Super Dev Kit (8 GB)** | 67 TOPS (INT8) | 7–25 W | $249 | Yes (CUDA / TensorRT) | **Recommended.** Same code as the laptop, big community, YOLO11n/s at 640 px well above 15 FPS. 19 V barrel input. |
| Jetson Orin NX 16 GB module + carrier (Seeed reComputer J4012, Waveshare, etc.) | 157 TOPS | 10–40 W | $700–1,000 | Yes | Headroom for 2–4 streams or bigger models. Industrial carriers take 9–36 V straight from a 12 V/24 V battery. |
| Jetson AGX Orin 64 GB dev kit | 275 TOPS | 15–60 W | ~$2,000 | Yes | Overkill for one drone; only for a multi-drone hub. |
| Raspberry Pi 5 (8 GB) + AI HAT+ 26 TOPS (Hailo-8) | 26 TOPS | 8–15 W | ~$95 + $110 | No — compile to Hailo HEF, new detector backend | Cheapest and lowest power. Extra work on our side; Hailo toolchain runs only on x86 Linux. |
| Raspberry Pi 5 + AI Kit 13 TOPS (Hailo-8L) | 13 TOPS | 7–12 W | ~$95 + $70 | No (as above) | Enough for YOLO11n at low FPS only. |
| RK3588 boards (Orange Pi 5 Plus, Radxa Rock 5B) | 6 TOPS NPU | 8–15 W | $130–200 | No — convert to RKNN | Cheap, but the NPU toolchain is rough; second choice after the Pi. |
| Used gaming laptop (RTX 3060/4060) | — | 60–150 W | $500–800 used | Yes (CUDA) | Fine for pilot days in a car or lifeguard hut. Too hungry for battery-only operation. |
| Intel N100/N150 mini PC (CPU only, OpenVINO) | — | 10–20 W | $150–200 | Yes (CPU / OpenVINO EP) | Backup / alert server; too slow for detection above ~3–5 FPS. |

Google Coral USB/M.2 is not listed: the product line is effectively frozen and
the old TensorFlow Lite toolchain does not fit our ONNX pipeline.

**Add-ons for any edge box**

| Item | Approx. price | Why |
|---|---|---|
| NVMe SSD 256–512 GB | $30–50 | OS + recorded clips for re-training (SD cards wear out). |
| IP65/IP67 ABS or polycarbonate enclosure with vents (Gore-type membrane) + cable glands | $40–80 | Salt spray and sand. Light colour or a sun shield — a dark box in the sun overheats the Jetson. |
| Small 12 V fan + heat sink | $10–20 | Keeps the module out of thermal throttling at 30 °C+. |
| 12 V → 19 V DC-DC step-up, 5 A (for the Orin Nano dev kit) | $15–25 | Runs the dev kit from a 12 V battery without the mains adapter. |

**Recommendation:** Jetson Orin Nano Super for Stage 2. Move to an Orin NX on an
industrial carrier (wide-voltage input, better thermal design) when going to
permanent installation. Keep the Pi 5 + Hailo as a low-power option to test
only if battery runtime turns out to be the limit.

---

## 2. Drones

What the drone must do: hover or fly a fixed path over the swim zone at
30–60 m, send a live 720p+ video stream to the ground, fly 20–40 min per
battery, survive wind and salt air, and be quick to repair at the beach.

### 2a. Recommended: open ArduPilot / PX4 quad from standard parts

Every part is a commodity sold by many vendors, so there is no maintenance trap.
Motors, props, ESCs and arms cost $5–40 each; batteries are standard XT60 packs.

| Part | Options | Approx. price |
|---|---|---|
| Frame + kit | **Holybro X500 V2 ARF / PNP kit** (500 mm, carbon arms, Pixhawk-compatible) | $300–500 |
| | Generic S500 / F450 frame clone (DIY, cheapest) | $30–60 |
| Flight controller | Holybro Pixhawk 6C / 6C Mini | $170–250 |
| | Matek H743 / SpeedyBee F405 Wing class (ArduPilot) | $60–110 |
| GPS + compass | Holybro M10 / Matek M10Q | $30–60 |
| Motors (×4) | 2216–2814 class, ~900 KV for 4S / ~600 KV for 6S (T-Motor, SunnySky, BrotherHobby) | $15–35 each |
| ESCs | 4-in-1 BLHeli_32 / AM32 45–60 A, or 4 single ESCs | $40–80 |
| Props | 10–13" folding or fixed (spares are cheap; carry 3 sets) | $5–15 per set |
| Camera | **SIYI A8 mini** (3-axis gimbal, 4K, RTSP over Ethernet) | ~$250 |
| | Any IP/RTSP board camera, or a GoPro/action cam with HDMI + encoder | $50–200 |
| Video + control link | See section 3 (SIYI HM30, OpenIPC/wfb-ng, Wi-Fi bridge) | $60–450 |
| Remote control | RadioMaster TX16S / Boxer with ExpressLRS (open protocol) | $100–250 |
| Protection | Conformal coating spray for FC/ESC, stainless hardware, silicone on connectors | $20 |

Typical total: **$900–1,600** ready to fly with camera and link, about half of
that for a DIY S500 build. ArduPilot gives waypoint missions, loiter, auto
return-to-home on low battery, and MAVLink telemetry the edge node can read.

### 2b. Ready-made consumer drones (new or second hand)

Good for collecting test footage quickly; weaker for permanent patrol because of
proprietary batteries and closed firmware.

| Drone | New / used price | Spare battery | Live stream to edge | Verdict |
|---|---|---|---|---|
| DJI Mini 3 / Mini 3 Pro (used) | $250–400 used | $45–70 (proprietary) | RTMP via DJI Fly (phone in the loop) | Cheap footage collector. Under 250 g, weak in strong sea wind. |
| DJI Mini 4 Pro / Mini 5 Pro | $600–900 new, $450–650 used | $60–90 | RTMP via DJI Fly | Better camera and obstacle sensing. Same closed ecosystem. |
| DJI Air 2S / Air 3 (used) | $450–800 used | $90–150 | RTMP via DJI Fly | Handles wind better; batteries get expensive. |
| DJI Mavic 2 / Mavic 3 (used) | $400–1,000 used | $100–200 | RTMP via DJI Fly | Good footage, but ageing batteries and pricey replacements. |

Notes on DJI:
- Only first-party batteries work, and repairs go through DJI or third-party
  shops using salvaged parts. Spare parts (arms, gimbal) are available from
  third parties at fair prices, so it is a mild trap, not a severe one.
- No open firmware: no custom missions on the drone, no direct RTSP output.
  MediaMTX can accept the RTMP stream, but a phone running DJI Fly must stay
  connected.
- In the USA, DJI was added to the FCC Covered List in December 2025, so new
  models cannot get FCC approval. Check the rules in your country before
  basing the project on DJI.

**Buying second hand — checklist**
- Ask for the battery cycle count and health (DJI Fly / ArduPilot logs); budget
  for new batteries if over ~150 cycles or any pack is swollen.
- Check gimbal movement, arm hinges, motor bearings (spin by hand, no grinding).
- For DJI: make sure the drone is unlinked from the seller's account and has no
  "no-fly" activation lock.
- Any sign of salt-water exposure (white crust, green corrosion on contacts) → walk away.

### 2c. Avoid (maintenance traps or uncertain support)

| Vendor / line | Reason |
|---|---|
| Autel EVO II / EVO Lite (consumer) | Withdrew from the US consumer market; spare batteries and parts are scarce and expensive. |
| Parrot Anafi (consumer) | Consumer line discontinued; batteries ~$100+ and getting scarce. Anafi USA/AI are enterprise-priced. |
| Yuneec | Company insolvency and restructuring; uncertain parts supply. |
| Skydio X10, DJI Enterprise (Matrice 30/350, Matrice 4) | Low-ish entry for some kits, but batteries ($300–800 each), mandatory care plans and dealer-only repairs. Good drones, wrong cost model for this project. |
| Unbranded "4K GPS" marketplace drones | No spares, unknown firmware, poor video link. |

### 2d. Option for long continuous patrols: tethered drone

A tether cable carries power from the ground, so the drone can hover for hours
without battery swaps. DIY tether kits for ArduPilot quads (ground power supply +
winch + 50–100 m cable) start at about $1,500–3,000; commercial systems
(Elistair, Hoverfly) are $15,000+. Worth testing after Stage 2 if battery swaps
turn out to be the main operational cost.

### Drone batteries and chargers

| Item | Options | Approx. price |
|---|---|---|
| LiPo packs | 4S 5000–6000 mAh or 6S 5000 mAh, XT60/XT90 (CNHL, Gens Ace, Tattu, Ovonic) | $40–90 each |
| Li-ion packs (longer flight, slower flying) | 6S2P 21700 (Molicel P45B / Samsung 50S) — buy ready-made or build | $90–150 each |
| Charger | ToolkitRC M7AC / ISDT K2 / HOTA D6 Pro (2 channels, AC + DC input) | $80–150 |
| Charging from the field battery | Run the charger's DC input from the 12 V LiFePO4 bank (section 4) | — |
| Safety | LiPo fire bag / ammo box, battery checker | $15–30 |

Plan for **4–6 packs per drone** so one flies, one cools, and the others charge.

**Recommendation:** Holybro X500 V2 (or S500 DIY) + Pixhawk 6C + SIYI A8 mini +
SIYI HM30 link, 4S/6S packs with XT60. Use a second-hand DJI Mini 3/4 only to
collect extra training footage while the main drone is being built.

---

## 3. Wireless connectivity

Three separate links:

1. **Drone → edge** — live video + telemetry, 0.5–3 km.
2. **Edge → internet** — sends alerts to the push server (ntfy) and the watches.
3. **Edge ↔ lifeguard hut / extra cameras (optional)** — fixed point-to-point.

### 3a. Drone → edge video link

| Option | Range | Video out on the ground | Approx. price | Notes |
|---|---|---|---|---|
| **SIYI HM30** (air + ground unit, includes RC) | up to ~30 km (line of sight) | Ethernet RTSP / HDMI | $400–450 | **Recommended.** Plugs straight into the edge node; carries MAVLink too; pairs with SIYI A8 mini. Spares sold separately at fair prices. |
| SIYI MK15 (handheld ground station) | ~15 km | HDMI / Ethernet | $700–900 | Screen + controls in one. |
| OpenIPC camera + wfb-ng (RTL8812AU/EU USB adapters) | 2–10 km | UDP → RTSP on the edge | $60–150 | Fully open source, cheapest. More DIY tuning. |
| Wi-Fi bridge (MikroTik / Ubiquiti radio on the drone + IP camera) | 0.5–2 km | Plain RTSP over IP | $80–150 | Simple, standard; range and stability depend on antenna alignment. |
| Herelink 1.1 | ~20 km | HDMI / RTSP | $1,000–1,300 | Polished, Android ground unit, but expensive replacement parts. |
| DJI O3/O4 Air Unit | ~10 km | Goggles only (no clean RTSP) | $230–300 | Not suitable: no direct feed to the edge node. |

### 3b. Edge → internet (alerts)

| Option | Approx. price | Running cost | Notes |
|---|---|---|---|
| **Teltonika RUT241 / RUT200** 4G router | $120–180 | local data SIM, ~$5–15/month | **Recommended.** Industrial, 9–30 V DC input, low power (~3–5 W), remote management. Alerts are tiny (photo ~100 KB). |
| Teltonika RUTX11 / RUTM50 (4G Cat6 / 5G, dual SIM) | $250–500 | same | For dual-SIM failover or uploading clips. |
| MikroTik LtAP mini LTE / Chateau LTE | $100–200 | same | Cheap, very configurable, IP-rated outdoor version available. |
| Starlink Mini | $250–500 | $50–65/month | Remote beaches with no mobile coverage; ~25–40 W. |
| Phone hotspot | $0 | your plan | OK for pilot days, not for unattended use. |

### 3c. Fixed point-to-point (hut, mast, second camera)

| Option | Approx. price (pair) | Range |
|---|---|---|
| Ubiquiti NanoStation 5AC Loco | $100–120 | ~1–5 km |
| Ubiquiti LiteBeam 5AC Gen2 | $160–200 | ~10+ km |
| MikroTik SXTsq 5 ac | $120–160 | ~1–5 km |
| Outdoor PoE switch / injectors, shielded Cat6, IP-rated RJ45 couplers | $50–100 | — |

Note: **Wi-Fi and Bluetooth do not work through water**, so swimmers' devices
need mobile data (LTE) or must get the alert while above the surface.

**Recommendation:** SIYI HM30 for the drone link, Teltonika RUT241 with a local
SIM for alerts, Starlink Mini only where there is no mobile coverage.

---

## 4. Batteries and chargers for the edge station

### Power budget (one drone, Orin Nano edge, 8 h beach day)

| Load | Power | 8 h energy |
|---|---|---|
| Jetson Orin Nano Super (25 W mode) | ~20 W average | 160 Wh |
| SIYI HM30 ground unit | ~6 W | 50 Wh |
| 4G router | ~5 W | 40 Wh |
| Fan, switch, losses | ~5 W | 40 Wh |
| **Edge subtotal** | **~36 W** | **~290 Wh** |
| Drone charging: 6 × 4S 5000 mAh (74 Wh) at ~85 % efficiency | — | ~520 Wh |
| **Total per day** | | **~810 Wh** |

So: **~300 Wh for the edge alone, ~1 kWh if the same bank also charges drone
batteries.** Add 20–30 % reserve.

### Options

| Option | Capacity | Approx. price | Pros | Cons |
|---|---|---|---|---|
| **12 V LiFePO4 battery, 100 Ah** (LiTime, Redodo, Power Queen, Eco-Worthy) + DC fuse box | 1,280 Wh | $200–300 | **Recommended.** 3,000–6,000 cycles, standard size, any 12 V charger works, replace the battery alone. | Needs DC wiring, fuses and DC-DC converters (cheap, standard). |
| 12 V LiFePO4, 50 Ah | 640 Wh | $130–180 | Light enough to carry (~6 kg); covers the edge for 1–2 days. | Not enough for drone charging all day. |
| Portable power station (EcoFlow River 3 Plus / Delta 3, Anker SOLIX C1000, Bluetti AC180) | 290–1,000 Wh | $250–700 | Plug and play, AC + USB-C + 12 V outputs, built-in solar input. | Battery not user-replaceable — when it dies, the whole unit goes. Mild maintenance trap; fine for pilot days. |
| USB-C PD power bank 100–140 W (Anker, UGREEN, Baseus) | ~100 Wh | $60–120 | Runs a Raspberry Pi 5 + Hailo edge for 6–8 h. | Too small for a Jetson + router all day. |
| DIY 4S/8S Li-ion 21700 pack + BMS | any | cheapest per Wh | Fully repairable. | Requires care building it; LiFePO4 is safer for a beginner. |

### Charging

| Item | Options | Approx. price |
|---|---|---|
| Mains charger for LiFePO4 | Victron Blue Smart IP65 12 V/15 A, NOCO Genius 10 (LiFePO4 mode) | $70–130 |
| Solar panel | 200–400 W rigid (fixed site) or 100–200 W foldable (mobile) | $100–400 |
| Solar charge controller (MPPT) | Victron SmartSolar 75/15 or 100/20 (Bluetooth monitoring) | $90–150 |
| Battery monitor | Victron SmartShunt / generic shunt monitor | $30–130 |
| DC-DC converters | 12 → 19 V 5 A (Jetson dev kit), 12 → 5 V 5 A USB-C PD (Pi) | $15–30 each |
| Wiring | inline fuses, Anderson PowerPole / XT60 connectors, 2.5–4 mm² cable | $30–50 |

Solar sizing rule of thumb: 1 kWh/day needs ~250–300 W of panels in summer
sun; the edge alone (~300 Wh/day) runs on ~100 W of panels.

**Recommendation:** 12 V 100 Ah LiFePO4 + Victron MPPT + 200 W panel for a
fixed site; a 50 Ah LiFePO4 or a power station for pilot days. Keep everything
on 12 V DC to avoid inverter losses, and feed the drone charger from the same
battery through its DC input.

---

## 5. Waterproof alert devices (alert + picture)

The alert chain already exists: edge → MQTT → `alerts/subscriber.py` →
[ntfy](https://ntfy.sh) push (with snapshot). Each device below needs to receive
that push.

Key constraints in the water:
- A phone left on the beach is out of Bluetooth range for a swimmer
  (Bluetooth does not pass through water) → the device needs its own **LTE**.
- Touch screens are locked or unreliable when wet → the alert must be
  **vibration + sound**; the picture is checked when the swimmer surfaces or by
  lifeguards on shore.
- Water rating: 5 ATM / WR50 is fine for swimming; 10 ATM / WR100 for surfing and diving.

| Device | Water rating | LTE | Shows pictures in notifications | Approx. price | Notes |
|---|---|---|---|---|---|
| **Apple Watch Ultra 3** (cellular) | WR100, EN13319 | Yes | Yes | ~$799 | **Best for lifeguards** with iPhones. Loud siren, big screen, long battery, satellite SOS. iPhone must be on (can stay in the hut). |
| Apple Watch Series 11 / SE 3 (cellular) | WR50 | Yes | Yes | $299–499 | Cheaper option for swimmers with iPhones. |
| **Samsung Galaxy Watch Ultra (LTE)** | 10 ATM, IP68 | Yes | Yes (Wear OS) | $550–650 | Best Android option; tough, long battery. |
| Samsung Galaxy Watch 8 (LTE) / Google Pixel Watch 4 (LTE) | 5 ATM, IP68 | Yes | Yes (Wear OS) | $350–450 | Mid-price Android option. |
| Garmin Fenix 8 Pro (LTE + satellite) | 10 ATM | Yes | Limited (text only for most apps) | ~$1,100+ | Excellent battery, but poor picture support. |
| **Rugged Android phone** (Samsung Galaxy XCover7, Ulefone/Oukitel/Blackview Armor-type) in an armband | IP68/IP69K | Yes (own SIM) | Yes — runs the ntfy app directly | $150–350 | **Cheapest full-feature option.** No pairing, big screen, loud speaker; can also be a lifeguard's handheld. |
| Kids' LTE smartwatches (Xplora, TickTalk) | IP67/IP68 | Yes | Varies | $100–200 + plan | Closed app stores — usually cannot install ntfy. Not recommended. |
| Meshtastic LoRa device (Seeed SenseCAP T1000-E card, IP65) | IP65 | No (LoRa mesh, km range) | **No — text only** | ~$40 | Works with no mobile coverage. Text + buzzer. Not rated for swimming; good for boards/kayaks/lifeguards. |

Shore-side complements (not personal, but reach everyone): a red strobe + siren
on the lifeguard hut triggered by the edge node over MQTT (relay board, ~$30–80),
and a tablet or monitor in the hut showing the latest alert picture.

**Before buying in bulk, test:** ntfy (or a small custom app) must show the
attached snapshot on the chosen watch with the phone far away, and the
alert-to-buzz delay must stay under ~5 s over LTE.

**Recommendation:** lifeguards — Apple Watch Ultra 3 (iPhone users) or Galaxy
Watch Ultra LTE (Android users); rugged Android phone in an armband as the
budget and pilot-test device; hut siren/strobe so swimmers without a device are
covered too.

---

## Starter kit — Stage 2 pilot (approximate)

| Item | Choice | Approx. price |
|---|---|---|
| Edge compute | Jetson Orin Nano Super + NVMe + IP65 box + step-up | $350–420 |
| Drone | Holybro X500 V2 + Pixhawk 6C + GPS + ExpressLRS RC | $700–1,000 |
| Camera + link | SIYI A8 mini + SIYI HM30 | $650–700 |
| Drone batteries + charger | 5 × 4S/6S 5000 mAh + 2-channel charger + fire bag | $300–550 |
| Uplink | Teltonika RUT241 + data SIM | $130–190 |
| Edge power | 12 V 100 Ah LiFePO4 + MPPT + 200 W panel + charger + wiring | $500–800 |
| Alert devices | 1 rugged Android phone + 1 LTE smartwatch for testing | $500–900 |
| Spares | 3 sets of props, 2 motors, 1 spare arm, connectors, coating | $100–150 |
| **Total** | | **≈ $3,200–4,700** |

Budget path (Pi 5 + Hailo, DIY S500 drone, OpenIPC link, 50 Ah LiFePO4,
rugged phone only): roughly **$1,500–2,000**.

## Regulatory notes

Flying over people at a beach is regulated almost everywhere (EU drone classes /
specific category, US Part 107 waivers for operations over people and BVLOS, local
coast-guard or municipal permits). Check what the chosen drone class allows,
register drone and operator, and get written approval from the beach operator
before the pilot. Radio links must use legal frequencies and power for your
country (2.4 / 5.8 GHz limits differ by region).
