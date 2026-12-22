# NinjaCam 🥷

Webbkamera → handgester (MediaPipe) → effekter → virtuell kamera (Discord/Zoom/Teams/OBS).

## Installera (första gången)
Kräver Windows, Python 3.13 och [OBS Studio](https://obsproject.com/) (för den virtuella kameran).
```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python tools\download_models.py
```
Det sista steget laddar ner modellerna (~80 MB) till `models/`: MediaPipe (händer, segmentering, ansikte), handsign-modellen från [NARUTO-HandSignDetection](https://github.com/Kazuhito00/NARUTO-HandSignDetection) (MIT) och Vosk för röststyrning. Modellerna ligger inte i repot.

Röstkommandona sparas i `voice.json` (ligger inte i repot, dina egna ord). Se `voice.example.json` för formatet.

## Starta
```
start.bat
```
Kontrollpanelen öppnas i webbläsaren på http://127.0.0.1:8765. Där finns:
- livebilden
- gestkort som lyser när en gest känns igen
- testknappar för alla effekter
- status för den virtuella kameran
- sigillträning
- en händelselogg

Vill du hellre ha det gamla OpenCV-fönstret med tangentkommandon: `start.bat --window`.

Rätt kamera väljs automatiskt på namn. Virtuella kameror (Elgato, OBS) hoppas över, så att programmet aldrig läser sin egen utbild. Vill du välja själv: `--camera 1`.

## Skicka vidare som webbkamera
Kräver **OBS Studio** (det installerar drivrutinen "OBS Virtual Camera"):
```
winget install OBSProject.OBSStudio
```
Starta sedan NinjaCam och välj **"OBS Virtual Camera"** som kamera i Discord, Zoom eller Teams.
Välj inte din riktiga kamera där, eftersom NinjaCam redan använder den.
Om NinjaCam säger att enheten inte hittas: öppna OBS, klicka "Starta virtuell kamera" en gång och stäng OBS igen.

Discord, Zoom och Teams spegelvänder din *egen* förhandsvisning, så där ser du texten baklänges.
Alla andra ser den rättvänd. Du kan stänga av spegling i appens videoinställningar.

## Gester (en hand)
| Gest | Effekt |
|---|---|
| 👉 Pistol (tumme + pekfinger) | Knyck uppåt eller fäll ner tummen: **BANG!**, mynningsflamma och skak |
| ✋ Öppen hand | Rasengan, som laddas upp ju längre du håller |
| ✌️ Peace | Regnbågsgnistor |
| ☝️ Peka (håll ½ s) eller 👆 vinkel med tumme + pekfinger (håll still 1 s) | **Ritläge** – se *Rita i luften* nedan |
| 👍 Tummen upp | Konfetti och "NICE!" |
| ✊ Knytnäve | Brinnande näve |

## Riktiga handsigns (ingen inspelning behövs)
NinjaCam känner igen alla 12 Naruto-sigill med en förtränad modell (YOLOX-Nano från
[Kazuhito00/NARUTO-HandSignDetection](https://github.com/Kazuhito00/NARUTO-HandSignDetection), MIT-licens).
Den känner också igen Mizunoe och Gasshō.

Fliken **Handsigns** i kontrollpanelen visar:
- en referensbild av varje sigill
- vilket sigill modellen ser just nu, och hur säker den är
- din sekvens
- hur långt du har kommit i varje jutsu

Håll varje sigill i ungefär en halv sekund. Sekvensen nollställs om det går mer än 3 sekunder mellan två sigill.

| Jutsu | Sekvens |
|---|---|
| Kage Bunshin (kloner) | Hitsuji → Mi → Tora, eller Bunshin-korset (pek- och långfinger i kors) |
| Katon: Goukakyuu (eldklot) | Mi → Hitsuji → Saru → I → Uma → Tora, eller kort: Uma → Tora |
| Katon: Housenka (små eldklot) | Ne → Tora → Inu → Ushi → U → Tora |
| Katon: Ryuuka | Mi → Tatsu → U → Tora |
| Chidori (blixtar) | Ushi → U → Saru, eller knytnäve mot öppen hand |
| Suiton: Suiranha (vatten) | Tatsu → Tora → U |
| Suiton: Suikoudan | Tora → Ushi → Tatsu → U → Tori → Tatsu → Hitsuji |
| Kuchiyose (rökexplosion) | Inu → I → Tori → Saru → Hitsuji |
| Kawarimi (trästock) | Hitsuji → I → Ushi → Inu → Mi |

Jutsus läggs till i `JUTSUS` i `ninja_cam.py`. Varje jutsu har en banner, en effekttyp och sina sekvenser.

## Rita i luften

1. **Starta ritläget** med ☝️ peka (håll ½ s) eller en 👆 vinkel (håll still 1 s). En grön ring fylls runt fingret medan du håller.
2. Rita med pekfingret.

| Gör så här | Det händer |
|---|---|
| Pekfingret ut | Pennan ritar |
| Böj fingret eller knyt handen | Pennan lyfts |
| ✌️ (håll ½ s) | Byter pensel: neon, eld, glitter, laser, blixt, krita, tusch |
| Rita en cirkel | Den blir en snurrande magisk sigillcirkel |
| 🖐 öppen hand (½ s) | Avslutar ritläget |

**Pennan** är stabiliserad med ett One Euro-filter och strecken ritas som mjuka kurvor. Tuschpennseln blir tunnare ju snabbare du drar.

**Extras → Rita** (går också att koppla till röstkommandon):
- **3D-ritning:** djupet följer hur nära kameran handen är. När du slutar rita snurrar teckningen som en skulptur, och den vänder sig mot dig igen när du ritar.
- **Behåll ritningen:** strecken ligger kvar tills du suddar dem.
- **Sudda ritningen**, **Nästa pensel** och knappar för varje pensel.

## 3D

**3D-lägen** (Extras → 🕶️ 3D-lägen, ett åt gången):

| Läge | Vad det gör |
|---|---|
| 3D-glasögon (röd/cyan) | Anaglyf-3D där du poppar ut ur skärmen. Kräver röd/cyan-glasögon. |
| 3D-djup (parallax) | Bakgrunden rör sig mot ditt huvud och du får en skugga, så det ser ut som djup. |
| Hologram | Du blir ett blått hologram i ett mörkt rum med ett rutnätsgolv. |
| Porträttläge | Suddig bakgrund, som på en mobilkamera. |

**Hur det fungerar:** lägena använder segmenteringen och lär sig en tom bakgrund med tiden, för att kunna fylla i bakom dig.

**Accessoarer i 3D:** huvudets vinkel räknas ut med solvePnP, så hattar och glasögon vrids i perspektiv när du vrider huvudet. Vid kraftig profil (över 40°) används den vanliga 2D-placeringen.

## Röstkommandon och extras

Under **Röstkommandon** kopplar du hur många egna ord du vill till olika åtgärder:

1. Klicka **+ Lägg till ord**, skriv ordet eller frasen och välj vad som ska hända.
2. Klicka **Spara** och slå på **Mikrofon**.
3. Säg ordet. Accessoarer och filter slås av om du säger ordet igen.

Du kan också prova allt med knapparna under **Extras** utan att säga något.

| Grupp | Innehåll |
|---|---|
| 🎩 Accessoarer (följer ansiktet) | Stråhatt, krona, partyhatt, trollkarlshatt, gloria, djävulshorn, kattöron, ninjapannband, solglasögon, pixelglasögon, hjärtglasögon, mustasch, clownnäsa |
| 🎨 Filter (ett åt gången) | Film noir, sepia, serietidning, värmekamera, neon, pixel, glitch, VHS, drömsk, regnbåge, negativ |
| ✨ Skärmeffekter | Hjärtregn, snöfall, pengaregn, stjärnexplosion, BOOM!, dramatisk zoom, blixtljus, jordbävning, åskstorm, strålkastare, digitalt regn, BANG!, konfetti |
| 🥷 Jutsus | Alla jutsus från handsigns-listan |
| 💬 Text | Visar en egen text som du skriver in |

**Hur accessoarerna kombineras:** du kan bära en sak per plats samtidigt, alltså en på huvudet, en vid ögonen och en i ansiktet (t.ex. krona + solglasögon + mustasch).

**Taligenkänningen** (Vosk) körs helt lokalt med en engelsk modell, så engelska ord fungerar bäst. Ord som modellen inte känner igen markeras.

Kommandona sparas i `voice.json`. Koden för extras finns i `extras.py`.

## Tangenter (bara med `--window`)
| Tangent | Funktion |
|---|---|
| `q` / `Esc` | Avsluta |
| `g` / mellanslag | Gester på/av (bra mitt i ett möte) |
| `h` | Visa/dölj HUD (HUD skickas aldrig till den virtuella kameran) |
| `m` | Spegla bilden |
| `d` | Visa handskelett (debug) |
| `z` / `x` / `c` | Testa Kage Bunshin / Katon / Chidori direkt |

## Filer
| Fil | Innehåll |
|---|---|
| `ninja_cam.py` | Huvudloop: kamera, detektion, effektlogik, virtuell kamera |
| `gestures.py` | Gestregler, stabilisering, sekvensmatchning för jutsus |
| `handsigns.py` | Handsign-modellen (YOLOX-Nano, ONNX) |
| `effects.py` | Partiklar, blixt, Rasengan, kloner, text |
| `extras.py` | Accessoarer (3D-huvudpose), filter, 3D-lägen, skärmeffekter |
| `drawing.py` | Rita i luften: penselfilter, penslar, magiska cirklar, 3D |
| `seal_hud.py` | Sigill-HUD i hörnet |
| `voice.py` | Röststyrning (Vosk, offline) |
| `webui.py` + `ui.html` | Kontrollpanelen |
| `test_gestures.py` | Enhetstester med syntetiska händer |
| `tools/` | `download_models.py`, `render_check.py` (rendera utan kamera + tider), `live.py` (styr appen som körs) |

## Utveckla med Claude Code
Repot är förberett för [Claude Code](https://claude.com/claude-code):
- `CLAUDE.md` – arkitektur, pipeline, fallgropar, prestandabudget och regler.
- `.claude/skills/` – `add-effect` (lägg till accessoar/filter/effekt/pensel/jutsu/gest), `run-app` (starta och verifiera live), `ui-change` (ändra kontrollpanelen säkert).
- `.claude/agents/` – `effect-reviewer`, `perf-profiler`, `gesture-debugger`.
