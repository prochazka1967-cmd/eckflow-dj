# DeckFlow DJ

Mobilní DJ aplikace pro telefon a tablet (Android) – 2/4 decky, mixer, efekty, sampler, knihovna s analýzou BPM a tóniny, nahrávání setu, USB MIDI kontroléry.

## Instalace
Otevřete záložku **Releases**:
- **Android:** stáhněte `deckflow-dj.apk` a otevřete ho v telefonu (povolte instalaci z neznámých zdrojů).
- **Windows 11:** stáhněte `DeckFlow-DJ-Setup.exe` a spusťte (SmartScreen: „Další informace“ → „Přesto spustit“).

## Sestavení
Každý push do větve `main` spustí GitHub Actions, které sestaví APK (Capacitor 6) a instalátor pro Windows (Electron) a vydají je jako Release.
- `desktop/` – verze pro Windows (Electron, instalátor NSIS)
- `www/index.html` – celá aplikace (jeden soubor, funguje i samostatně v Chrome)
- `native/MidiPlugin.java` – USB MIDI přes Android MIDI API
- `native/MainActivity.java` – displej nezhasíná, zvuk bez dalšího gesta
- `www/stems/` – AI oddělení stop (zpěv / bicí / hudba) modelem HTDemucs; model `htdemucs.onnx` a ONNX Runtime se stahují z npm při sestavení (nejsou v repozitáři).

Váhy modelu HTDemucs pocházejí od Meta a jsou určené pro osobní a výzkumné použití.
