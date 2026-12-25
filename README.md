# TensorNets Nursery

![TensorNets-Logo](assets/tensornets.svg)

Verteilter Trainingsprototyp mit Koordinator, Browser-Panel und drei Experten-Slots.

## Server einrichten

```sh
./setup.sh
# Oder dauerhaft als systemd-Benutzerdienst:
./setup.sh --systemd
```

Das Setup erstellt eine Python-Umgebung mit CPU-PyTorch, Flask und Waitress für den Koordinator (nutzt eine vorhandene `.venv` mit torch weiter), ermittelt die lokale IPv4 über die Routing-Tabelle, erzeugt einen persistenten zufälligen Token und meldet Panel-URL, Bind-IP und ggf. die Tailscale-IP. Ohne `--systemd` läuft der Server im Vordergrund. Nach jedem Setup bleibt der Token gleich. `--host <IPv4>` und `--port <Port>` überschreiben die autodetektierten Werte. `--init-only` legt Einstellungen an, startet aber nicht; `--no-install` nutzt eine bereits eingerichtete Python-Umgebung mit torch. `--corpus /pfad/zur/datei.txt` kann einen neuen Korpus kopieren; alternativ den Korpus im Panel hochladen.

Die optionale User-Unit `tensornets.service` wird unter `$XDG_CONFIG_HOME/systemd/user/` (Standard `~/.config/systemd/user/`) erstellt, aktiviert und gestartet. Keine Root-Rechte nötig. Falls der User-Manager nicht erreichbar ist, bleibt die Unit vorhanden und das Setup meldet den Fehler. Für Betrieb *nach dem Abmelden* kann der Administrator bewusst `loginctl enable-linger "$USER"` aktivieren; das Setup verändert Linger nicht.

```sh
systemctl --user status tensornets.service
systemctl --user restart tensornets.service
journalctl --user -u tensornets.service -f
systemctl --user disable --now tensornets.service
```

## Dynamische Instanzrollen

Auf jedem beteiligten Rechner dasselbe `./setup.sh --systemd` starten. Dies stellt das Panel bereit; die Rolle wird dort dauerhaft unter **Instanzrollen** eingestellt. Standard ist Coordinator + lokaler Worker.

- **Coordinator (Masterserver im lokalen Cluster):** verwaltet Jobs, Korpus und registrierte Worker.
- **Worker mit eigenem Coordinator:** der Rechner trainiert bei Bedarf für sich selbst; keine zweite CLI nötig. Coordinator und Worker können beide aktiv sein.
- **Worker mit anderem Coordinator:** Remote-Ziel auswählen und Worker aktivieren. Im eigenen Panel Coordinator-IP:Port und dessen Cluster-Token eintragen, dann „Verbinden“. Der Worker registriert sich sofort beim Coordinator, wo du ihn auswählst und einen Slot zuweist. Kein separates Pairing-Fenster und keine ungeprüfte Annahme fremder Rechner; einmal etablierte Verbindungen bleiben gespeichert.
- **Nur Panel:** beide Rollen deaktivieren. Die WebUI bleibt erreichbar, die Coordinator-API nimmt keine Trainingsaufträge an.

Rollenwechsel benötigen keinen Dienstneustart. Ein lokaler Worker mit Auftrag und ein Coordinator mit aktiven/wartenden Jobs lassen sich nicht mitten im Training abschalten. Beim Remote-Worker wartet der Supervisor auf das Ende des aktuellen Auftrags, bevor er den Prozess wechselt. Netzwerk-Bind-IP und Port erfordern dagegen weiterhin einen Neustart.

Für Migration vom früheren separaten Worker-Prozess: diesen einmal bei freiem Worker beenden und die einheitliche Instanz starten; bei vorhandener Kopplungsdatei wird sie für Remote-Ziel wiederverwendet. Für Mintference mit bereits eingerichtetem GPU-PyTorch darauf achten, dass das Setup dieselbe Python-Umgebung benutzt (z. B. bestehende `.venv`).

## Panel

Das responsive Dashboard trennt Übersicht/Verlustkurven, Worker, Netzwerk und Trainingsdaten. Worker melden sich selbst beim Coordinator an; die Seitenleiste enthält nur die Instanzrollen und Navigation.

- URL und Token aus dem Setup-Terminal öffnen/eingeben. Token nicht öffentlich weiterleiten.
- Lokale Bind-IP, Port und angekündigte Worker-Adresse konfigurieren. Die laufende Socket-Bindung ändert sich erst beim Neustart; das Panel zeigt dies an.
- Optionale WAN-IP und Masterserver-URLs mit ausgewähltem Index (0-basiert). Diese sind **nur persistente Konfiguration** für die spätere Masterserver-Anbindung; keine externen Requests, Weiterleitung, Veröffentlichung oder automatische öffentliche IP-Abfrage.
- Trainingskorpus als UTF-8-Text (>20 KB, bis 50 MB über Panel) hochladen. Ein vorhandener Korpus kann vor dem ersten Training bewusst ersetzt werden; sobald Gewichte existieren, ist der Wechsel gesperrt.
- Worker erscheinen automatisch, sobald sie sich bei diesem Coordinator authentifizieren. Slot 0/1/2 auswählen, freigeben, speichern; anschließend Stamm, Experten und Vergleich starten. Training findet weiterhin auf den separat gestarteten Workern statt.

## Live-Log-Konsole

Oben rechts öffnet **Log-Konsole** die einschiebbare Ereignisanzeige. Sie protokolliert tatsächliche Verbindungen, Rollen-/Slot-Wechsel, Auftragsstart und -ende, Trainingsschritte und Loss, Merge, Uploads und Fehler. Auf Worker-Instanzen erscheinen auch Ausgaben ihres überwachten Worker-Prozesses. Filter, Pause (nur Anzeige, kein Trainingsstopp), Leeren (nur lokale Anzeige), Auto-Scroll und TXT-Export sind verfügbar. Der authentifizierte Server hält die letzten 1.000 Ereignisse im Arbeitsspeicher; bei einem Neustart beginnt ein neuer Log-Puffer. Keine Tokens, Korpus- oder Inferenzinhalte werden absichtlich in die Konsole geschrieben.

## Inferenz und Export

Nach einem erfolgreichen Merge speichert der Coordinator `run/merged.safetensors` atomar: Stamm, tatsächlich akzeptierte Expertenslots und (falls vorhanden) die trainierten Routergewichte. Architektur und Slot-Liste sind als Safetensors-Metadaten enthalten. Das ist ein eigenständiger Snapshot unseres TensorNets-Modellformats, nicht automatisch ein Hugging-Face- oder GGUF-Modell. Bestehende Trainingsgewichte (`trunk.pt`, `expert*.pt`, `baseline.pt`) funktionieren unverändert; für einen bereits abgeschlossenen Merge einmal erneut zusammenstecken.

Unter **Inferenz** im Panel kannst du Text fortsetzen lassen. Wähle Stamm, einzelne Expertenerweiterung, Merge oder zentralen Vergleich; mit „Stamm gegen Merge testen“ werden identische Prompts und Samplingparameter gegenübergestellt. Temperatur 0 nutzt Greedy-Sampling, sonst Top-k und Seed; das Modell erzeugt UTF-8-Bytes und kann auch ungültige Zeichen bzw. unsinnige Textfortsetzungen erzeugen. Das ist ein Test der tatsächlichen Gewichte, kein Chatbot oder fremdes Sprachmodell. Der Download-Button liefert die exakte `merged.safetensors`.

## Worker

Der Coordinator startet standardmäßig auch einen lokalen Worker im separaten, vom Server überwachten Python-Prozess. Er erscheint als `<Hostname> (lokal)` im Panel, zunächst ohne Slot und ohne Trainingsfreigabe. Kein Pairing oder zweites Terminal auf HAL nötig. Die lokale Recheneinheit benutzt die Python-/PyTorch-Umgebung des Coordinators (bei Standard-Setup CPU); ein vorhandenes GPU-/ROCm-fähiges PyTorch wird automatisch erkannt, soweit `core.device()` es unterstützt. Für einen reinen Coordinator `python server.py --no-local-worker`; mit `--local-worker-device cpu` erzwingst du CPU.

### Frühere CLI-Kopplung

Bereits gekoppelte Worker funktionieren weiter. Neue Worker werden ausschließlich über die Remote-Worker-Rolle im eigenen Panel oder die nachfolgende manuelle Verbindung angemeldet. Der ältere Pairing-API-Pfad bleibt nur zur Abwärtskompatibilität erhalten.

### Manuelle Verbindung (weiterhin möglich)

Auf jedem Worker: Python 3.10+ und PyTorch entsprechend seiner Hardware installieren (`pip install torch` bzw. die passende CPU/CUDA-Version im *eigenen* venv). Dann vom TensorNets-Verzeichnis aus:

```sh
TN_TOKEN='<Token aus Setup>' python node.py http://<server-ip>:8700
```

Der Rechnername wird automatisch ermittelt, optional `--name Mintference` setzen. `--device cpu` erzwingt CPU, sonst wird CUDA getestet. Ohne `--slot` wartet der Worker auf die Panel-Freigabe; für bisherige Aufrufe ist `--slot 0|1|2` weiter möglich, eine gespeicherte Panel-Zuweisung gewinnt beim Wiederverbinden. Keine automatische SSH-Anmeldung oder Ferninstallation auf Workern.

Training: Stamm auf einem starken Gerät trainieren, Experten den drei Slots zuweisen, Vergleich trainieren, danach Experten prüfen und zusammenstecken. Aufträge/Kurven und laufende Jobs liegen wie zuvor im Speicher, Gewichte in `run/` bleiben. Einstellungen und Token in `.tensornets/` (nur für den Besitzer lesbar), weder Token noch Korpus/Gewichte in Git.

**Nur im privaten LAN/Tailnet betreiben.** HTTP ohne TLS ist kein öffentlicher Dienst. Für Tailscale `./setup.sh --host <Tailscale-IP>` verwenden; die Ermittlung zeigt die mögliche Adresse an, ändert aber keine VPN-/Firewall-Regeln. Die automatische LAN-Ermittlung fällt ohne geeignete Route auf localhost zurück.
