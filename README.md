# TensorNets Nursery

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
- **Worker mit anderem Coordinator:** Remote-Ziel auswählen und Worker aktivieren. Im eigenen Panel Coordinator-IP:Port und dessen Cluster-Token eintragen, dann „Verbinden“. Der Worker registriert sich sofort beim Coordinator, wo du ihn auswählst und einen Slot zuweist. Alternativ nur die vertrauenswürdige Coordinator-Adresse eintragen: dieser Coordinator kann dann die Worker-IP im eigenen Panel koppeln. Kein separates Pairing-Fenster und keine ungeprüfte Annahme fremder Rechner; einmal etablierte Verbindungen bleiben gespeichert.
- **Nur Panel:** beide Rollen deaktivieren. Die WebUI bleibt erreichbar, die Coordinator-API nimmt keine Trainingsaufträge an.

Rollenwechsel benötigen keinen Dienstneustart. Ein lokaler Worker mit Auftrag und ein Coordinator mit aktiven/wartenden Jobs lassen sich nicht mitten im Training abschalten. Beim Remote-Worker wartet der Supervisor auf das Ende des aktuellen Auftrags, bevor er den Prozess wechselt. Netzwerk-Bind-IP und Port erfordern dagegen weiterhin einen Neustart.

Für Migration vom früheren separaten Worker-Prozess: diesen einmal bei freiem Worker beenden und die einheitliche Instanz starten; bei vorhandener Kopplungsdatei wird sie für Remote-Ziel wiederverwendet. Für Mintference mit bereits eingerichtetem GPU-PyTorch darauf achten, dass das Setup dieselbe Python-Umgebung benutzt (z. B. bestehende `.venv`).

## Panel

Das responsive Dashboard trennt Übersicht/Verlustkurven, Worker, Netzwerk und Trainingsdaten. Die direkte Worker-Gegenstelle bleibt prominent in der Seitenleiste erreichbar.

- URL und Token aus dem Setup-Terminal öffnen/eingeben. Token nicht öffentlich weiterleiten.
- Lokale Bind-IP, Port und angekündigte Worker-Adresse konfigurieren. Die laufende Socket-Bindung ändert sich erst beim Neustart; das Panel zeigt dies an.
- Optionale WAN-IP und Masterserver-URLs mit ausgewähltem Index (0-basiert). Diese sind **nur persistente Konfiguration** für die spätere Masterserver-Anbindung; keine externen Requests, Weiterleitung, Veröffentlichung oder automatische öffentliche IP-Abfrage.
- Trainingskorpus als UTF-8-Text (>20 KB, bis 50 MB über Panel) hochladen. Ein vorhandener Korpus kann vor dem ersten Training bewusst ersetzt werden; sobald Gewichte existieren, ist der Wechsel gesperrt.
- Worker über die Seitenleiste anhand ihrer privaten IPv4:Port-Gegenstelle koppeln oder manuell verbinden. Slot 0/1/2 auswählen, freigeben, speichern; anschließend Stamm, Experten und Vergleich starten. Training findet weiterhin auf den separat gestarteten Workern statt.

## Worker

Der Coordinator startet standardmäßig auch einen lokalen Worker im separaten, vom Server überwachten Python-Prozess. Er erscheint als `<Hostname> (lokal)` im Panel, zunächst ohne Slot und ohne Trainingsfreigabe. Kein Pairing oder zweites Terminal auf HAL nötig. Die lokale Recheneinheit benutzt die Python-/PyTorch-Umgebung des Coordinators (bei Standard-Setup CPU); ein vorhandenes GPU-/ROCm-fähiges PyTorch wird automatisch erkannt, soweit `core.device()` es unterstützt. Für einen reinen Coordinator `python server.py --no-local-worker`; mit `--local-worker-device cpu` erzwingst du CPU.

### Direktes Pairing per CLI (kompatibler Alternativweg)

Auf Mintference (aktuelles Repository auch dort auschecken):

```sh
./setup.sh --worker --host 192.168.8.165 --port 8700 --name Mintference
```

Falls dort schon eine geeignete torch/CUDA-Umgebung eingerichtet ist, diese weiterverwenden:

```sh
PYTHON=/pfad/zur/venv/bin/python ./setup.sh --worker --no-install --host 192.168.8.165 --name Mintference
```

Oder innerhalb der bestehenden Worker-Umgebung: `python node.py --listen 192.168.8.165:8700 --name Mintference`.
Im Coordinator-Panel links **Worker verbinden** aufrufen, `192.168.8.165:8700` eintragen und Koppeln drücken. Der Worker öffnet beim ersten Start bewusst ein auf 300 Sekunden begrenztes Pairing-Fenster; nach erfolgreichem Pairing schließt der Listener und der Worker verbindet sich selbst zum Coordinator. Cluster-Token und Coordinator bleiben in `.tensornets/worker-pairing.json` mit Besitzerrechten gespeichert. Beim nächsten Start kann `python node.py` ohne IP/Token oder Namen fortsetzen; `--listen` nutzt eine bestehende Kopplung ebenfalls automatisch. Neu koppeln nur ausdrücklich mit `--listen IP:Port --re-pair`.

Die Kopplung ist für ein vertrauenswürdiges privates LAN/Tailnet vorgesehen. Sie vertraut während des geöffneten Fensters der ersten passenden Gegenstelle. Mit `--allow-coordinator <HAL-IP>` die Kopplung auf genau diesen Rechner beschränken (empfohlen in gemeinsam genutzten LANs). Der Worker übernimmt nur die tatsächliche TCP-Peer-IP des Coordinators, keine fremde URL; der Coordinator muss auf dieser Adresse erreichbar sein. Keine Ports ins öffentliche Internet weiterleiten. Bei abgelaufenem Fenster worker neu starten.

### Manuelle Verbindung (weiterhin möglich)

Auf jedem Worker: Python 3.10+ und PyTorch entsprechend seiner Hardware installieren (`pip install torch` bzw. die passende CPU/CUDA-Version im *eigenen* venv). Dann vom TensorNets-Verzeichnis aus:

```sh
TN_TOKEN='<Token aus Setup>' python node.py http://<server-ip>:8700
```

Der Rechnername wird automatisch ermittelt, optional `--name Mintference` setzen. `--device cpu` erzwingt CPU, sonst wird CUDA getestet. Ohne `--slot` wartet der Worker auf die Panel-Freigabe; für bisherige Aufrufe ist `--slot 0|1|2` weiter möglich, eine gespeicherte Panel-Zuweisung gewinnt beim Wiederverbinden. Keine automatische SSH-Anmeldung oder Ferninstallation auf Workern.

Training: Stamm auf einem starken Gerät trainieren, Experten den drei Slots zuweisen, Vergleich trainieren, danach Experten prüfen und zusammenstecken. Aufträge/Kurven und laufende Jobs liegen wie zuvor im Speicher, Gewichte in `run/` bleiben. Einstellungen und Token in `.tensornets/` (nur für den Besitzer lesbar), weder Token noch Korpus/Gewichte in Git.

**Nur im privaten LAN/Tailnet betreiben.** HTTP ohne TLS ist kein öffentlicher Dienst. Für Tailscale `./setup.sh --host <Tailscale-IP>` verwenden; die Ermittlung zeigt die mögliche Adresse an, ändert aber keine VPN-/Firewall-Regeln. Die automatische LAN-Ermittlung fällt ohne geeignete Route auf localhost zurück.
