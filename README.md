# TensorNets Nursery

Verteilter Trainingsprototyp mit Koordinator, Browser-Panel und drei Experten-Slots.

## Server einrichten

```sh
./setup.sh
# Oder dauerhaft als systemd-Benutzerdienst:
./setup.sh --systemd
```

Das Setup erstellt eine Python-Umgebung mit CPU-PyTorch für den Koordinator (nutzt eine vorhandene `.venv` mit torch weiter), ermittelt die lokale IPv4 über die Routing-Tabelle, erzeugt einen persistenten zufälligen Token und meldet Panel-URL, Bind-IP und ggf. die Tailscale-IP. Ohne `--systemd` läuft der Server im Vordergrund. Nach jedem Setup bleibt der Token gleich. `--host <IPv4>` und `--port <Port>` überschreiben die autodetektierten Werte. `--init-only` legt Einstellungen an, startet aber nicht; `--no-install` nutzt eine bereits eingerichtete Python-Umgebung mit torch. `--corpus /pfad/zur/datei.txt` kann einen neuen Korpus kopieren; alternativ den Korpus im Panel hochladen.

Die optionale User-Unit `tensornets.service` wird unter `$XDG_CONFIG_HOME/systemd/user/` (Standard `~/.config/systemd/user/`) erstellt, aktiviert und gestartet. Keine Root-Rechte nötig. Falls der User-Manager nicht erreichbar ist, bleibt die Unit vorhanden und das Setup meldet den Fehler. Für Betrieb *nach dem Abmelden* kann der Administrator bewusst `loginctl enable-linger "$USER"` aktivieren; das Setup verändert Linger nicht.

```sh
systemctl --user status tensornets.service
systemctl --user restart tensornets.service
journalctl --user -u tensornets.service -f
systemctl --user disable --now tensornets.service
```

## Panel

- URL und Token aus dem Setup-Terminal öffnen/eingeben. Token nicht öffentlich weiterleiten.
- Lokale Bind-IP, Port und angekündigte Worker-Adresse konfigurieren. Die laufende Socket-Bindung ändert sich erst beim Neustart; das Panel zeigt dies an.
- Optionale WAN-IP und Masterserver-URLs mit ausgewähltem Index (0-basiert). Diese sind **nur persistente Konfiguration** für die spätere Masterserver-Anbindung; keine externen Requests, Weiterleitung, Veröffentlichung oder automatische öffentliche IP-Abfrage.
- Trainingskorpus als UTF-8-Text (>20 KB, bis 50 MB über Panel) hochladen. Ein vorhandener Korpus kann vor dem ersten Training bewusst ersetzt werden; sobald Gewichte existieren, ist der Wechsel gesperrt.
- Worker erscheinen beim ersten Polling. Slot 0/1/2 auswählen, freigeben, speichern; anschließend Stamm, Experten und Vergleich starten. Training findet weiterhin auf den separat gestarteten Workern statt.

## Worker

Auf jedem Worker: Python 3.10+ und PyTorch entsprechend seiner Hardware installieren (`pip install torch` bzw. die passende CPU/CUDA-Version im *eigenen* venv). Dann vom TensorNets-Verzeichnis aus:

```sh
TN_TOKEN='<Token aus Setup>' python node.py http://<server-ip>:8700
```

Der Rechnername wird automatisch ermittelt, optional `--name Mintference` setzen. `--device cpu` erzwingt CPU, sonst wird CUDA getestet. Ohne `--slot` wartet der Worker auf die Panel-Freigabe; für bisherige Aufrufe ist `--slot 0|1|2` weiter möglich, eine gespeicherte Panel-Zuweisung gewinnt beim Wiederverbinden. Keine automatische SSH-Anmeldung oder Ferninstallation auf Workern.

Training: Stamm auf einem starken Gerät trainieren, Experten den drei Slots zuweisen, Vergleich trainieren, danach Experten prüfen und zusammenstecken. Aufträge/Kurven und laufende Jobs liegen wie zuvor im Speicher, Gewichte in `run/` bleiben. Einstellungen und Token in `.tensornets/` (nur für den Besitzer lesbar), weder Token noch Korpus/Gewichte in Git.

**Nur im privaten LAN/Tailnet betreiben.** HTTP ohne TLS ist kein öffentlicher Dienst. Für Tailscale `./setup.sh --host <Tailscale-IP>` verwenden; die Ermittlung zeigt die mögliche Adresse an, ändert aber keine VPN-/Firewall-Regeln. Die automatische LAN-Ermittlung fällt ohne geeignete Route auf localhost zurück.
