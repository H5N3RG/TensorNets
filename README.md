# TensorNets Nursery (erste Version)
Auf jedem Rechner: Python 3.10+ und `pip install torch`.
1. Einen Text (am besten mehrere MB, UTF-8) als `corpus.txt` neben server.py legen.
2. Server: `python server.py --host <Tailscale-IP>`
3. Je Rechner: `TN_TOKEN=<token> python node.py http://<Tailscale-IP>:8700 --name <name> --slot 0|1|2`
   (alter Rechner: `--slot 0 --device cpu`, Geekom: `--slot 1`, 2070 Super: `--slot 2`)
4. Im Browser: Stamm (auf der 2070), dann je Rechner Experte, dann Vergleich (2070), dann Zusammenstecken.

Nur im Tailnet betreiben, nicht öffentlich. Aufträge und Kurven liegen im Speicher: ein Serverneustart leert sie (Gewichte in run/ bleiben).
